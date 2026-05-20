"""
Train the ADTV exit classifier.

Collects supervision by running DDTree verification and recording whether
argmax at layer ell matches argmax at layer L for each tree node. Trains
a lightweight MLP to predict this.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from tqdm import tqdm

import sys
sys.path.insert(0, "../ddtree")
from ddtree import build_ddtree_tree, compile_ddtree_tree
from dflash import cuda_time
from model import DFlashDraftModel, sample, extract_context_feature, load_and_process_dataset

from adtv import ExitClassifier, compute_node_log_probs


@torch.inference_mode()
def collect_layer_data(
    target: AutoModelForCausalLM,
    model: DFlashDraftModel,
    tokenizer: AutoTokenizer,
    dataset,
    exit_layers: list[int],
    tree_budget: int,
    block_size: int,
    max_samples: int,
    max_new_tokens: int,
    temperature: float = 0.0,
) -> dict[int, dict[str, list]]:
    """Run DDTree verification and collect per-node hidden states + convergence labels."""

    num_layers = target.config.num_hidden_layers
    data_by_layer = {
        ell: {"hidden_states": [], "log_q": [], "margins": [], "labels": []}
        for ell in exit_layers
    }

    for sample_idx in tqdm(range(min(max_samples, len(dataset))), desc="Collecting"):
        prompt = dataset[sample_idx]["turns"][0]
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(target.device)
        if input_ids.shape[1] > 2048:
            continue

        past_kv = DynamicCache()
        position_ids = torch.arange(input_ids.shape[1], device=target.device).unsqueeze(0)

        output = target(
            input_ids,
            position_ids=position_ids,
            past_key_values=past_kv,
            use_cache=True,
            logits_to_keep=1,
            output_hidden_states=True,
        )

        first_token = sample(output.logits, temperature)
        target_hidden = extract_context_feature(output.hidden_states, model.target_layer_ids)
        start = input_ids.shape[1]

        past_kv_draft = DynamicCache()
        output_ids = torch.full(
            (1, start + max_new_tokens + block_size),
            tokenizer.pad_token_id or 0,
            dtype=torch.long,
            device=target.device,
        )
        output_ids[:, :start] = input_ids
        output_ids[:, start] = first_token
        all_position_ids = torch.arange(output_ids.shape[1], device=target.device).unsqueeze(0)

        for round_idx in range(max_new_tokens // block_size):
            if start >= start + max_new_tokens:
                break

            block_output_ids = output_ids[:, start : start + block_size].clone()
            noise_embedding = target.model.embed_tokens(block_output_ids)
            draft_out = target.lm_head(model(
                target_hidden=target_hidden,
                noise_embedding=noise_embedding,
                position_ids=all_position_ids[:, past_kv_draft.get_seq_length() : start + block_size],
                past_key_values=past_kv_draft,
                use_cache=True,
                is_causal=False,
            )[:, -(block_size - 1):, :])
            past_kv_draft.crop(start)

            draft_logits = draft_out[0]  # (block_size-1, vocab)
            node_token_ids, node_depths, parents, child_maps, vis_cpu, _ = (
                build_ddtree_tree(draft_logits, tree_budget)
            )

            if node_token_ids.numel() == 0:
                break

            node_log_probs = compute_node_log_probs(
                draft_logits, node_token_ids, node_depths, parents
            )

            # Compile tree for verification
            max_tree_nodes = 1 + tree_budget
            vi_buf = torch.empty((1, max_tree_nodes), dtype=torch.long, device=target.device)
            vp_buf = torch.empty((1, max_tree_nodes), dtype=torch.long, device=target.device)
            am_buf = torch.zeros(
                (1, 1, max_tree_nodes, output_ids.shape[1] + max_tree_nodes),
                dtype=target.dtype, device=target.device,
            )
            tv_buf = torch.empty((max_tree_nodes, max_tree_nodes), dtype=torch.bool, device=target.device)

            verify_input_ids, verify_position_ids, verify_attn_mask, _, _ = (
                compile_ddtree_tree(
                    root_token_id=block_output_ids[0, 0],
                    start=start,
                    node_token_ids=node_token_ids,
                    node_depths=node_depths,
                    visibility_cpu=vis_cpu,
                    past_length=start,
                    dtype=target.dtype,
                    device=target.device,
                    verify_input_ids_buffer=vi_buf,
                    verify_position_ids_buffer=vp_buf,
                    attention_mask_buffer=am_buf,
                    tree_visibility_buffer=tv_buf,
                    previous_tree_start=0,
                    previous_tree_length=0,
                )
            )

            # Run target with output_hidden_states to capture all layers
            with torch.no_grad():
                verify_output = target(
                    verify_input_ids,
                    position_ids=verify_position_ids,
                    attention_mask=verify_attn_mask,
                    past_key_values=past_kv,
                    use_cache=True,
                    output_hidden_states=True,
                )

            final_logits = verify_output.logits[0]  # (num_nodes, vocab)
            final_argmax = final_logits.argmax(dim=-1)  # (num_nodes,)

            # For each exit layer, check convergence
            for ell in exit_layers:
                hidden_at_ell = verify_output.hidden_states[ell + 1][0]  # +1 for embedding layer offset
                logits_at_ell = target.lm_head(
                    target.model.norm(hidden_at_ell)
                )
                argmax_at_ell = logits_at_ell.argmax(dim=-1)

                top2 = torch.topk(logits_at_ell, k=2, dim=-1)
                margins = top2.values[:, 0] - top2.values[:, 1]

                converged = (argmax_at_ell == final_argmax).float()

                full_log_q = torch.cat([
                    torch.zeros(1, device=target.device),
                    node_log_probs,
                ])

                data_by_layer[ell]["hidden_states"].append(
                    hidden_at_ell.cpu()
                )
                data_by_layer[ell]["log_q"].append(full_log_q.cpu())
                data_by_layer[ell]["margins"].append(margins.cpu())
                data_by_layer[ell]["labels"].append(converged.cpu())

            # Advance (simplified: just do one round for data collection)
            posterior = sample(verify_output.logits, temperature)
            from ddtree import follow_verified_tree
            accepted_indices, next_token = follow_verified_tree(child_maps, posterior)
            accepted_index_tensor = torch.tensor(
                accepted_indices, dtype=torch.long, device=target.device
            )
            output_ids[:, start : start + len(accepted_indices)] = (
                verify_input_ids.index_select(1, accepted_index_tensor)
            )
            output_ids[:, start + len(accepted_indices)] = next_token
            compact_dynamic_cache_import = __import__("ddtree", fromlist=["compact_dynamic_cache"])
            compact_dynamic_cache_import.compact_dynamic_cache(past_kv, start, accepted_indices)
            target_hidden = extract_context_feature(
                verify_output.hidden_states, model.target_layer_ids
            ).index_select(1, accepted_index_tensor)

            start += len(accepted_indices)
            break  # one round per sample for data collection

    return data_by_layer


def train_classifier(
    data: dict[str, list],
    hidden_dim: int,
    exit_layer: int,
    epochs: int = 20,
    lr: float = 1e-3,
    batch_size: int = 256,
    device: str = "cuda",
) -> ExitClassifier:
    """Train exit classifier on collected data."""

    hidden_states = torch.cat(data["hidden_states"], dim=0).to(device)
    log_q = torch.cat(data["log_q"], dim=0).to(device)
    margins = torch.cat(data["margins"], dim=0).to(device)
    labels = torch.cat(data["labels"], dim=0).to(device)

    print(f"Training classifier for exit layer {exit_layer}")
    print(f"  Samples: {labels.shape[0]}")
    print(f"  Convergence rate: {labels.mean().item():.3f}")

    classifier = ExitClassifier(hidden_dim).to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=lr)

    dataset = TensorDataset(hidden_states, log_q, margins, labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        for h, q, m, y in loader:
            logits = classifier(h, q, m)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * y.shape[0]
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == y).sum().item()
            total += y.shape[0]

        if (epoch + 1) % 5 == 0:
            print(
                f"  Epoch {epoch+1}/{epochs}: "
                f"loss={total_loss/total:.4f}, "
                f"acc={correct/total:.4f}"
            )

    return classifier


def main():
    parser = argparse.ArgumentParser(description="Train ADTV exit classifier")
    parser.add_argument("--target-model", type=str, required=True)
    parser.add_argument("--draft-model", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="math500")
    parser.add_argument("--exit-layers", type=int, nargs="+", default=None)
    parser.add_argument("--tree-budget", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default="./classifiers")
    args = parser.parse_args()

    print("Loading models...")
    target = AutoModelForCausalLM.from_pretrained(
        args.target_model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model = DFlashDraftModel.from_pretrained(
        args.draft_model, torch_dtype=torch.bfloat16
    ).to(target.device)
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)

    num_layers = target.config.num_hidden_layers
    exit_layers = args.exit_layers or [num_layers // 4, num_layers // 3, num_layers // 2]

    print(f"Target: {args.target_model} ({num_layers} layers)")
    print(f"Exit layers to evaluate: {exit_layers}")

    dataset = load_and_process_dataset(args.dataset)

    print("Collecting layer convergence data...")
    data_by_layer = collect_layer_data(
        target=target,
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        exit_layers=exit_layers,
        tree_budget=args.tree_budget,
        block_size=args.block_size,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hidden_dim = target.config.hidden_size
    for ell in exit_layers:
        data = data_by_layer[ell]
        if not data["labels"]:
            print(f"No data collected for exit layer {ell}, skipping")
            continue

        classifier = train_classifier(
            data, hidden_dim, ell, epochs=args.epochs
        )
        save_path = output_dir / f"classifier_layer{ell}.pt"
        torch.save(classifier.state_dict(), save_path)
        print(f"Saved classifier to {save_path}")

    # Save convergence statistics for paper
    stats = {}
    for ell in exit_layers:
        labels = torch.cat(data_by_layer[ell]["labels"])
        log_q = torch.cat(data_by_layer[ell]["log_q"])
        stats[ell] = {
            "convergence_rate": labels.mean().item(),
            "convergence_rate_high_q": labels[log_q > -0.1].mean().item()
            if (log_q > -0.1).any() else 0.0,
            "convergence_rate_low_q": labels[log_q <= -2.0].mean().item()
            if (log_q <= -2.0).any() else 0.0,
            "num_samples": int(labels.shape[0]),
        }

    stats_path = output_dir / "convergence_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\nConvergence stats saved to {stats_path}")
    for ell, s in stats.items():
        print(f"  Layer {ell}: overall={s['convergence_rate']:.3f}, "
              f"high_q={s['convergence_rate_high_q']:.3f}, "
              f"low_q={s['convergence_rate_low_q']:.3f}")


if __name__ == "__main__":
    main()
