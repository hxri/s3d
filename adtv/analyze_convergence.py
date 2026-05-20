"""
Analyze layer convergence in DDTree verification.

For each tree node across many verification rounds, check at which target
layer the top-1 prediction stabilizes. Produces data for Section 3
(Motivation) of the paper.
"""

import argparse
import json
from pathlib import Path

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from tqdm import tqdm

import sys
sys.path.insert(0, "../ddtree")
from ddtree import build_ddtree_tree, compile_ddtree_tree
from dflash import cuda_time
from model import DFlashDraftModel, sample, extract_context_feature, load_and_process_dataset

from adtv import compute_node_log_probs


@torch.inference_mode()
def measure_convergence(
    target: AutoModelForCausalLM,
    model: DFlashDraftModel,
    tokenizer: AutoTokenizer,
    dataset,
    tree_budget: int = 512,
    block_size: int = 16,
    max_samples: int = 200,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
) -> dict:
    """Measure convergence layer for each tree node."""
    num_layers = target.config.num_hidden_layers

    convergence_layers = []
    node_log_probs_all = []
    node_depths_all = []

    for sample_idx in tqdm(range(min(max_samples, len(dataset))), desc="Measuring convergence"):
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
            dtype=torch.long, device=target.device,
        )
        output_ids[:, :start] = input_ids
        output_ids[:, start] = first_token
        all_pos_ids = torch.arange(output_ids.shape[1], device=target.device).unsqueeze(0)

        block_output_ids = output_ids[:, start : start + block_size].clone()
        noise_embedding = target.model.embed_tokens(block_output_ids)
        draft_out = target.lm_head(model(
            target_hidden=target_hidden,
            noise_embedding=noise_embedding,
            position_ids=all_pos_ids[:, past_kv_draft.get_seq_length() : start + block_size],
            past_key_values=past_kv_draft,
            use_cache=True,
            is_causal=False,
        )[:, -(block_size - 1):, :])
        past_kv_draft.crop(start)

        draft_logits = draft_out[0]
        node_token_ids, node_depths, parents, child_maps, vis_cpu, _ = (
            build_ddtree_tree(draft_logits, tree_budget)
        )
        if node_token_ids.numel() == 0:
            continue

        node_log_probs = compute_node_log_probs(
            draft_logits, node_token_ids, node_depths, parents
        )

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

        # Run target and get ALL hidden states
        verify_output = target(
            verify_input_ids,
            position_ids=verify_position_ids,
            attention_mask=verify_attn_mask,
            past_key_values=past_kv,
            use_cache=False,  # Don't pollute cache
            output_hidden_states=True,
        )

        # Final argmax (from last layer)
        final_logits = verify_output.logits[0]
        final_argmax = final_logits.argmax(dim=-1)
        num_nodes = final_argmax.shape[0]

        # Check convergence at each layer
        per_node_convergence = torch.full((num_nodes,), num_layers, dtype=torch.long)

        for ell in range(num_layers):
            h = verify_output.hidden_states[ell + 1][0]  # +1 for embedding
            logits_ell = target.lm_head(target.model.norm(h))
            argmax_ell = logits_ell.argmax(dim=-1)
            matches = (argmax_ell == final_argmax)

            for i in range(num_nodes):
                if matches[i] and per_node_convergence[i] == num_layers:
                    per_node_convergence[i] = ell
                elif not matches[i]:
                    per_node_convergence[i] = num_layers  # reset

        convergence_layers.append(per_node_convergence.cpu())
        full_log_q = torch.cat([
            torch.zeros(1, device=target.device), node_log_probs,
        ])
        node_log_probs_all.append(full_log_q.cpu())
        full_depths = torch.cat([
            torch.zeros(1, dtype=torch.long, device=target.device),
            node_depths.to(target.device),
        ])
        node_depths_all.append(full_depths.cpu())

    return {
        "convergence_layers": convergence_layers,
        "node_log_probs": node_log_probs_all,
        "node_depths": node_depths_all,
        "num_layers": num_layers,
    }


def analyze_results(results: dict) -> dict:
    """Compute summary statistics for the paper."""
    num_layers = results["num_layers"]
    all_conv = torch.cat(results["convergence_layers"]).float()
    all_log_q = torch.cat(results["node_log_probs"])
    all_depths = torch.cat(results["node_depths"]).float()
    n = all_conv.shape[0]

    stats = {
        "num_nodes_analyzed": int(n),
        "num_layers": num_layers,
        "mean_convergence_layer": all_conv.mean().item(),
        "median_convergence_layer": all_conv.median().item(),
    }

    for frac in [0.25, 0.33, 0.5, 0.67]:
        layer = int(frac * num_layers)
        converged = (all_conv <= layer).float().mean().item()
        stats[f"pct_converged_by_layer_{layer}"] = converged

    # By draft probability buckets
    q_thresholds = [-0.1, -0.5, -1.0, -2.0, -5.0]
    for qt in q_thresholds:
        mask = all_log_q > qt
        if mask.any():
            stats[f"mean_conv_layer_logq_gt_{qt}"] = all_conv[mask].mean().item()
            stats[f"pct_conv_by_half_logq_gt_{qt}"] = (
                (all_conv[mask] <= num_layers // 2).float().mean().item()
            )

    # By tree depth
    for d in [1, 2, 4, 8]:
        mask = all_depths == d
        if mask.any():
            stats[f"mean_conv_layer_depth_{d}"] = all_conv[mask].mean().item()

    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-model", type=str, required=True)
    parser.add_argument("--draft-model", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="math500")
    parser.add_argument("--tree-budget", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--output", type=str, default="./convergence_analysis.json")
    args = parser.parse_args()

    target = AutoModelForCausalLM.from_pretrained(
        args.target_model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model = DFlashDraftModel.from_pretrained(
        args.draft_model, torch_dtype=torch.bfloat16
    ).to(target.device)
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)

    dataset = load_and_process_dataset(args.dataset)

    results = measure_convergence(
        target, model, tokenizer, dataset,
        tree_budget=args.tree_budget,
        block_size=args.block_size,
        max_samples=args.max_samples,
    )

    stats = analyze_results(results)

    with open(args.output, "w") as f:
        json.dump(stats, f, indent=2)

    print("\n=== Convergence Analysis ===")
    print(f"Nodes analyzed: {stats['num_nodes_analyzed']}")
    print(f"Target layers: {stats['num_layers']}")
    print(f"Mean convergence layer: {stats['mean_convergence_layer']:.1f}")
    print(f"Median convergence layer: {stats['median_convergence_layer']:.1f}")
    print()
    for frac in [0.25, 0.33, 0.5, 0.67]:
        layer = int(frac * stats["num_layers"])
        key = f"pct_converged_by_layer_{layer}"
        print(f"  Converged by layer {layer} ({frac:.0%}): {stats[key]:.1%}")
    print()
    print("By draft probability (log q):")
    for qt in [-0.1, -0.5, -1.0, -2.0]:
        key = f"pct_conv_by_half_logq_gt_{qt}"
        if key in stats:
            print(f"  log q > {qt}: {stats[key]:.1%} converge by L/2")


if __name__ == "__main__":
    main()
