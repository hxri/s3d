"""
Benchmark ADTV against DDTree baseline.

Runs both methods on the same prompts and compares:
  - End-to-end speedup
  - Acceptance lengths
  - Early-exit fractions
  - Output token match rate (oracle mode)
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

import sys
sys.path.insert(0, "../ddtree")
from ddtree import ddtree_generate
from model import DFlashDraftModel, load_and_process_dataset

from adtv import (
    ExitClassifier,
    MarginClassifier,
    adtv_generate,
)


def run_single(
    model, target, tokenizer, prompt, method, block_size, tree_budget,
    max_new_tokens, temperature, stop_token_ids,
    exit_classifier=None, exit_layer=None, exit_threshold=0.8, mode="oracle",
):
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(target.device)
    if input_ids.shape[1] > 2048:
        return None

    mask_token_id = tokenizer.pad_token_id or 0

    if method == "ddtree":
        result = ddtree_generate(
            model=model,
            target=target,
            input_ids=input_ids,
            mask_token_id=mask_token_id,
            max_new_tokens=max_new_tokens,
            block_size=block_size,
            stop_token_ids=stop_token_ids,
            temperature=temperature,
            tree_budget=tree_budget,
        )
        result.method = "ddtree"
        result.easy_frac = 0.0
        result.total_argmax_mismatches = 0
    elif method == "adtv":
        result = adtv_generate(
            model=model,
            target=target,
            exit_classifier=exit_classifier,
            input_ids=input_ids,
            mask_token_id=mask_token_id,
            max_new_tokens=max_new_tokens,
            block_size=block_size,
            stop_token_ids=stop_token_ids,
            temperature=temperature,
            tree_budget=tree_budget,
            exit_layer=exit_layer,
            exit_threshold=exit_threshold,
            mode=mode,
        )
        result.method = f"adtv-{mode}"
        result.easy_frac = result.avg_easy_frac
    else:
        raise ValueError(f"Unknown method: {method}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Benchmark ADTV vs DDTree")
    parser.add_argument("--target-model", type=str, required=True)
    parser.add_argument("--draft-model", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="math500")
    parser.add_argument("--tree-budget", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--exit-layer", type=int, default=None)
    parser.add_argument("--exit-threshold", type=float, default=0.8)
    parser.add_argument("--classifier-path", type=str, default=None,
                        help="Path to trained classifier. If None, uses margin-based classifier.")
    parser.add_argument("--adtv-mode", type=str, default="oracle",
                        choices=["oracle", "twophase", "baseline"])
    parser.add_argument("--output", type=str, default="./benchmark_results.json")
    args = parser.parse_args()

    print("Loading models...")
    target = AutoModelForCausalLM.from_pretrained(
        args.target_model, torch_dtype=torch.bfloat16, device_map="auto",
    )
    model = DFlashDraftModel.from_pretrained(
        args.draft_model, torch_dtype=torch.bfloat16,
    ).to(target.device)
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)

    num_layers = target.config.num_hidden_layers
    exit_layer = args.exit_layer or num_layers // 2
    print(f"Target: {args.target_model} ({num_layers} layers)")
    print(f"Exit layer: {exit_layer}")

    if args.classifier_path:
        classifier = ExitClassifier(target.config.hidden_size)
        classifier.load_state_dict(torch.load(args.classifier_path, weights_only=True))
        classifier = classifier.to(target.device).eval()
        print(f"Loaded trained classifier from {args.classifier_path}")
    else:
        classifier = MarginClassifier(margin_threshold=5.0, log_q_threshold=-0.5)
        print("Using margin-based classifier (no training required)")

    dataset = load_and_process_dataset(args.dataset)
    stop_token_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id else []

    results_ddtree = []
    results_adtv = []

    print(f"\nRunning benchmark on {args.dataset} ({min(args.max_samples, len(dataset))} samples)...")

    for idx in tqdm(range(min(args.max_samples, len(dataset)))):
        prompt = dataset[idx]["turns"][0]

        # DDTree baseline
        r_ddtree = run_single(
            model, target, tokenizer, prompt,
            method="ddtree",
            block_size=args.block_size,
            tree_budget=args.tree_budget,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            stop_token_ids=stop_token_ids,
        )
        if r_ddtree is None:
            continue

        # ADTV
        r_adtv = run_single(
            model, target, tokenizer, prompt,
            method="adtv",
            block_size=args.block_size,
            tree_budget=args.tree_budget,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            stop_token_ids=stop_token_ids,
            exit_classifier=classifier,
            exit_layer=exit_layer,
            exit_threshold=args.exit_threshold,
            mode=args.adtv_mode,
        )
        if r_adtv is None:
            continue

        results_ddtree.append(r_ddtree)
        results_adtv.append(r_adtv)

        # Check output match
        tokens_match = torch.equal(r_ddtree.output_ids, r_adtv.output_ids)

        if (idx + 1) % 10 == 0:
            dd_tpt = sum(r.time_per_output_token for r in results_ddtree) / len(results_ddtree)
            ad_tpt = sum(r.time_per_output_token for r in results_adtv) / len(results_adtv)
            avg_easy = sum(r.easy_frac for r in results_adtv) / len(results_adtv)
            print(f"\n  [{idx+1}] DDTree: {dd_tpt*1000:.2f}ms/tok, "
                  f"ADTV: {ad_tpt*1000:.2f}ms/tok, "
                  f"easy_frac: {avg_easy:.1%}, "
                  f"last_match: {tokens_match}")

    # Aggregate results
    def aggregate(results, name):
        if not results:
            return {}
        n = len(results)
        total_tokens = sum(r.num_output_tokens for r in results)
        total_rounds = sum(r.decode_rounds for r in results)
        return {
            "method": name,
            "num_samples": n,
            "total_output_tokens": total_tokens,
            "total_decode_rounds": total_rounds,
            "mean_tokens_per_round": total_tokens / total_rounds if total_rounds else 0,
            "mean_acceptance_length": (
                sum(sum(r.acceptance_lengths) for r in results)
                / total_rounds if total_rounds else 0
            ),
            "mean_time_per_token_ms": (
                sum(r.time_per_output_token for r in results) / n * 1000
            ),
            "mean_ttft_ms": (
                sum(r.time_to_first_token for r in results) / n * 1000
            ),
        }

    agg_ddtree = aggregate(results_ddtree, "ddtree")
    agg_adtv = aggregate(results_adtv, f"adtv-{args.adtv_mode}")

    # ADTV-specific stats
    if results_adtv:
        agg_adtv["mean_easy_frac"] = (
            sum(r.easy_frac for r in results_adtv) / len(results_adtv)
        )
        agg_adtv["total_argmax_mismatches"] = sum(
            getattr(r, "total_argmax_mismatches", 0) for r in results_adtv
        )

        # Output match rate
        match_count = sum(
            1 for rd, ra in zip(results_ddtree, results_adtv)
            if torch.equal(rd.output_ids, ra.output_ids)
        )
        agg_adtv["output_match_rate"] = match_count / len(results_adtv)

    # Speedup
    if agg_ddtree.get("mean_time_per_token_ms") and agg_adtv.get("mean_time_per_token_ms"):
        agg_adtv["speedup_vs_ddtree"] = (
            agg_ddtree["mean_time_per_token_ms"] / agg_adtv["mean_time_per_token_ms"]
        )

    summary = {
        "config": {
            "target_model": args.target_model,
            "draft_model": args.draft_model,
            "dataset": args.dataset,
            "tree_budget": args.tree_budget,
            "block_size": args.block_size,
            "temperature": args.temperature,
            "exit_layer": exit_layer,
            "exit_threshold": args.exit_threshold,
            "adtv_mode": args.adtv_mode,
            "classifier": args.classifier_path or "margin-based",
        },
        "ddtree": agg_ddtree,
        "adtv": agg_adtv,
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Dataset: {args.dataset} ({agg_ddtree.get('num_samples', 0)} samples)")
    print(f"Tree budget: {args.tree_budget}, Exit layer: {exit_layer}/{num_layers}")
    print()
    print(f"{'Metric':<30} {'DDTree':>12} {'ADTV':>12}")
    print("-" * 54)
    print(f"{'ms/token':<30} {agg_ddtree.get('mean_time_per_token_ms', 0):>12.2f} "
          f"{agg_adtv.get('mean_time_per_token_ms', 0):>12.2f}")
    print(f"{'mean acceptance length':<30} {agg_ddtree.get('mean_acceptance_length', 0):>12.2f} "
          f"{agg_adtv.get('mean_acceptance_length', 0):>12.2f}")
    print(f"{'TTFT (ms)':<30} {agg_ddtree.get('mean_ttft_ms', 0):>12.2f} "
          f"{agg_adtv.get('mean_ttft_ms', 0):>12.2f}")
    if "mean_easy_frac" in agg_adtv:
        print(f"{'early-exit fraction':<30} {'N/A':>12} "
              f"{agg_adtv['mean_easy_frac']:>12.1%}")
    if "output_match_rate" in agg_adtv:
        print(f"{'output match rate':<30} {'N/A':>12} "
              f"{agg_adtv['output_match_rate']:>12.1%}")
    if "speedup_vs_ddtree" in agg_adtv:
        print(f"{'speedup vs DDTree':<30} {'1.00x':>12} "
              f"{agg_adtv['speedup_vs_ddtree']:>11.2f}x")
    print()
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
