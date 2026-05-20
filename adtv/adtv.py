"""
Adaptive Depth Tree Verification (ADTV)

Wraps DDTree's tree verification with per-node early exit at an intermediate
target layer. Nodes classified as "stable" use shallow logits; only uncertain
nodes proceed through all layers.

Two modes:
  - Oracle mode: runs full target model, classifies at layer ell, uses
    layer-ell logits for easy nodes. Validates quality without speedup.
  - Two-phase mode: Phase 1 runs all nodes through layers 0..ell, Phase 2
    runs hard nodes through full model. Actual compute savings.
"""

import time
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, DynamicCache

import sys
sys.path.insert(0, "../ddtree")
from ddtree import (
    build_ddtree_tree,
    compile_ddtree_tree,
    follow_verified_tree,
    compact_dynamic_cache,
    DDTREE_STAGE_ORDER,
    DDTREE_TREE_BUILD_STAGE_ORDER,
)
from dflash import cuda_time, empty_stage_times
from model import DFlashDraftModel, sample, extract_context_feature


# ---------------------------------------------------------------------------
# Exit classifier
# ---------------------------------------------------------------------------

class ExitClassifier(nn.Module):
    """Lightweight MLP that predicts whether a node's top token has converged."""

    def __init__(self, hidden_dim: int, mlp_hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + 2, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, 1),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        log_draft_probs: torch.Tensor,
        logit_margins: torch.Tensor,
    ) -> torch.Tensor:
        features = torch.cat([
            hidden_states,
            log_draft_probs.unsqueeze(-1),
            logit_margins.unsqueeze(-1),
        ], dim=-1)
        return self.net(features).squeeze(-1)


class MarginClassifier:
    """Threshold-only classifier that requires no training.

    Exits early when the logit margin at layer ell exceeds a threshold.
    Useful as a baseline and when no trained classifier is available.
    """

    def __init__(self, margin_threshold: float = 5.0, log_q_threshold: float = -0.5):
        self.margin_threshold = margin_threshold
        self.log_q_threshold = log_q_threshold

    def __call__(
        self,
        hidden_states: torch.Tensor,
        log_draft_probs: torch.Tensor,
        logit_margins: torch.Tensor,
    ) -> torch.Tensor:
        return (
            (logit_margins > self.margin_threshold)
            & (log_draft_probs > self.log_q_threshold)
        ).float() * 100.0  # large positive = confident exit


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def get_ancestors(parents: list[int], node_indices: set[int]) -> set[int]:
    """Expand a set of node indices to include all their ancestors."""
    expanded = set(node_indices)
    queue = list(node_indices)
    while queue:
        idx = queue.pop()
        parent = parents[idx] if idx < len(parents) else -1
        if parent >= 0 and parent not in expanded:
            expanded.add(parent)
            queue.append(parent)
    return expanded


def compute_node_log_probs(
    draft_logits: torch.Tensor,
    node_token_ids: torch.Tensor,
    node_depths: torch.Tensor,
    parents: list[int],
) -> torch.Tensor:
    """Compute log q(node) for each tree node using the factorized distribution."""
    if node_token_ids.numel() == 0:
        return torch.empty(0, device=draft_logits.device)

    log_probs = F.log_softmax(draft_logits.float(), dim=-1)
    num_nodes = node_token_ids.shape[0]
    node_log_q = torch.zeros(num_nodes, device=draft_logits.device)

    for i in range(num_nodes):
        depth = node_depths[i].item()
        token_id = node_token_ids[i].item()
        node_log_q[i] = log_probs[depth - 1, token_id]
        parent_idx = parents[i + 1]
        if parent_idx > 0:
            node_log_q[i] += node_log_q[parent_idx - 1]

    return node_log_q


# ---------------------------------------------------------------------------
# Oracle verification (full model + classify post-hoc)
# ---------------------------------------------------------------------------

def oracle_verify(
    target: AutoModelForCausalLM,
    verify_input_ids: torch.Tensor,
    verify_position_ids: torch.Tensor,
    verify_attention_mask: torch.Tensor,
    past_key_values: DynamicCache,
    node_log_probs: torch.Tensor,
    parents: list[int],
    exit_layer: int,
    classifier,
    threshold: float,
) -> SimpleNamespace:
    """Run full target model, then classify at layer ell.

    Easy nodes get layer-ell logits; hard nodes get layer-L logits.
    No compute savings — validates output quality of the adaptive approach.
    """
    output = target(
        verify_input_ids,
        position_ids=verify_position_ids,
        attention_mask=verify_attention_mask,
        past_key_values=past_key_values,
        use_cache=True,
        output_hidden_states=True,
    )

    num_nodes = verify_input_ids.shape[1]
    full_logits = output.logits  # (1, num_nodes, vocab)

    # Get hidden state at exit layer (+1 offset for embedding layer)
    h_ell = output.hidden_states[exit_layer + 1]  # (1, num_nodes, hidden_dim)
    logits_ell = target.lm_head(target.model.norm(h_ell))  # (1, num_nodes, vocab)

    # Classification features
    full_log_q = torch.cat([
        torch.zeros(1, device=node_log_probs.device),
        node_log_probs,
    ])
    top2 = torch.topk(logits_ell[0], k=2, dim=-1)
    margins = top2.values[:, 0] - top2.values[:, 1]

    scores = classifier(h_ell[0], full_log_q, margins)
    if isinstance(scores, torch.Tensor) and scores.dtype == torch.float32:
        exit_mask = torch.sigmoid(scores) >= threshold
    else:
        exit_mask = scores >= threshold
    exit_mask[0] = False  # root always fully verified

    # Fuse logits
    fused_logits = full_logits.clone()
    if exit_mask.any():
        fused_logits[0, exit_mask] = logits_ell[0, exit_mask]

    easy_count = int(exit_mask.sum().item())

    # Track whether early-exit changed any argmax decisions
    full_argmax = full_logits[0].argmax(dim=-1)
    fused_argmax = fused_logits[0].argmax(dim=-1)
    argmax_mismatches = int((full_argmax != fused_argmax).sum().item())
    argmax_mismatches_easy = int(
        ((full_argmax != fused_argmax) & exit_mask).sum().item()
    )

    return SimpleNamespace(
        logits=fused_logits,
        hidden_states=output.hidden_states,
        easy_count=easy_count,
        hard_count=num_nodes - easy_count,
        argmax_mismatches=argmax_mismatches,
        argmax_mismatches_easy=argmax_mismatches_easy,
    )


# ---------------------------------------------------------------------------
# Two-phase verification (actual compute savings)
# ---------------------------------------------------------------------------

def twophase_verify(
    target: AutoModelForCausalLM,
    verify_input_ids: torch.Tensor,
    verify_position_ids: torch.Tensor,
    verify_attention_mask: torch.Tensor,
    past_key_values: DynamicCache,
    node_log_probs: torch.Tensor,
    parents: list[int],
    exit_layer: int,
    classifier,
    threshold: float,
) -> SimpleNamespace:
    """Two-phase adaptive depth verification with actual compute savings.

    Phase 1: all nodes through layers 0..exit_layer → classify.
    Phase 2: hard nodes (+ ancestors) through full model from scratch,
             using a checkpoint of the KV cache from before Phase 1.
    Easy nodes use Phase 1 logits; hard nodes use Phase 2 logits.
    """
    num_layers = target.config.num_hidden_layers
    num_nodes = verify_input_ids.shape[1]

    # Checkpoint KV cache length so we can restore for Phase 2
    cache_len_before = past_key_values.get_seq_length()

    # --- Phase 1: shallow pass ---
    # We need to manually iterate through layers 0..exit_layer
    embeddings = target.model.embed_tokens(verify_input_ids)
    hidden = embeddings

    # We cannot push partial KV entries into the main cache (it expects all
    # layers). Use a temporary cache for Phase 1.
    phase1_cache = DynamicCache()

    for idx in range(exit_layer):
        layer = target.model.layers[idx]
        # HF Qwen3 decoder layer signature
        layer_out = layer(
            hidden,
            attention_mask=verify_attention_mask,
            position_ids=verify_position_ids,
            past_key_value=phase1_cache,
            use_cache=True,
        )
        hidden = layer_out[0] if isinstance(layer_out, tuple) else layer_out

    # Classify
    normed = target.model.norm(hidden)
    logits_ell = target.lm_head(normed)  # (1, num_nodes, vocab)

    full_log_q = torch.cat([
        torch.zeros(1, device=node_log_probs.device),
        node_log_probs,
    ])
    top2 = torch.topk(logits_ell[0], k=2, dim=-1)
    margins = top2.values[:, 0] - top2.values[:, 1]

    scores = classifier(hidden[0], full_log_q, margins)
    if isinstance(scores, torch.Tensor) and scores.dtype == torch.float32:
        exit_mask = torch.sigmoid(scores) >= threshold
    else:
        exit_mask = scores >= threshold
    exit_mask[0] = False

    easy_count = int(exit_mask.sum().item())
    hard_count = num_nodes - easy_count

    if easy_count == 0:
        # No early exits — run full model on all nodes (standard path)
        del phase1_cache
        output = target(
            verify_input_ids,
            position_ids=verify_position_ids,
            attention_mask=verify_attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            output_hidden_states=True,
        )
        return SimpleNamespace(
            logits=output.logits,
            hidden_states=output.hidden_states,
            easy_count=0,
            hard_count=num_nodes,
            argmax_mismatches=0,
            argmax_mismatches_easy=0,
        )

    if hard_count == 0:
        # All nodes early-exit — use Phase 1 logits, no Phase 2 needed.
        # Still need to run full model for KV cache + hidden states for commit
        # (DDTree needs hidden_states for the draft model's next round).
        # Fall back to full model but return early-exit logits.
        del phase1_cache
        output = target(
            verify_input_ids,
            position_ids=verify_position_ids,
            attention_mask=verify_attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            output_hidden_states=True,
        )
        fused_logits = logits_ell.unsqueeze(0) if logits_ell.dim() == 2 else logits_ell
        return SimpleNamespace(
            logits=fused_logits,
            hidden_states=output.hidden_states,
            easy_count=easy_count,
            hard_count=0,
            argmax_mismatches=0,
            argmax_mismatches_easy=0,
        )

    # --- Phase 2: full pass on hard subtree ---
    # Identify hard nodes and expand to include ancestors
    hard_indices = set((~exit_mask).nonzero(as_tuple=True)[0].tolist())
    hard_expanded = get_ancestors(parents, hard_indices)
    hard_sorted = sorted(hard_expanded)
    hard_tensor = torch.tensor(hard_sorted, dtype=torch.long, device=verify_input_ids.device)

    # Build reduced inputs for hard subtree
    hard_input_ids = verify_input_ids.index_select(1, hard_tensor)
    hard_position_ids = verify_position_ids.index_select(1, hard_tensor)

    # Build reduced attention mask: only hard nodes attending to each other
    # and to the context (past KV cache)
    n_hard = len(hard_sorted)
    context_len = cache_len_before
    hard_attn_mask = torch.zeros(
        (1, 1, n_hard, context_len + n_hard),
        dtype=target.dtype,
        device=verify_input_ids.device,
    )
    # Context portion: all hard nodes can attend to full context
    # (same as original mask's context portion)
    hard_attn_mask[:, :, :, :context_len] = 0  # 0 = attend

    # Tree portion: remap visibility
    old_to_new = {old: new for new, old in enumerate(hard_sorted)}
    for new_i, old_i in enumerate(hard_sorted):
        for new_j, old_j in enumerate(hard_sorted):
            # Check if old_j is an ancestor of old_i (or self) via parents
            if _is_ancestor_or_self(parents, old_i, old_j):
                hard_attn_mask[0, 0, new_i, context_len + new_j] = 0
            else:
                hard_attn_mask[0, 0, new_i, context_len + new_j] = torch.finfo(target.dtype).min

    del phase1_cache

    # Run full model on hard subtree
    hard_output = target(
        hard_input_ids,
        position_ids=hard_position_ids,
        attention_mask=hard_attn_mask,
        past_key_values=past_key_values,
        use_cache=True,
        output_hidden_states=True,
    )

    # --- Fuse logits ---
    fused_logits = logits_ell.clone()  # (1, num_nodes, vocab)
    for new_idx, old_idx in enumerate(hard_sorted):
        fused_logits[0, old_idx] = hard_output.logits[0, new_idx]

    return SimpleNamespace(
        logits=fused_logits,
        hidden_states=hard_output.hidden_states,
        easy_count=easy_count,
        hard_count=hard_count,
        argmax_mismatches=0,
        argmax_mismatches_easy=0,
    )


def _is_ancestor_or_self(parents: list[int], node: int, candidate: int) -> bool:
    """Check if candidate is an ancestor of node (or node itself)."""
    current = node
    while current >= 0:
        if current == candidate:
            return True
        if current < len(parents):
            current = parents[current]
        else:
            break
    return False


# ---------------------------------------------------------------------------
# Generation loop (wraps DDTree with ADTV verification)
# ---------------------------------------------------------------------------

ADTV_STAGE_ORDER = (
    "draft", "tree_build", "tree_compile",
    "verify", "commit",
)


@torch.inference_mode()
def adtv_generate(
    model: DFlashDraftModel,
    target: AutoModelForCausalLM,
    exit_classifier,
    input_ids: torch.Tensor,
    mask_token_id: int,
    max_new_tokens: int,
    block_size: int,
    stop_token_ids: list[int],
    temperature: float = 0.0,
    tree_budget: int | None = None,
    exit_layer: int | None = None,
    exit_threshold: float = 0.8,
    mode: str = "oracle",
) -> SimpleNamespace:
    """DDTree generation with Adaptive Depth Tree Verification.

    Args:
        mode: "oracle" uses full model + post-hoc classification (validates
              quality). "twophase" uses actual two-phase verification (measures
              speedup). "baseline" disables ADTV (standard DDTree).
    """
    num_layers = target.config.num_hidden_layers
    if exit_layer is None:
        exit_layer = num_layers // 2

    verify_fn = {
        "oracle": oracle_verify,
        "twophase": twophase_verify,
    }.get(mode)

    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens
    draft_horizon = block_size - 1
    tree_budget = draft_horizon if tree_budget is None else max(tree_budget, 0)
    max_tree_nodes = 1 + tree_budget

    output_ids = torch.full(
        (1, max_length + max_tree_nodes),
        mask_token_id,
        dtype=torch.long,
        device=model.device,
    )
    position_ids = torch.arange(
        output_ids.shape[1], device=model.device
    ).unsqueeze(0)
    stop_token_ids_tensor = (
        None if stop_token_ids is None
        else torch.tensor(stop_token_ids, device=model.device)
    )

    verify_input_ids_buffer = torch.empty(
        (1, max_tree_nodes), dtype=torch.long, device=model.device
    )
    verify_position_ids_buffer = torch.empty(
        (1, max_tree_nodes), dtype=torch.long, device=model.device
    )
    attention_mask_buffer = torch.zeros(
        (1, 1, max_tree_nodes, max_length + max_tree_nodes),
        dtype=target.dtype,
        device=model.device,
    )
    tree_visibility_buffer = torch.empty(
        (max_tree_nodes, max_tree_nodes), dtype=torch.bool, device=model.device
    )

    past_key_values_target = DynamicCache()
    past_key_values_draft = DynamicCache()
    stage_times = {s: 0.0 for s in ADTV_STAGE_ORDER}
    stage_times.update(empty_stage_times(DDTREE_TREE_BUILD_STAGE_ORDER))

    # --- Prefill ---
    prefill_start = cuda_time()
    output = target(
        input_ids,
        position_ids=position_ids[:, :num_input_tokens],
        past_key_values=past_key_values_target,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=True,
    )

    output_ids[:, :num_input_tokens] = input_ids
    output_ids[:, num_input_tokens : num_input_tokens + 1] = sample(
        output.logits, temperature
    )
    target_hidden = extract_context_feature(
        output.hidden_states, model.target_layer_ids
    )
    time_to_first_token = cuda_time() - prefill_start

    # --- Decode loop ---
    decode_start = cuda_time()
    round_clock_start = cuda_time()
    start = input_ids.shape[1]
    acceptance_lengths = []
    round_timestamps = []
    easy_counts = []
    hard_counts = []
    mismatch_counts = []
    draft_prefill = True
    previous_tree_start = 0
    previous_tree_length = 0

    while start < max_length:
        block_output_ids = output_ids[:, start : start + block_size].clone()
        root_token = block_output_ids[:, :1]

        # --- Draft ---
        draft_stage_start = cuda_time()
        noise_embedding = target.model.embed_tokens(block_output_ids)
        draft_logits = target.lm_head(model(
            target_hidden=target_hidden,
            noise_embedding=noise_embedding,
            position_ids=position_ids[
                :, past_key_values_draft.get_seq_length() : start + block_size
            ],
            past_key_values=past_key_values_draft,
            use_cache=True,
            is_causal=False,
        )[:, -draft_horizon:, :])
        past_key_values_draft.crop(start)
        draft_stage_elapsed = cuda_time() - draft_stage_start
        if draft_prefill:
            draft_prefill = False
            decode_start = cuda_time()
        else:
            stage_times["draft"] += draft_stage_elapsed

        # --- Tree build ---
        tree_build_start = cuda_time()
        (
            node_token_ids, node_depths, parents, child_maps,
            visibility_cpu, tree_build_subtimes,
        ) = build_ddtree_tree(draft_logits[0], tree_budget)
        stage_times["tree_build"] += cuda_time() - tree_build_start
        for sn, se in tree_build_subtimes.items():
            stage_times[sn] += se

        node_log_probs = compute_node_log_probs(
            draft_logits[0], node_token_ids, node_depths, parents
        )

        # --- Tree compile ---
        tree_compile_start = cuda_time()
        (
            verify_input_ids, verify_position_ids, verify_attention_mask,
            previous_tree_start, previous_tree_length,
        ) = compile_ddtree_tree(
            root_token_id=root_token[0, 0],
            start=start,
            node_token_ids=node_token_ids,
            node_depths=node_depths,
            visibility_cpu=visibility_cpu,
            past_length=start,
            dtype=target.dtype,
            device=model.device,
            verify_input_ids_buffer=verify_input_ids_buffer,
            verify_position_ids_buffer=verify_position_ids_buffer,
            attention_mask_buffer=attention_mask_buffer,
            tree_visibility_buffer=tree_visibility_buffer,
            previous_tree_start=previous_tree_start,
            previous_tree_length=previous_tree_length,
        )
        stage_times["tree_compile"] += cuda_time() - tree_compile_start

        # --- Verify ---
        verify_start = cuda_time()
        if mode == "baseline" or verify_fn is None:
            verify_result = target(
                verify_input_ids,
                position_ids=verify_position_ids,
                attention_mask=verify_attention_mask,
                past_key_values=past_key_values_target,
                use_cache=True,
                output_hidden_states=True,
            )
            verify_result = SimpleNamespace(
                logits=verify_result.logits,
                hidden_states=verify_result.hidden_states,
                easy_count=0,
                hard_count=verify_input_ids.shape[1],
                argmax_mismatches=0,
                argmax_mismatches_easy=0,
            )
        else:
            verify_result = verify_fn(
                target=target,
                verify_input_ids=verify_input_ids,
                verify_position_ids=verify_position_ids,
                verify_attention_mask=verify_attention_mask,
                past_key_values=past_key_values_target,
                node_log_probs=node_log_probs,
                parents=parents,
                exit_layer=exit_layer,
                classifier=exit_classifier,
                threshold=exit_threshold,
            )
        stage_times["verify"] += cuda_time() - verify_start
        easy_counts.append(verify_result.easy_count)
        hard_counts.append(verify_result.hard_count)
        mismatch_counts.append(getattr(verify_result, "argmax_mismatches", 0))

        # --- Commit ---
        commit_stage_start = cuda_time()
        posterior = sample(verify_result.logits, temperature)
        accepted_indices, next_token = follow_verified_tree(child_maps, posterior)
        accepted_index_tensor = torch.tensor(
            accepted_indices, dtype=torch.long, device=verify_input_ids.device
        )
        accepted_tokens = verify_input_ids.index_select(1, accepted_index_tensor)

        output_ids[:, start : start + len(accepted_indices)] = accepted_tokens
        output_ids[:, start + len(accepted_indices)] = next_token

        compact_dynamic_cache(past_key_values_target, start, accepted_indices)
        target_hidden = extract_context_feature(
            verify_result.hidden_states, model.target_layer_ids
        ).index_select(1, accepted_index_tensor)

        acceptance_lengths.append(len(accepted_indices))
        start += len(accepted_indices)
        stage_times["commit"] += cuda_time() - commit_stage_start
        round_timestamps.append(cuda_time() - round_clock_start)

        if stop_token_ids_tensor is not None:
            new_tokens = output_ids[
                :, start - len(accepted_indices) : start + 1
            ]
            if torch.isin(new_tokens[0], stop_token_ids_tensor).any():
                break

    output_ids = output_ids[:, :max_length]
    output_ids = output_ids[:, output_ids[0] != mask_token_id]
    if stop_token_ids_tensor is not None:
        stop_token_indices = torch.isin(
            output_ids[0][num_input_tokens:], stop_token_ids_tensor
        ).nonzero(as_tuple=True)[0]
        if stop_token_indices.numel() > 0:
            output_ids = output_ids[
                :, : num_input_tokens + stop_token_indices[0] + 1
            ]

    num_output_tokens = output_ids.shape[1] - num_input_tokens
    total_decode_time = cuda_time() - decode_start
    time_per_output_token = total_decode_time / max(num_output_tokens, 1)
    total_easy = sum(easy_counts)
    total_hard = sum(hard_counts)
    total_nodes = total_easy + total_hard

    return SimpleNamespace(
        output_ids=output_ids.cpu(),
        num_input_tokens=num_input_tokens,
        num_output_tokens=num_output_tokens,
        time_to_first_token=time_to_first_token,
        time_per_output_token=time_per_output_token,
        acceptance_lengths=acceptance_lengths,
        decode_rounds=len(acceptance_lengths),
        stage_times=stage_times,
        round_timestamps=round_timestamps,
        easy_counts=easy_counts,
        hard_counts=hard_counts,
        mismatch_counts=mismatch_counts,
        avg_easy_frac=total_easy / total_nodes if total_nodes > 0 else 0.0,
        total_argmax_mismatches=sum(mismatch_counts),
    )
