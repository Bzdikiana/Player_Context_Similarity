"""
Evaluation Harness

Standalone script that loads saved embeddings and computes all KPIs.
Outputs a JSON report that can be diffed across model versions.

Usage:
    python -m src.evaluation.eval_harness --embeddings outputs/enhanced_player_embeddings.pt
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from collections import defaultdict

import torch
import torch.nn.functional as F
import numpy as np

# allow running as script or module
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.training.metrics import (
    compute_similarity_matrix,
    compute_recall_at_k,
    compute_ndcg,
    compute_embedding_statistics,
)
from src.datasets.schema_contracts import (
    POSITION_GROUPS,
    POSITION_GROUP_NAMES,
    get_position_group,
)


# ── helpers ─────────────────────────────────────────────────────────

def _similarity_gap(
    sim_matrix: torch.Tensor,
    labels: torch.Tensor,
) -> Dict[str, float]:
    """Compute E[same-player sim] - E[diff-player sim]."""
    N = sim_matrix.shape[0]
    mask_self = torch.eye(N, dtype=torch.bool, device=sim_matrix.device)
    same_mask = labels.unsqueeze(0) == labels.unsqueeze(1)
    same_mask = same_mask & ~mask_self
    diff_mask = ~same_mask & ~mask_self

    same_sim = sim_matrix[same_mask].mean().item() if same_mask.any() else 0.0
    diff_sim = sim_matrix[diff_mask].mean().item() if diff_mask.any() else 0.0
    return {
        "same_player_sim_mean": round(same_sim, 5),
        "diff_player_sim_mean": round(diff_sim, 5),
        "similarity_gap": round(same_sim - diff_sim, 5),
    }


def _role_coherence(
    sim_matrix: torch.Tensor,
    labels: torch.Tensor,
    positions: List[str],
    k: int = 10,
) -> Dict[str, float]:
    """% of top-K results in the same functional position group."""
    N = sim_matrix.shape[0]
    groups = [get_position_group(p) for p in positions]
    hits = 0
    total = 0
    for i in range(N):
        sims = sim_matrix[i].clone()
        sims[i] = float("-inf")
        _, topk_idx = torch.topk(sims, min(k, N - 1))
        query_group = groups[i]
        for j in topk_idx.tolist():
            total += 1
            if groups[j] == query_group:
                hits += 1
    coherence = hits / total if total > 0 else 0.0
    return {"role_coherence_at_k": round(coherence, 4), "k": k}


def _cold_start_recall(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    event_counts: torch.Tensor,
    k: int = 10,
    buckets: List[int] = [0, 50, 100, 500],
) -> Dict[str, float]:
    """Recall@10 stratified by event-count buckets."""
    results = {}
    for lo, hi in zip(buckets, buckets[1:] + [int(1e9)]):
        mask = (event_counts >= lo) & (event_counts < hi)
        if mask.sum() < 2:
            continue
        sub_emb = embeddings[mask]
        sub_lab = labels[mask]
        r = compute_recall_at_k(sub_emb, sub_lab, k_values=[k])
        key = f"recall@{k}_events_{lo}-{hi}"
        results[key] = round(r[f"recall_at_{k}"], 4)
    return results


# ── main entry point ────────────────────────────────────────────────

def run_evaluation(
    embeddings_path: str,
    metadata_path: Optional[str] = None,
    k_values: List[int] = [1, 5, 10, 20],
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run full evaluation suite.

    Args:
        embeddings_path: path to a .pt file.
            Expected format: dict with at least ``embeddings`` (Tensor [N, D])
            and ``player_ids`` (Tensor [N]). Optionally ``positions`` (list[str])
            and ``event_counts`` (Tensor [N]).
        metadata_path: optional JSON with per-player metadata.
        k_values: list of K for Recall@K.
        output_path: if given, write JSON report here.

    Returns:
        dict with all computed KPIs.
    """
    t0 = time.time()

    # ── 1. load ───────────────────────────────────────────────────
    data = torch.load(embeddings_path, map_location="cpu", weights_only=False)

    if isinstance(data, dict):
        embeddings = data.get("embeddings") or data.get("player_embeddings")
        player_ids = data.get("player_ids") or data.get("labels")
        positions = data.get("positions", [])
        event_counts = data.get("event_counts")
    elif isinstance(data, torch.Tensor):
        embeddings = data
        player_ids = torch.arange(data.shape[0])
        positions = []
        event_counts = None
    else:
        raise ValueError(f"Unsupported embedding file format: {type(data)}")

    if not isinstance(embeddings, torch.Tensor):
        embeddings = torch.tensor(embeddings, dtype=torch.float32)
    if not isinstance(player_ids, torch.Tensor):
        player_ids = torch.tensor(player_ids, dtype=torch.long)
    if event_counts is not None and not isinstance(event_counts, torch.Tensor):
        event_counts = torch.tensor(event_counts, dtype=torch.long)

    N, D = embeddings.shape
    print(f"Loaded {N} embeddings of dim {D} from {embeddings_path}")

    report: Dict[str, Any] = {
        "source": str(embeddings_path),
        "n_players": N,
        "embedding_dim": D,
    }

    # ── 2. core retrieval metrics ────────────────────────────────
    recall = compute_recall_at_k(embeddings, player_ids, k_values)
    report["retrieval"] = {k: round(v, 4) for k, v in recall.items()}

    for k in [5, 10]:
        ndcg = compute_ndcg(embeddings, player_ids, k)
        report["retrieval"][f"ndcg_at_{k}"] = round(ndcg, 4)

    # ── 3. similarity gap ────────────────────────────────────────
    sim_matrix = compute_similarity_matrix(embeddings, metric="cosine")
    report["similarity_gap"] = _similarity_gap(sim_matrix, player_ids)

    # ── 4. embedding diagnostics ─────────────────────────────────
    stats = compute_embedding_statistics(embeddings)
    report["embedding_diagnostics"] = {k: round(v, 5) for k, v in stats.items()}

    # ── 5. role coherence (if positions available) ────────────────
    if positions:
        report["role_coherence"] = _role_coherence(sim_matrix, player_ids, positions, k=10)

    # ── 6. cold-start analysis (if event counts available) ────────
    if event_counts is not None:
        report["cold_start"] = _cold_start_recall(embeddings, player_ids, event_counts)

    report["wall_time_seconds"] = round(time.time() - t0, 2)

    # ── 7. write report ──────────────────────────────────────────
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Report written to {output_path}")

    return report


# ── CLI ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Player Similarity Evaluation Harness")
    parser.add_argument("--embeddings", required=True, help="Path to embeddings .pt file")
    parser.add_argument("--metadata", default=None, help="Path to player metadata JSON")
    parser.add_argument(
        "--output", default="reports/eval_report.json", help="Output JSON report path"
    )
    parser.add_argument(
        "--k-values", nargs="+", type=int, default=[1, 5, 10, 20],
        help="K values for Recall@K",
    )
    args = parser.parse_args()

    report = run_evaluation(
        embeddings_path=args.embeddings,
        metadata_path=args.metadata,
        k_values=args.k_values,
        output_path=args.output,
    )

    print("\n=== Evaluation Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
