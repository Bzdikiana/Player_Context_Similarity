"""
Optimal Transport Baseline for Player Similarity

Instead of compressing each player into a single vector, this module
represents each player as a *distribution* over their event embeddings
and compares players using Wasserstein (Earth Mover's) distance via the
Sinkhorn algorithm (differentiable, GPU-friendly).

Why this matters:
- A single embedding is a lossy summary.  Two players with the same
  *average* style but different *variability* look identical in the
  embedding space.
- A player who passes short 90% of the time and occasionally launches
  a long ball has a bimodal event distribution.
- OT captures this distributional difference natively.

Usage (standalone, parallel to embedding-based search):

    from src.baselines.optimal_transport import OTPlayerSimilarity

    ot = OTPlayerSimilarity(
        event_embeddings=all_event_embeddings,   # [E, 128]
        event_metadata=event_metadata,            # list of dicts with player_id
        min_events=50,
    )

    # Distance matrix (lower = more similar)
    D = ot.pairwise_distances()

    # Top-k similar to a player
    results = ot.find_similar(player_id=12345, k=10)
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from dataclasses import dataclass


@dataclass
class OTSimilarityResult:
    """Result container for OT-based similarity search."""
    player_ids: List[int]
    distances: List[float]    # Wasserstein distances (lower = more similar)
    ranks: List[int]


def sinkhorn_distance(
    a: torch.Tensor,
    b: torch.Tensor,
    cost_matrix: torch.Tensor,
    reg: float = 0.1,
    max_iter: int = 50,
) -> torch.Tensor:
    """
    Compute the entropy-regularised Wasserstein distance via Sinkhorn.

    Args:
        a: [n] source distribution weights (must sum to 1)
        b: [m] target distribution weights (must sum to 1)
        cost_matrix: [n, m] pairwise cost between support points
        reg: Entropic regularisation (lower = closer to true Wasserstein)
        max_iter: Sinkhorn iterations

    Returns:
        Scalar Wasserstein distance estimate.
    """
    K = torch.exp(-cost_matrix / reg)          # [n, m]

    u = torch.ones_like(a)
    for _ in range(max_iter):
        v = b / (K.t() @ u + 1e-10)
        u = a / (K @ v + 1e-10)

    # Transport plan T = diag(u) @ K @ diag(v)
    # Cost = <T, C> = sum_ij u_i K_ij v_j C_ij
    transport_cost = (u[:, None] * K * v[None, :] * cost_matrix).sum()
    return transport_cost


def _euclidean_cost_matrix(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean cost matrix between rows of X and Y."""
    # ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x·y
    x2 = (X * X).sum(dim=-1, keepdim=True)      # [n, 1]
    y2 = (Y * Y).sum(dim=-1, keepdim=True).t()   # [1, m]
    return (x2 + y2 - 2.0 * X @ Y.t()).clamp(min=0.0)


class OTPlayerSimilarity:
    """
    Optimal Transport based player similarity.

    Each player is a uniform distribution over their event embeddings.
    Similarity = negative Sinkhorn distance.
    """

    def __init__(
        self,
        event_embeddings: torch.Tensor,
        event_metadata: List[Dict],
        min_events: int = 50,
        max_events: int = 256,
        sinkhorn_reg: float = 0.1,
        sinkhorn_iter: int = 50,
        subsample_seed: int = 42,
    ):
        """
        Args:
            event_embeddings: [E, D] cached GNN event embeddings.
            event_metadata: List of dicts; each must have 'player_id'.
            min_events: Minimum events per player to include.
            max_events: Max events per player (subsampled for cost).
            sinkhorn_reg: Entropic regularisation parameter.
            sinkhorn_iter: Number of Sinkhorn iterations.
            subsample_seed: Random seed for deterministic subsampling.
        """
        self.reg = sinkhorn_reg
        self.max_iter = sinkhorn_iter
        self.max_events = max_events

        # Group event indices by player
        player_events: Dict[int, List[int]] = defaultdict(list)
        for idx, meta in enumerate(event_metadata):
            pid = meta.get('player_id', -1)
            if pid > 0:
                player_events[pid].append(idx)

        # Filter by min_events and optionally subsample
        rng = np.random.RandomState(subsample_seed)
        self.player_ids: List[int] = []
        self.player_embs: Dict[int, torch.Tensor] = {}

        for pid, idxs in player_events.items():
            if len(idxs) < min_events:
                continue
            if len(idxs) > max_events:
                idxs = rng.choice(idxs, size=max_events, replace=False).tolist()
            self.player_ids.append(pid)
            self.player_embs[pid] = event_embeddings[idxs]  # [n_i, D]

        self.player_ids.sort()
        self._pid_to_idx = {pid: i for i, pid in enumerate(self.player_ids)}

    @property
    def n_players(self) -> int:
        return len(self.player_ids)

    def distance(self, pid_a: int, pid_b: int) -> float:
        """Compute Sinkhorn distance between two players."""
        X = self.player_embs[pid_a]
        Y = self.player_embs[pid_b]

        # Uniform weights
        a = torch.ones(X.shape[0]) / X.shape[0]
        b = torch.ones(Y.shape[0]) / Y.shape[0]

        C = _euclidean_cost_matrix(X, Y)
        return sinkhorn_distance(a, b, C, reg=self.reg, max_iter=self.max_iter).item()

    def pairwise_distances(
        self,
        player_subset: Optional[List[int]] = None,
        verbose: bool = True,
    ) -> Tuple[torch.Tensor, List[int]]:
        """
        Compute full pairwise Sinkhorn distance matrix.

        Args:
            player_subset: Optional list of player IDs (default: all).
            verbose: Print progress.

        Returns:
            (D, pids) where D is [N, N] distance matrix, pids is the
            player ID list in the same order.
        """
        pids = player_subset or self.player_ids
        N = len(pids)
        D = torch.zeros(N, N)

        total = N * (N - 1) // 2
        done = 0

        for i in range(N):
            for j in range(i + 1, N):
                d = self.distance(pids[i], pids[j])
                D[i, j] = d
                D[j, i] = d
                done += 1
                if verbose and done % max(1, total // 10) == 0:
                    print(f'  OT pairwise: {done}/{total} ({100*done/total:.0f}%)')

        return D, pids

    def find_similar(
        self,
        player_id: int,
        k: int = 10,
        candidates: Optional[List[int]] = None,
    ) -> OTSimilarityResult:
        """
        Find the k most similar players by OT distance.

        Args:
            player_id: Query player.
            k: Number of results.
            candidates: Optional subset to search over.

        Returns:
            OTSimilarityResult (lower distance = more similar).
        """
        pids = candidates or self.player_ids
        pids = [p for p in pids if p != player_id]

        distances = []
        for pid in pids:
            distances.append(self.distance(player_id, pid))

        # Sort by distance (ascending = most similar first)
        order = np.argsort(distances)[:k]

        return OTSimilarityResult(
            player_ids=[pids[i] for i in order],
            distances=[distances[i] for i in order],
            ranks=list(range(1, len(order) + 1)),
        )

    def compare_with_cosine(
        self,
        cosine_embeddings: torch.Tensor,
        cosine_player_ids: List[int],
        sample_players: Optional[List[int]] = None,
        k: int = 10,
    ) -> Dict[str, object]:
        """
        Compare OT rankings with cosine-embedding rankings for a set
        of sample players.  Useful for evaluating how much distributional
        information the single-vector embedding loses.

        Returns a dict with per-player overlap statistics.
        """
        cos_pid_to_idx = {pid: i for i, pid in enumerate(cosine_player_ids)}
        common_pids = sorted(set(self.player_ids) & set(cosine_player_ids))

        if sample_players is None:
            rng = np.random.RandomState(0)
            sample_players = rng.choice(
                common_pids, size=min(50, len(common_pids)), replace=False,
            ).tolist()

        results = []
        for pid in sample_players:
            if pid not in self._pid_to_idx or pid not in cos_pid_to_idx:
                continue

            # OT top-k
            ot_result = self.find_similar(pid, k=k, candidates=common_pids)
            ot_set = set(ot_result.player_ids)

            # Cosine top-k
            qi = cos_pid_to_idx[pid]
            q_emb = cosine_embeddings[qi]
            sims = F.cosine_similarity(
                q_emb.unsqueeze(0), cosine_embeddings, dim=-1,
            )
            sims[qi] = -2.0  # exclude self
            # filter to common_pids only
            cos_mask = torch.full_like(sims, -2.0)
            for cpid in common_pids:
                if cpid != pid:
                    cos_mask[cos_pid_to_idx[cpid]] = sims[cos_pid_to_idx[cpid]]
            top_cos_idx = torch.argsort(cos_mask, descending=True)[:k]
            cos_set = {cosine_player_ids[i.item()] for i in top_cos_idx}

            overlap = len(ot_set & cos_set)
            results.append({
                'player_id': pid,
                'overlap_at_k': overlap,
                'overlap_pct': overlap / k,
                'ot_top': ot_result.player_ids[:3],
                'cos_top': [cosine_player_ids[i.item()] for i in top_cos_idx[:3]],
            })

        avg_overlap = np.mean([r['overlap_pct'] for r in results])
        return {
            'avg_overlap_at_k': float(avg_overlap),
            'k': k,
            'n_sample': len(results),
            'per_player': results,
        }
