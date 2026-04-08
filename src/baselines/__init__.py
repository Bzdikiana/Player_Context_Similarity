"""
Baseline models for player similarity comparison.
"""

from .ratio_similarity import (
    RatioSimilarityConfig,
    RatioBasedSimilarity,
    RatioSimilarityBaseline,
    RoleDiscovery,
)
from .optimal_transport import (
    OTPlayerSimilarity,
    OTSimilarityResult,
    sinkhorn_distance,
)

__all__ = [
    "RatioSimilarityConfig",
    "RatioBasedSimilarity",
    "RatioSimilarityBaseline",
    "RoleDiscovery",
    "OTPlayerSimilarity",
    "OTSimilarityResult",
    "sinkhorn_distance",
]
