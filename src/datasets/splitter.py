"""
Match-level DataSplitter

Splits matches into train / val / test sets ensuring no match
appears in more than one split, preventing data leakage.
"""

import random
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

from ..schema_contracts import EventRecord


class DataSplitter:
    """
    Deterministic, match-level train/val/test split.

    All events from a given match end up in the same partition so
    the model is never evaluated on events it has already seen.
    """

    def __init__(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ):
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

        # populated after fit()
        self.train_match_ids: List[int] = []
        self.val_match_ids: List[int] = []
        self.test_match_ids: List[int] = []

    # ------------------------------------------------------------------
    def fit(self, events: List[EventRecord]) -> "DataSplitter":
        """Compute the split from an event list (idempotent for same seed)."""
        match_ids = sorted({e.match_id for e in events})
        rng = random.Random(self.seed)
        rng.shuffle(match_ids)

        n = len(match_ids)
        n_train = int(n * self.train_ratio)
        n_val = int(n * self.val_ratio)

        self.train_match_ids = match_ids[:n_train]
        self.val_match_ids = match_ids[n_train : n_train + n_val]
        self.test_match_ids = match_ids[n_train + n_val :]
        return self

    # ------------------------------------------------------------------
    def split(
        self, events: List[EventRecord]
    ) -> Tuple[List[EventRecord], List[EventRecord], List[EventRecord]]:
        """
        Return (train_events, val_events, test_events).
        Call ``fit()`` first or pass events to ``fit_split()``.
        """
        if not self.train_match_ids:
            self.fit(events)

        train_set = set(self.train_match_ids)
        val_set = set(self.val_match_ids)
        test_set = set(self.test_match_ids)

        train_events, val_events, test_events = [], [], []
        for ev in events:
            if ev.match_id in train_set:
                train_events.append(ev)
            elif ev.match_id in val_set:
                val_events.append(ev)
            elif ev.match_id in test_set:
                test_events.append(ev)
            # events from unknown matches are silently dropped

        return train_events, val_events, test_events

    def fit_split(
        self, events: List[EventRecord]
    ) -> Tuple[List[EventRecord], List[EventRecord], List[EventRecord]]:
        """Convenience: fit + split in one call."""
        self.fit(events)
        return self.split(events)

    # ------------------------------------------------------------------
    def summary(self) -> Dict[str, int]:
        return {
            "train_matches": len(self.train_match_ids),
            "val_matches": len(self.val_match_ids),
            "test_matches": len(self.test_match_ids),
        }
