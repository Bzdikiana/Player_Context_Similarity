"""
Temporal Sequence Builder

Builds per-player chronological sequences of event embeddings
for the temporal Transformer encoder.
"""

import numpy as np
import torch
from typing import List, Dict, Tuple, Optional, Any, Set
from dataclasses import dataclass, field
from collections import defaultdict

from ..schema_contracts import EventRecord, PlayerRef


@dataclass
class TemporalSequenceConfig:
    """Configuration for temporal sequence construction."""
    # Sequence settings
    max_sequence_length: int = 512       # Max events per player sequence
    min_sequence_length: int = 10        # Minimum events required
    
    # Time encoding
    use_time_encoding: bool = True       # Add positional time encodings
    time_encoding_dim: int = 32          # Dimension of time encodings
    
    # Event embedding settings
    event_embedding_dim: int = 128       # Expected dim from event GNN
    
    # Padding
    pad_sequences: bool = True           # Pad shorter sequences
    pad_value: float = 0.0               # Value for padding
    
    # ── Possession-aware sequence construction ─────────────────────────
    # "actor_events" = legacy flat actor event sequences
    # "possession_windows" = group events into possession windows first
    sequence_mode: str = "actor_events"
    
    # How to pool event embeddings within a possession
    # "mean" or "attention"
    possession_pooling: str = "mean"
    
    # Minimum possessions required when using possession_windows mode
    min_possessions: int = 5
    
    # Maximum possessions per player sequence (replaces max_sequence_length
    # when sequence_mode == "possession_windows")
    max_possessions: int = 256
    
    # Include possessions where the player appears in the freeze frame
    # (not just as actor). Only effective when the data has freeze-frame roles.
    include_freeze_frame_participation: bool = False


@dataclass
class PlayerSequence:
    """
    Temporal sequence for a single player.
    
    Attributes:
        player_id: Unique player identifier
        event_ids: List of event IDs in chronological order
        event_embeddings: [L, D] tensor of event embeddings
        time_positions: [L] tensor of normalized time positions
        attention_mask: [L] mask for valid positions
        match_ids: List of match IDs for each event
        sequence_length: Number of actual events (before padding)
    """
    player_id: int
    event_ids: List[str]
    event_embeddings: torch.Tensor
    time_positions: torch.Tensor
    attention_mask: torch.Tensor
    match_ids: List[int]
    sequence_length: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to(self, device: torch.device) -> "PlayerSequence":
        """Move tensors to device."""
        return PlayerSequence(
            player_id=self.player_id,
            event_ids=self.event_ids,
            event_embeddings=self.event_embeddings.to(device),
            time_positions=self.time_positions.to(device),
            attention_mask=self.attention_mask.to(device),
            match_ids=self.match_ids,
            sequence_length=self.sequence_length,
            metadata=self.metadata,
        )


@dataclass
class PlayerSequenceBatch:
    """
    Batched player sequences for efficient processing.
    
    Attributes:
        player_ids: [B] tensor of player IDs
        event_embeddings: [B, L, D] batched event embeddings
        time_positions: [B, L] batched time positions
        attention_mask: [B, L] batched attention masks
        sequence_lengths: [B] actual sequence lengths
    """
    player_ids: torch.Tensor
    event_embeddings: torch.Tensor
    time_positions: torch.Tensor
    attention_mask: torch.Tensor
    sequence_lengths: torch.Tensor
    
    def to(self, device: torch.device) -> "PlayerSequenceBatch":
        """Move tensors to device."""
        return PlayerSequenceBatch(
            player_ids=self.player_ids.to(device),
            event_embeddings=self.event_embeddings.to(device),
            time_positions=self.time_positions.to(device),
            attention_mask=self.attention_mask.to(device),
            sequence_lengths=self.sequence_lengths.to(device),
        )
    
    @property
    def batch_size(self) -> int:
        return self.player_ids.shape[0]
    
    @property
    def max_length(self) -> int:
        return self.event_embeddings.shape[1]


@dataclass
class PossessionWindow:
    """
    A single possession window: a contiguous phase of play.

    Attributes:
        possession_id: StatsBomb possession number (unique within a match).
        match_id: Match this possession belongs to.
        possession_team_id: Team in possession.
        events: Chronologically ordered events inside this possession.
        event_indices: Original indices into the flat event list (for
            looking up pre-computed event embeddings).
        start_time: Normalised start time of the possession ([0, 1]).
        end_time: Normalised end time of the possession ([0, 1]).
    """
    possession_id: int
    match_id: int
    possession_team_id: Optional[int]
    events: List[EventRecord]
    event_indices: List[int]
    start_time: float = 0.0
    end_time: float = 0.0


class TemporalSequenceBuilder:
    """
    Builds temporal sequences of events per player.
    
    This builder takes event embeddings (from the event GNN) and organizes them
    into chronological sequences per player for the temporal Transformer.
    
    The temporal order captures how a player's involvement evolves over time,
    which is crucial for learning dynamic playing styles.
    
    Supports two modes (controlled by ``config.sequence_mode``):
    
    * **actor_events** (legacy) – flat chronological actor events.
    * **possession_windows** – events grouped into possession phases,
      pooled within each possession, then fed as an ordered sequence of
      possession embeddings.
    
    Usage:
        builder = TemporalSequenceBuilder(config)
        
        # Group events by player
        player_events = builder.group_events_by_player(events)
        
        # Build sequences (after getting event embeddings from GNN)
        sequences = builder.build_sequences(player_events, event_embeddings)
        
        # Batch for model input
        batch = builder.batch_sequences(sequences)
    """
    
    def __init__(self, config: Optional[TemporalSequenceConfig] = None):
        """Initialize the builder with configuration."""
        self.config = config or TemporalSequenceConfig()
    
    def group_events_by_player(
        self,
        events: List[EventRecord],
        actor_only: bool = True,
    ) -> Dict[int, List[Tuple[EventRecord, int]]]:
        """
        Group events by player ID with their indices.
        
        Args:
            events: List of EventRecord objects (should be sorted by time)
            actor_only: If True, only include events where player is the actor
            
        Returns:
            Dict mapping player_id -> List[(event, original_index)]
        """
        player_events = defaultdict(list)
        
        for idx, event in enumerate(events):
            if actor_only:
                # Only include actor
                if event.actor:
                    player_events[event.actor.player_id].append((event, idx))
            else:
                # Include all players in the event
                for player in event.players:
                    player_events[player.player_id].append((event, idx))
        
        return dict(player_events)
    
    def _compute_time_position(
        self,
        event: EventRecord,
        reference_time: float = 0.0,
    ) -> float:
        """
        Compute normalized time position for an event.
        
        Args:
            event: EventRecord object
            reference_time: Reference time for normalization
            
        Returns:
            Normalized time position in [0, 1] range
        """
        # Compute absolute time in seconds
        period_offset = {1: 0, 2: 45 * 60, 3: 90 * 60, 4: 105 * 60, 5: 120 * 60}
        offset = period_offset.get(event.context.period, 0)
        
        event_time = offset + (event.context.minute * 60) + event.context.second
        
        # Normalize to [0, 1] based on 120 minutes max
        max_time = 120 * 60  # 120 minutes in seconds
        return min(event_time / max_time, 1.0)
    
    def _generate_time_encoding(
        self,
        time_positions: np.ndarray,
        dim: int,
    ) -> np.ndarray:
        """
        Generate sinusoidal time encodings.
        
        Args:
            time_positions: [L] array of normalized time positions
            dim: Encoding dimension
            
        Returns:
            [L, dim] array of time encodings
        """
        L = len(time_positions)
        encodings = np.zeros((L, dim), dtype=np.float32)
        
        # Sinusoidal encoding
        for i in range(dim // 2):
            freq = 1.0 / (10000 ** (2 * i / dim))
            encodings[:, 2 * i] = np.sin(time_positions * freq * 1000)
            encodings[:, 2 * i + 1] = np.cos(time_positions * freq * 1000)
        
        return encodings
    
    def build_sequence(
        self,
        player_id: int,
        player_events: List[Tuple[EventRecord, int]],
        event_embeddings: torch.Tensor,
    ) -> Optional[PlayerSequence]:
        """
        Build a temporal sequence for a single player.
        
        Args:
            player_id: Player identifier
            player_events: List of (event, index) tuples for this player
            event_embeddings: [N, D] tensor of all event embeddings
            
        Returns:
            PlayerSequence or None if insufficient events
        """
        # Check minimum length
        if len(player_events) < self.config.min_sequence_length:
            return None
        
        # Sort by time (should already be sorted, but ensure)
        player_events = sorted(
            player_events,
            key=lambda x: (x[0].context.period, x[0].context.minute, x[0].context.second)
        )
        
        # Truncate to max length
        if len(player_events) > self.config.max_sequence_length:
            # Keep most recent events
            player_events = player_events[-self.config.max_sequence_length:]
        
        seq_length = len(player_events)
        
        # Extract event embeddings and metadata
        event_ids = []
        match_ids = []
        time_positions = []
        embedding_indices = []
        
        for event, idx in player_events:
            event_ids.append(event.event_id)
            match_ids.append(event.match_id)
            time_positions.append(self._compute_time_position(event))
            embedding_indices.append(idx)
        
        # Get embeddings for this player's events
        embeddings = event_embeddings[embedding_indices]  # [L, D]
        
        # Pad if needed
        if self.config.pad_sequences and seq_length < self.config.max_sequence_length:
            pad_length = self.config.max_sequence_length - seq_length
            pad_tensor = torch.full(
                (pad_length, embeddings.shape[1]),
                self.config.pad_value,
                dtype=embeddings.dtype,
            )
            embeddings = torch.cat([embeddings, pad_tensor], dim=0)
            
            # Pad other lists
            event_ids.extend([""] * pad_length)
            match_ids.extend([-1] * pad_length)
            time_positions.extend([0.0] * pad_length)
        
        # Convert to tensors
        time_positions_tensor = torch.tensor(time_positions, dtype=torch.float32)
        
        # Build attention mask (True for valid positions)
        attention_mask = torch.zeros(len(time_positions), dtype=torch.bool)
        attention_mask[:seq_length] = True
        
        # Add time encoding to embeddings if configured
        if self.config.use_time_encoding:
            time_encoding = self._generate_time_encoding(
                np.array(time_positions[:seq_length]),
                self.config.time_encoding_dim,
            )
            # Note: time encoding is added in the Transformer, not here
            # This just stores the time positions for the encoder
        
        # Collect metadata
        unique_matches = set(m for m in match_ids if m >= 0)
        metadata = {
            "n_events": seq_length,
            "n_matches": len(unique_matches),
            "match_ids": list(unique_matches),
        }
        
        return PlayerSequence(
            player_id=player_id,
            event_ids=event_ids,
            event_embeddings=embeddings,
            time_positions=time_positions_tensor,
            attention_mask=attention_mask,
            match_ids=match_ids,
            sequence_length=seq_length,
            metadata=metadata,
        )
    
    def build_sequences(
        self,
        events: List[EventRecord],
        event_embeddings: torch.Tensor,
        actor_only: bool = True,
        min_events: Optional[int] = None,
        possession_pooling_module: Optional[Any] = None,
    ) -> Dict[int, PlayerSequence]:
        """
        Build temporal sequences for all players.

        Dispatches to the legacy actor-event pipeline or to the new
        possession-window pipeline depending on ``config.sequence_mode``.
        
        Args:
            events: List of EventRecord objects (sorted by time)
            event_embeddings: [N, D] tensor of event embeddings from GNN
            actor_only: Only include events where player is actor
            min_events: Minimum events for inclusion (overrides config)
            possession_pooling_module: Optional nn.Module used for
                attention-based within-possession pooling.  Only needed
                when ``sequence_mode == "possession_windows"`` and
                ``possession_pooling == "attention"``.
            
        Returns:
            Dict mapping player_id -> PlayerSequence
        """
        if self.config.sequence_mode == "possession_windows":
            return self._build_possession_sequences(
                events=events,
                event_embeddings=event_embeddings,
                actor_only=actor_only,
                min_possessions=min_events,
                pooling_module=possession_pooling_module,
            )

        # ── Legacy actor_events mode ─────────────────────────────────
        if min_events is not None:
            original_min = self.config.min_sequence_length
            self.config.min_sequence_length = min_events
        
        # Group events by player
        player_events = self.group_events_by_player(events, actor_only)
        
        # Build sequences
        sequences = {}
        for player_id, events_with_idx in player_events.items():
            sequence = self.build_sequence(player_id, events_with_idx, event_embeddings)
            if sequence is not None:
                sequences[player_id] = sequence
        
        if min_events is not None:
            self.config.min_sequence_length = original_min
        
        return sequences

    # ═══════════════════════════════════════════════════════════════════
    #  Possession-aware sequence construction
    # ═══════════════════════════════════════════════════════════════════

    def group_events_by_possession(
        self,
        events: List[EventRecord],
    ) -> Dict[Tuple[int, int], PossessionWindow]:
        """
        Group events into possession windows using StatsBomb's
        ``possession`` field on each ``EventRecord``.

        If no event has a ``possession`` id, falls back to a simple
        heuristic that segments events by changes in
        ``possession_team_id`` (or, if that is also missing, treats
        each match as a single window).

        Args:
            events: Chronologically sorted event list.

        Returns:
            Dict mapping ``(match_id, possession_id)`` ->
            ``PossessionWindow``.
        """
        windows: Dict[Tuple[int, int], PossessionWindow] = {}

        has_possession_field = any(e.possession is not None for e in events)

        if has_possession_field:
            # ── Use StatsBomb possession id directly ─────────────
            for idx, ev in enumerate(events):
                key = (ev.match_id, ev.possession or 0)
                if key not in windows:
                    windows[key] = PossessionWindow(
                        possession_id=ev.possession or 0,
                        match_id=ev.match_id,
                        possession_team_id=ev.possession_team_id,
                        events=[],
                        event_indices=[],
                    )
                windows[key].events.append(ev)
                windows[key].event_indices.append(idx)
        else:
            # ── Fallback: segment by team control changes ────────
            current_key = None
            running_id = 0
            for idx, ev in enumerate(events):
                team = ev.possession_team_id or (ev.actor.team_id if ev.actor else None)
                candidate_key = (ev.match_id, team)
                if candidate_key != current_key:
                    running_id += 1
                    current_key = candidate_key
                key = (ev.match_id, running_id)
                if key not in windows:
                    windows[key] = PossessionWindow(
                        possession_id=running_id,
                        match_id=ev.match_id,
                        possession_team_id=team,
                        events=[],
                        event_indices=[],
                    )
                windows[key].events.append(ev)
                windows[key].event_indices.append(idx)

        # ── Fill start_time / end_time on each window ────────────
        for win in windows.values():
            win.start_time = self._compute_time_position(win.events[0])
            win.end_time = self._compute_time_position(win.events[-1])

        return windows

    def _player_involved_in_possession(
        self,
        player_id: int,
        window: PossessionWindow,
    ) -> bool:
        """Return True if ``player_id`` participated in this possession."""
        for ev in window.events:
            # Actor involvement
            if ev.actor and ev.actor.player_id == player_id:
                return True
            # Freeze-frame participation (optional)
            if self.config.include_freeze_frame_participation:
                for p in ev.players:
                    if p.player_id == player_id:
                        return True
        return False

    def _pool_possession_mean(
        self,
        embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Mean-pool a set of event embeddings within a possession.

        Args:
            embeddings: [K, D] event embeddings for one possession.

        Returns:
            [D] possession embedding.
        """
        return embeddings.mean(dim=0)

    def _pool_possession(
        self,
        embeddings: torch.Tensor,
        pooling_module: Optional[Any] = None,
    ) -> torch.Tensor:
        """Pool event embeddings within a single possession.

        Args:
            embeddings: [K, D] event embeddings for one possession.
            pooling_module: Optional ``PossessionAttentionPooling`` module
                for attention-based pooling.

        Returns:
            [D] possession embedding.
        """
        if self.config.possession_pooling == "attention" and pooling_module is not None:
            # Module expects [1, K, D] and a mask [1, K]
            mask = torch.ones(1, embeddings.shape[0], dtype=torch.bool,
                              device=embeddings.device)
            return pooling_module(embeddings.unsqueeze(0), mask).squeeze(0)
        # Default: mean pooling
        return self._pool_possession_mean(embeddings)

    def build_possession_sequence(
        self,
        player_id: int,
        player_possessions: List[PossessionWindow],
        event_embeddings: torch.Tensor,
        pooling_module: Optional[Any] = None,
    ) -> Optional[PlayerSequence]:
        """Build a ``PlayerSequence`` from possession windows.

        Each possession window is pooled into a single embedding, and the
        resulting sequence of possession embeddings is exactly what the
        temporal encoder will see.

        Args:
            player_id: Target player.
            player_possessions: Chronologically ordered list of
                ``PossessionWindow`` objects the player was involved in.
            event_embeddings: [N, D] all event embeddings.
            pooling_module: Optional attention pooling module.

        Returns:
            ``PlayerSequence`` or ``None`` if too few possessions.
        """
        min_required = self.config.min_possessions
        if len(player_possessions) < min_required:
            return None

        # Truncate to max_possessions (keep most recent)
        if len(player_possessions) > self.config.max_possessions:
            player_possessions = player_possessions[-self.config.max_possessions:]

        n_poss = len(player_possessions)
        embed_dim = event_embeddings.shape[1]

        poss_embeddings = []
        time_positions = []
        event_ids_all: List[str] = []
        match_ids_all: List[int] = []

        for win in player_possessions:
            # Gather event embeddings for this possession
            indices = win.event_indices
            embs = event_embeddings[indices]  # [K, D]

            poss_emb = self._pool_possession(embs, pooling_module)
            poss_embeddings.append(poss_emb)

            # Time position: midpoint of the possession window
            mid_time = (win.start_time + win.end_time) / 2.0
            time_positions.append(mid_time)

            event_ids_all.append(win.events[0].event_id)
            match_ids_all.append(win.match_id)

        # Stack possession embeddings [n_poss, D]
        poss_tensor = torch.stack(poss_embeddings, dim=0)
        time_tensor = torch.tensor(time_positions, dtype=torch.float32)

        # ── Compute inter-possession time gaps as extra signal ───
        # Stored in metadata so downstream code can optionally use it.
        time_gaps = [0.0]
        for i in range(1, n_poss):
            time_gaps.append(time_positions[i] - time_positions[i - 1])
        time_gaps_tensor = torch.tensor(time_gaps, dtype=torch.float32)

        # Pad to max_possessions
        max_len = self.config.max_possessions
        if self.config.pad_sequences and n_poss < max_len:
            pad_len = max_len - n_poss
            poss_tensor = torch.cat([
                poss_tensor,
                torch.full((pad_len, embed_dim), self.config.pad_value,
                           dtype=poss_tensor.dtype),
            ], dim=0)
            time_tensor = torch.cat([
                time_tensor,
                torch.zeros(pad_len, dtype=torch.float32),
            ])
            time_gaps_tensor = torch.cat([
                time_gaps_tensor,
                torch.zeros(pad_len, dtype=torch.float32),
            ])
            event_ids_all.extend([""] * pad_len)
            match_ids_all.extend([-1] * pad_len)

        attention_mask = torch.zeros(poss_tensor.shape[0], dtype=torch.bool)
        attention_mask[:n_poss] = True

        unique_matches = set(m for m in match_ids_all if m >= 0)
        metadata = {
            "n_possessions": n_poss,
            "n_events": sum(len(w.events) for w in player_possessions),
            "n_matches": len(unique_matches),
            "match_ids": list(unique_matches),
            "sequence_mode": "possession_windows",
            "time_gaps": time_gaps_tensor,
        }

        return PlayerSequence(
            player_id=player_id,
            event_ids=event_ids_all,
            event_embeddings=poss_tensor,
            time_positions=time_tensor,
            attention_mask=attention_mask,
            match_ids=match_ids_all,
            sequence_length=n_poss,
            metadata=metadata,
        )

    def _build_possession_sequences(
        self,
        events: List[EventRecord],
        event_embeddings: torch.Tensor,
        actor_only: bool = True,
        min_possessions: Optional[int] = None,
        pooling_module: Optional[Any] = None,
    ) -> Dict[int, PlayerSequence]:
        """Build possession-window sequences for every qualifying player.

        Args:
            events: Sorted event list.
            event_embeddings: [N, D] pre-computed event embeddings.
            actor_only: Legacy flag — when True, only possessions where
                the player was an actor are included.  When False,
                freeze-frame participation is used (if enabled in config).
            min_possessions: Override for ``config.min_possessions``.
            pooling_module: Optional attention pooling module.

        Returns:
            Dict mapping ``player_id`` -> ``PlayerSequence``.
        """
        saved_min = self.config.min_possessions
        if min_possessions is not None:
            self.config.min_possessions = min_possessions

        # 1. Build possession windows
        windows = self.group_events_by_possession(events)

        # 2. Collect all unique player ids
        player_ids: Set[int] = set()
        for win in windows.values():
            for ev in win.events:
                if ev.actor:
                    player_ids.add(ev.actor.player_id)
                if not actor_only and self.config.include_freeze_frame_participation:
                    for p in ev.players:
                        player_ids.add(p.player_id)

        # 3. Sort windows chronologically (by match then time)
        sorted_windows = sorted(
            windows.values(),
            key=lambda w: (w.match_id, w.start_time),
        )

        # 4. For each player, collect relevant possessions
        sequences: Dict[int, PlayerSequence] = {}
        for pid in player_ids:
            player_poss = [
                w for w in sorted_windows
                if self._player_involved_in_possession(pid, w)
            ]
            seq = self.build_possession_sequence(
                pid, player_poss, event_embeddings, pooling_module,
            )
            if seq is not None:
                sequences[pid] = seq

        self.config.min_possessions = saved_min
        return sequences
    
    def batch_sequences(
        self,
        sequences: List[PlayerSequence],
    ) -> PlayerSequenceBatch:
        """
        Batch multiple player sequences for efficient processing.
        
        Args:
            sequences: List of PlayerSequence objects
            
        Returns:
            PlayerSequenceBatch object
        """
        batch_size = len(sequences)
        
        # Find max length in batch (should be same if padded)
        max_len = max(s.event_embeddings.shape[0] for s in sequences)
        embed_dim = sequences[0].event_embeddings.shape[1]
        
        # Initialize batch tensors
        player_ids = torch.tensor([s.player_id for s in sequences], dtype=torch.long)
        event_embeddings = torch.zeros(batch_size, max_len, embed_dim)
        time_positions = torch.zeros(batch_size, max_len)
        attention_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
        sequence_lengths = torch.tensor([s.sequence_length for s in sequences], dtype=torch.long)
        
        # Fill batch
        for i, seq in enumerate(sequences):
            seq_len = seq.event_embeddings.shape[0]
            event_embeddings[i, :seq_len] = seq.event_embeddings
            time_positions[i, :seq_len] = seq.time_positions
            attention_mask[i, :seq_len] = seq.attention_mask
        
        return PlayerSequenceBatch(
            player_ids=player_ids,
            event_embeddings=event_embeddings,
            time_positions=time_positions,
            attention_mask=attention_mask,
            sequence_lengths=sequence_lengths,
        )
    
    def get_player_statistics(
        self,
        events: List[EventRecord],
        actor_only: bool = True,
    ) -> Dict[int, Dict[str, Any]]:
        """
        Get statistics about player event counts.
        
        Useful for determining which players have enough data.
        
        Args:
            events: List of EventRecord objects
            actor_only: Only count events where player is actor
            
        Returns:
            Dict mapping player_id -> statistics dict
        """
        player_events = self.group_events_by_player(events, actor_only)
        
        stats = {}
        for player_id, events_list in player_events.items():
            match_ids = set(e[0].match_id for e in events_list)
            stats[player_id] = {
                "n_events": len(events_list),
                "n_matches": len(match_ids),
                "meets_minimum": len(events_list) >= self.config.min_sequence_length,
            }
        
        return stats


def create_temporal_sequence_builder(
    max_length: int = 512,
    min_length: int = 10,
    event_dim: int = 128,
    sequence_mode: str = "actor_events",
    possession_pooling: str = "mean",
) -> TemporalSequenceBuilder:
    """
    Factory function to create a TemporalSequenceBuilder with common settings.
    
    Args:
        max_length: Maximum sequence length (events or possessions)
        min_length: Minimum sequence length
        event_dim: Event embedding dimension
        sequence_mode: \"actor_events\" or \"possession_windows\"
        possession_pooling: \"mean\" or \"attention\"
        
    Returns:
        Configured TemporalSequenceBuilder
    """
    config = TemporalSequenceConfig(
        max_sequence_length=max_length,
        min_sequence_length=min_length,
        event_embedding_dim=event_dim,
        use_time_encoding=True,
        pad_sequences=True,
        sequence_mode=sequence_mode,
        possession_pooling=possession_pooling,
        max_possessions=max_length,
        min_possessions=min_length,
    )
    return TemporalSequenceBuilder(config)
