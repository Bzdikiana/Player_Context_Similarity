"""
Tests for possession-aware sequence construction.

Validates:
  a. Possessions are grouped correctly from EventRecord.possession.
  b. Event order inside possessions is chronological.
  c. Player sequences contain possession embeddings (not raw events).
  d. Shapes and masks match expected model inputs.
  e. Legacy actor_events mode still works unchanged.
  f. Attention pooling module integrates correctly.
"""

import pytest
import torch

import sys
sys.path.append("../..")

from src.datasets.builders.temporal_sequence_builder import (
    TemporalSequenceBuilder,
    TemporalSequenceConfig,
    PossessionWindow,
    PlayerSequence,
)
from src.datasets.schema_contracts import (
    EventRecord,
    PlayerRef,
    MatchContext,
    Coordinates,
    PlayerRole,
)
from src.models.encoders.temporal_transformer import PossessionAttentionPooling


# ── Helpers ──────────────────────────────────────────────────────────

def _make_event(
    event_id: str,
    match_id: int,
    possession: int,
    possession_team_id: int,
    actor_player_id: int,
    actor_team_id: int,
    period: int = 1,
    minute: int = 10,
    second: float = 0.0,
    players=None,
) -> EventRecord:
    """Create a minimal EventRecord with possession info."""
    actor = PlayerRef(
        player_id=actor_player_id,
        team_id=actor_team_id,
        player_name=f"Player_{actor_player_id}",
        position="Center Midfield",
        role=PlayerRole.ACTOR,
        is_actor=True,
        on_ball=True,
        location=Coordinates(60.0, 40.0),
    )
    all_players = [actor]
    if players:
        all_players.extend(players)

    return EventRecord(
        event_id=event_id,
        match_id=match_id,
        event_type="Pass",
        outcome="Complete",
        context=MatchContext(
            match_id=match_id,
            period=period,
            minute=minute,
            second=second,
            possession_team_id=possession_team_id,
        ),
        actor=actor,
        players=all_players,
        location=Coordinates(60.0, 40.0),
        possession=possession,
        possession_team_id=possession_team_id,
    )


def _make_events_for_two_players():
    """
    Create 12 events across 2 matches and 4 possessions:

    Match 1, Poss 1 (team A): player 1 acts twice
    Match 1, Poss 2 (team B): player 2 acts twice
    Match 1, Poss 3 (team A): player 1 + player 2 each act once
    Match 2, Poss 1 (team A): player 1 acts three times
    """
    events = [
        # Match 1, Possession 1
        _make_event("e1", 100, 1, 10, actor_player_id=1, actor_team_id=10, minute=1, second=0),
        _make_event("e2", 100, 1, 10, actor_player_id=1, actor_team_id=10, minute=1, second=15),
        # Match 1, Possession 2
        _make_event("e3", 100, 2, 20, actor_player_id=2, actor_team_id=20, minute=2, second=0),
        _make_event("e4", 100, 2, 20, actor_player_id=2, actor_team_id=20, minute=2, second=30),
        # Match 1, Possession 3
        _make_event("e5", 100, 3, 10, actor_player_id=1, actor_team_id=10, minute=5, second=0),
        _make_event("e6", 100, 3, 10, actor_player_id=2, actor_team_id=20, minute=5, second=10),
        # Match 2, Possession 1
        _make_event("e7", 200, 1, 10, actor_player_id=1, actor_team_id=10, minute=0, second=30),
        _make_event("e8", 200, 1, 10, actor_player_id=1, actor_team_id=10, minute=1, second=0),
        _make_event("e9", 200, 1, 10, actor_player_id=1, actor_team_id=10, minute=1, second=20),
    ]
    return events


# ── Tests ────────────────────────────────────────────────────────────

class TestPossessionGrouping:
    """a. Possessions are grouped correctly."""

    def test_group_uses_statsbomb_possession_field(self):
        events = _make_events_for_two_players()
        config = TemporalSequenceConfig(sequence_mode="possession_windows", min_possessions=1)
        builder = TemporalSequenceBuilder(config)

        windows = builder.group_events_by_possession(events)

        # 4 windows: (100,1), (100,2), (100,3), (200,1)
        assert len(windows) == 4
        assert (100, 1) in windows
        assert (100, 2) in windows
        assert (100, 3) in windows
        assert (200, 1) in windows

    def test_window_event_counts(self):
        events = _make_events_for_two_players()
        config = TemporalSequenceConfig(sequence_mode="possession_windows", min_possessions=1)
        builder = TemporalSequenceBuilder(config)
        windows = builder.group_events_by_possession(events)

        assert len(windows[(100, 1)].events) == 2
        assert len(windows[(100, 2)].events) == 2
        assert len(windows[(100, 3)].events) == 2
        assert len(windows[(200, 1)].events) == 3

    def test_fallback_when_possession_is_none(self):
        """Fallback segmentation when possession field is missing."""
        events = _make_events_for_two_players()
        # Clear possession fields
        for e in events:
            e.possession = None

        config = TemporalSequenceConfig(sequence_mode="possession_windows", min_possessions=1)
        builder = TemporalSequenceBuilder(config)
        windows = builder.group_events_by_possession(events)

        # Should still produce multiple windows (segmented by team changes)
        assert len(windows) >= 2


class TestEventOrderInsidePossessions:
    """b. Event order inside possessions is chronological."""

    def test_events_sorted_within_window(self):
        events = _make_events_for_two_players()
        config = TemporalSequenceConfig(sequence_mode="possession_windows", min_possessions=1)
        builder = TemporalSequenceBuilder(config)
        windows = builder.group_events_by_possession(events)

        for key, win in windows.items():
            times = [
                (e.context.period, e.context.minute, e.context.second)
                for e in win.events
            ]
            assert times == sorted(times), f"Window {key} events not chronological"

    def test_start_end_times_consistent(self):
        events = _make_events_for_two_players()
        config = TemporalSequenceConfig(sequence_mode="possession_windows", min_possessions=1)
        builder = TemporalSequenceBuilder(config)
        windows = builder.group_events_by_possession(events)

        for win in windows.values():
            assert win.start_time <= win.end_time


class TestPossessionSequenceConstruction:
    """c. Player sequences contain possession embeddings."""

    def test_possession_mode_produces_sequences(self):
        events = _make_events_for_two_players()
        n_events = len(events)
        embed_dim = 32
        fake_embeddings = torch.randn(n_events, embed_dim)

        config = TemporalSequenceConfig(
            sequence_mode="possession_windows",
            min_possessions=1,
            max_possessions=64,
            event_embedding_dim=embed_dim,
            pad_sequences=True,
        )
        builder = TemporalSequenceBuilder(config)
        sequences = builder.build_sequences(events, fake_embeddings)

        # Player 1 is in possessions (100,1), (100,3), (200,1) = 3
        assert 1 in sequences
        assert sequences[1].metadata["sequence_mode"] == "possession_windows"
        assert sequences[1].metadata["n_possessions"] == 3

        # Player 2 is in possessions (100,2), (100,3) = 2
        assert 2 in sequences
        assert sequences[2].metadata["n_possessions"] == 2

    def test_embedding_dim_preserved(self):
        events = _make_events_for_two_players()
        embed_dim = 64
        fake_embeddings = torch.randn(len(events), embed_dim)

        config = TemporalSequenceConfig(
            sequence_mode="possession_windows",
            min_possessions=1,
            max_possessions=16,
            event_embedding_dim=embed_dim,
            pad_sequences=True,
        )
        builder = TemporalSequenceBuilder(config)
        sequences = builder.build_sequences(events, fake_embeddings)

        for seq in sequences.values():
            assert seq.event_embeddings.shape[1] == embed_dim

    def test_time_gaps_stored(self):
        events = _make_events_for_two_players()
        fake_embeddings = torch.randn(len(events), 32)

        config = TemporalSequenceConfig(
            sequence_mode="possession_windows",
            min_possessions=1,
            max_possessions=16,
            event_embedding_dim=32,
        )
        builder = TemporalSequenceBuilder(config)
        sequences = builder.build_sequences(events, fake_embeddings)

        for seq in sequences.values():
            assert "time_gaps" in seq.metadata
            tg = seq.metadata["time_gaps"]
            assert tg[0].item() == 0.0  # first gap is always 0


class TestShapesAndMasks:
    """d. Shapes and masks match expected model inputs."""

    def test_padded_shape(self):
        events = _make_events_for_two_players()
        embed_dim = 32
        max_poss = 8
        fake_embeddings = torch.randn(len(events), embed_dim)

        config = TemporalSequenceConfig(
            sequence_mode="possession_windows",
            min_possessions=1,
            max_possessions=max_poss,
            event_embedding_dim=embed_dim,
            pad_sequences=True,
        )
        builder = TemporalSequenceBuilder(config)
        sequences = builder.build_sequences(events, fake_embeddings)

        for seq in sequences.values():
            assert seq.event_embeddings.shape == (max_poss, embed_dim)
            assert seq.time_positions.shape == (max_poss,)
            assert seq.attention_mask.shape == (max_poss,)

    def test_attention_mask_correct(self):
        events = _make_events_for_two_players()
        fake_embeddings = torch.randn(len(events), 32)

        config = TemporalSequenceConfig(
            sequence_mode="possession_windows",
            min_possessions=1,
            max_possessions=16,
            event_embedding_dim=32,
        )
        builder = TemporalSequenceBuilder(config)
        sequences = builder.build_sequences(events, fake_embeddings)

        for seq in sequences.values():
            n_real = seq.sequence_length
            assert seq.attention_mask[:n_real].all()
            if n_real < seq.attention_mask.shape[0]:
                assert not seq.attention_mask[n_real:].any()

    def test_batch_sequences_shape(self):
        events = _make_events_for_two_players()
        embed_dim = 32
        max_poss = 8
        fake_embeddings = torch.randn(len(events), embed_dim)

        config = TemporalSequenceConfig(
            sequence_mode="possession_windows",
            min_possessions=1,
            max_possessions=max_poss,
            event_embedding_dim=embed_dim,
            pad_sequences=True,
        )
        builder = TemporalSequenceBuilder(config)
        sequences = builder.build_sequences(events, fake_embeddings)
        batch = builder.batch_sequences(list(sequences.values()))

        assert batch.event_embeddings.shape == (len(sequences), max_poss, embed_dim)
        assert batch.attention_mask.shape == (len(sequences), max_poss)
        assert batch.time_positions.shape == (len(sequences), max_poss)


class TestBackwardCompatibility:
    """e. Legacy actor_events mode still works unchanged."""

    def test_actor_events_default(self):
        config = TemporalSequenceConfig()
        assert config.sequence_mode == "actor_events"

    def test_actor_events_produces_old_style_sequences(self):
        events = _make_events_for_two_players()
        fake_embeddings = torch.randn(len(events), 32)

        config = TemporalSequenceConfig(
            sequence_mode="actor_events",
            max_sequence_length=64,
            min_sequence_length=1,
            event_embedding_dim=32,
            pad_sequences=True,
        )
        builder = TemporalSequenceBuilder(config)
        sequences = builder.build_sequences(events, fake_embeddings)

        for seq in sequences.values():
            # No possession metadata
            assert seq.metadata.get("sequence_mode") is None
            assert seq.event_embeddings.shape[0] == 64
            assert seq.event_embeddings.shape[1] == 32


class TestAttentionPoolingIntegration:
    """f. PossessionAttentionPooling module works end-to-end."""

    def test_attention_pooling_module(self):
        embed_dim = 32
        module = PossessionAttentionPooling(embed_dim)
        x = torch.randn(2, 5, embed_dim)
        mask = torch.ones(2, 5, dtype=torch.bool)
        out = module(x, mask)
        assert out.shape == (2, embed_dim)

    def test_possession_pipeline_with_attention_pooling(self):
        events = _make_events_for_two_players()
        embed_dim = 32
        fake_embeddings = torch.randn(len(events), embed_dim)
        module = PossessionAttentionPooling(embed_dim)

        config = TemporalSequenceConfig(
            sequence_mode="possession_windows",
            possession_pooling="attention",
            min_possessions=1,
            max_possessions=16,
            event_embedding_dim=embed_dim,
        )
        builder = TemporalSequenceBuilder(config)
        sequences = builder.build_sequences(
            events, fake_embeddings, possession_pooling_module=module,
        )

        assert len(sequences) >= 1
        for seq in sequences.values():
            assert seq.event_embeddings.shape[1] == embed_dim


class TestTemporalEncoderIntegration:
    """Possession sequences feed into the temporal encoder without errors."""

    def test_temporal_encoder_accepts_possession_batch(self):
        from src.models.encoders.temporal_transformer import TemporalTransformerEncoder

        events = _make_events_for_two_players()
        embed_dim = 32
        max_poss = 8
        fake_embeddings = torch.randn(len(events), embed_dim)

        config = TemporalSequenceConfig(
            sequence_mode="possession_windows",
            min_possessions=1,
            max_possessions=max_poss,
            event_embedding_dim=embed_dim,
            pad_sequences=True,
        )
        builder = TemporalSequenceBuilder(config)
        sequences = builder.build_sequences(events, fake_embeddings)
        batch = builder.batch_sequences(list(sequences.values()))

        encoder = TemporalTransformerEncoder(
            input_dim=embed_dim,
            hidden_dim=64,
            output_dim=embed_dim,
            n_layers=1,
            n_heads=2,
            max_length=max_poss,
            pooling="mean",
        )
        out = encoder(
            event_embeddings=batch.event_embeddings,
            time_positions=batch.time_positions,
            attention_mask=batch.attention_mask,
        )
        assert out["player_embedding"].shape == (batch.batch_size, embed_dim)
