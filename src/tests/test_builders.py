"""
Tests for data builders.
"""

import pytest
import torch
import numpy as np

import sys
sys.path.append('../..')

from src.datasets.builders.event_graph_builder import (
    EventGraphBuilder,
    EventGraphConfig,
    EventGraph,
    EventGraphBatch,
)
from src.datasets.builders.temporal_sequence_builder import (
    TemporalSequenceBuilder,
    TemporalSequenceConfig,
    PlayerSequence,
)
from src.datasets.schema_contracts import (
    EventRecord,
    PlayerRef,
    MatchContext,
    Coordinates,
    PlayerRole,
)


def create_sample_event(event_id="e1", event_type="Pass", n_players=5):
    """Create a sample event for testing."""
    players = [
        PlayerRef(
            player_id=i,
            player_name=f"Player {i}",
            position="Midfielder",
            team_id=1 if i < 3 else 2,
            location=Coordinates(50.0 + i * 5, 40.0 + i * 2),
            role=PlayerRole.ACTOR if i == 0 else (PlayerRole.TEAMMATE if i < 3 else PlayerRole.OPPONENT),
            is_actor=(i == 0),
            on_ball=(i == 0),
        )
        for i in range(n_players)
    ]
    
    return EventRecord(
        event_id=event_id,
        match_id=1,
        event_type=event_type,
        actor=players[0],
        location=Coordinates(50.0, 40.0),
        context=MatchContext(
            match_id=1,
            period=1,
            minute=30,
            second=0,
            score_home=1,
            score_away=0,
        ),
        players=players,
    )


class TestEventGraphBuilder:
    """Tests for EventGraphBuilder."""
    
    def test_create_builder(self):
        """Test builder creation."""
        config = EventGraphConfig()
        builder = EventGraphBuilder(config)
        assert builder is not None
    
    def test_build_single_graph(self):
        """Test building a single event graph."""
        config = EventGraphConfig(max_players_per_event=11)
        builder = EventGraphBuilder(config)
        
        event = create_sample_event(n_players=5)
        graph = builder.build_graph(event)
        
        assert isinstance(graph, EventGraph)
        assert graph.node_features is not None
        assert graph.context_features is not None
        assert graph.attention_mask is not None
    
    def test_graph_node_features_shape(self):
        """Test node features have correct shape."""
        config = EventGraphConfig(max_players_per_event=11)
        builder = EventGraphBuilder(config)
        
        event = create_sample_event(n_players=5)
        graph = builder.build_graph(event)
        
        # Shape should be [max_players, feature_dim]
        assert graph.node_features.shape[0] == config.max_players_per_event
    
    def test_graph_context_features(self):
        """Test context features extraction."""
        config = EventGraphConfig()
        builder = EventGraphBuilder(config)
        
        event = create_sample_event()
        graph = builder.build_graph(event)
        
        # Context should include period, minute, score_diff, etc. (8D)
        assert len(graph.context_features) == 8
    
    def test_graph_attention_mask(self):
        """Test attention mask for valid nodes."""
        config = EventGraphConfig(max_players_per_event=11)
        builder = EventGraphBuilder(config)
        
        event = create_sample_event(n_players=5)
        graph = builder.build_graph(event)
        
        # attention_mask is [N, N]; first 5×5 block should be True
        assert graph.attention_mask[:5, :5].all()
        assert graph.attention_mask[5:, :].sum() == 0
    
    def test_build_batch_from_events(self):
        """Test building a batch of graphs from events."""
        config = EventGraphConfig(max_players_per_event=11)
        builder = EventGraphBuilder(config)
        
        events = [create_sample_event(event_id=f"e{i}") for i in range(4)]
        graphs = [builder.build_graph(e) for e in events]
        batch = builder.batch_graphs(graphs)
        
        assert isinstance(batch, EventGraphBatch)
        assert batch.node_features.shape[0] == 4  # Batch size
        assert batch.context_features.shape[0] == 4
    
    def test_single_player_event(self):
        """Test handling event with only actor (no freeze frame)."""
        config = EventGraphConfig(max_players_per_event=11)
        builder = EventGraphBuilder(config)
        
        actor = PlayerRef(
            player_id=1,
            player_name="Player 1",
            position="Midfielder",
            team_id=1,
        )
        event = EventRecord(
            event_id="e1",
            match_id=1,
            event_type="Pass",
            actor=actor,
            location=Coordinates(50.0, 40.0),
            context=MatchContext(
                match_id=1, period=1, minute=0, second=0,
                score_home=0, score_away=0,
            ),
            players=[actor],
        )
        
        graph = builder.build_graph(event)
        assert graph.node_features is not None
        assert graph.n_players == 1

    def test_edge_features(self):
        """Test that edge features are computed when enabled."""
        config = EventGraphConfig(max_players_per_event=11, use_edge_features=True)
        builder = EventGraphBuilder(config)

        event = create_sample_event(n_players=5)
        graph = builder.build_graph(event)

        assert graph.edge_features is not None
        assert graph.edge_features.shape == (11, 11, 4)

    def test_score_propagates_to_context(self):
        """Test that score_diff reaches the context vector."""
        event = create_sample_event()
        # Our sample event has score_home=1, score_away=0 → score_diff = 1
        vec = event.context.to_context_vector()
        score_diff_norm = vec[6]  # position 6 in [period(5), minute, score_diff, is_home]
        assert score_diff_norm == pytest.approx(1 / 5.0, abs=1e-5)


class TestTemporalSequenceBuilder:
    """Tests for TemporalSequenceBuilder."""
    
    def test_create_builder(self):
        """Test builder creation."""
        config = TemporalSequenceConfig()
        builder = TemporalSequenceBuilder(config)
        assert builder is not None
    
    def test_build_player_sequence(self):
        """Test building a single player's temporal sequence."""
        config = TemporalSequenceConfig(
            max_sequence_length=50,
            min_sequence_length=5,
            event_embedding_dim=64,
        )
        builder = TemporalSequenceBuilder(config)

        # Simulate 20 events for one player across 2 matches
        n_events = 20
        events = []
        for i in range(n_events):
            events.append(create_sample_event(
                event_id=f"ev_{i}", event_type="Pass", n_players=3,
            ))
            events[-1].context.minute = i * 4
            events[-1].match_id = 1 if i < 10 else 2

        # Group them and give fake embeddings
        player_events = builder.group_events_by_player(events, actor_only=True)
        event_embeddings = torch.randn(n_events, 64)

        # Actor player_id=0 for all sample events
        seq = builder.build_sequence(0, player_events[0], event_embeddings)

        assert seq is not None
        assert isinstance(seq, PlayerSequence)
        assert seq.event_embeddings.shape[0] == config.max_sequence_length  # padded
        assert seq.sequence_length == n_events
        assert seq.attention_mask[:n_events].all()
        assert not seq.attention_mask[n_events:].any()
    
    def test_sequence_truncation(self):
        """Sequences longer than max_sequence_length are truncated."""
        config = TemporalSequenceConfig(
            max_sequence_length=10,
            min_sequence_length=2,
            event_embedding_dim=64,
        )
        builder = TemporalSequenceBuilder(config)

        n_events = 30
        events = [create_sample_event(event_id=f"ev_{i}") for i in range(n_events)]
        for i, e in enumerate(events):
            e.context.minute = i
        player_events = builder.group_events_by_player(events, actor_only=True)
        embeddings = torch.randn(n_events, 64)

        seq = builder.build_sequence(0, player_events[0], embeddings)
        assert seq is not None
        assert seq.sequence_length == 10  # truncated
    
    def test_batch_sequences(self):
        """Test batching multiple player sequences."""
        config = TemporalSequenceConfig(
            max_sequence_length=50,
            min_sequence_length=2,
            event_embedding_dim=64,
        )
        builder = TemporalSequenceBuilder(config)

        # Build a few fake PlayerSequences
        sequences = []
        for pid in range(4):
            n = 15 + pid * 5
            seq = PlayerSequence(
                player_id=pid,
                event_ids=[f"e{j}" for j in range(50)],
                event_embeddings=torch.randn(50, 64),
                time_positions=torch.linspace(0, 1, 50),
                attention_mask=torch.cat([
                    torch.ones(n, dtype=torch.bool),
                    torch.zeros(50 - n, dtype=torch.bool),
                ]),
                match_ids=[1] * 50,
                sequence_length=n,
            )
            sequences.append(seq)

        batch = builder.batch_sequences(sequences)
        assert batch.event_embeddings.shape[0] == 4
        assert batch.event_embeddings.shape[1] == 50


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
