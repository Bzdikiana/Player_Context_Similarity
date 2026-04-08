# ⚽ Player Similarity Model

A deep learning approach to finding similar football players based on **how they play**, not just their stats.

---

## The Problem

Traditional player comparison uses statistics: goals, assists, tackles won, pass completion. But these numbers miss the point.

Take two center backs—Sergio Ramos and Virgil Van Dijk. Both world-class. Both have great stats. But watch them play:

- **Ramos** steps up aggressively, presses high, wins the ball in midfield, plays almost like a midfielder who defends
- **Van Dijk** sits deep, reads the game, times challenges perfectly, rarely commits early

Same position. Same quality. Completely different decision-making.

This applies everywhere on the pitch:
- Does a CB play a high line or drop deep?
- Does a midfielder press immediately or wait for the right moment?
- Does a fullback overlap or invert into midfield?

Stats tell you WHAT happened. This model tries to capture HOW and WHY.

---

## The Solution

I built a model that learns player similarity based on **decision-making patterns in context**.

> **Two players are similar if, when faced with the same game situation, they make similar choices.**

The model uses:
1. **Graph Neural Networks** - Each event becomes a graph of player positions, capturing spatial context
2. **Temporal Transformers** - Sequences of events capture patterns over time
3. **Contrastive Learning** - Pulls same-player embeddings together, pushes different players apart

The output: a **64-dimensional embedding** for each player that represents their playing style.

![Architecture](docs/figures/architecture.png)

---

## Project Walkthrough

### 1. Data Loading (`src/datasets/`)

The model uses **StatsBomb 360 data**—event data with freeze-frames showing where all 22 players are at each moment.

**Competitions included:**
- World Cup 2022
- La Liga 2020/21
- Bundesliga 2023/24
- Ligue 1 2021/22 & 2022/23
- Euros 2020 & 2024
- MLS 2023

**~2,000 matches | ~6 million events | 1,000+ players**

![Competitions](docs/figures/competitions.png)

The `Stats360Adapter` loads and merges events with freeze-frame data. See [docs/TECHNICAL_DOCUMENTATION.md](docs/TECHNICAL_DOCUMENTATION.md) for details.

### 2. Graph Construction (`src/datasets/builders/`)

Each on-ball event becomes a **graph**:
- **Nodes**: The on-ball player + all visible teammates and opponents
- **Edges**: Spatial relationships between players
- **Features**: Position, distance to ball, team, action type

The `EventGraphBuilder` handles this transformation.

### 3. Model Architecture (`src/models/`)

The architecture has three main parts:

| Component | What It Does |
|-----------|--------------|
| **Graph Attention Network** | Encodes spatial context of each event (who's where?) |
| **Temporal Transformer** | Captures patterns across sequences of events |
| **Projection Head** | Maps to final 64-dim embedding space |

Key design choices:
- 3 GAT layers with 4 attention heads
- Time2Vec for learnable positional encoding
- Hierarchical pooling (events → sequences → player)

Full architecture details in [docs/TECHNICAL_DOCUMENTATION.md](docs/TECHNICAL_DOCUMENTATION.md).

### 4. Training (`src/training/`)

**Loss function**: InfoNCE contrastive loss
- Positive pairs: Different sequences from the same player
- Negative pairs: Sequences from different players
- Temperature: 0.07

**Auxiliary task**: Position prediction (helps embeddings learn positional awareness)

**Config**: 50 epochs, batch size 32, learning rate 1e-4

Training notebook: `player_similarity_training.ipynb`

### 5. Similarity Search (`src/retrieval/`)

Once trained, you can:
- Find the k most similar players to a query player
- Compare two players directly
- Filter by position group

The embeddings are indexed with FAISS for fast nearest-neighbor search.

---

## Results

![Training Curves](docs/figures/training_curves.png)

| Metric | Value |
|--------|-------|
| Final Loss | 0.83 |
| Position Accuracy | 54.9% (random = 7%) |
| Similarity Gap | 0.624 |

**What's working:**
- Same-position players cluster together
- Different playing styles within positions are separated (high-line vs deep CBs, ball-playing vs direct)
- No embedding collapse

![Embedding Space](docs/figures/embedding_tsne.png)

**Current limitations:**
- Only works with 360 data (needs freeze-frames)
- Position prediction is coarse (14 classes → planning to consolidate to 7)
- Doesn't capture outcome quality (was the pass successful? did the shot go in?)

---

## Project Structure

```
player-similarity/
├── player_similarity_training.ipynb   # Main training notebook
├── src/
│   ├── datasets/
│   │   ├── adapters/       # StatsBomb data loading
│   │   └── builders/       # Graph & sequence construction
│   ├── models/
│   │   ├── encoders/       # GNN, Transformer, Fusion
│   │   └── layers/         # Attention layers
│   ├── training/           # Losses, metrics, training loop
│   └── retrieval/          # FAISS index, similarity API
├── outputs/                # Saved model weights & embeddings
├── docs/                   # Detailed documentation
│   ├── TECHNICAL_DOCUMENTATION.md
│   ├── MATH_FOUNDATIONS.md
│   ├── FEATURE_DOCUMENTATION.md
│   ├── API_REFERENCE.md
│   ├── FUTURE_IMPROVEMENTS.md
│   └── PROGRESS_REPORT.md
├── previous/               # Earlier experiments & notebooks
└── requirements.txt
```

---

## Documentation

For more details, check the `docs/` folder:

| Document | What's Inside |
|----------|---------------|
| [TECHNICAL_DOCUMENTATION.md](docs/TECHNICAL_DOCUMENTATION.md) | Full architecture, data pipeline, configuration |
| [MATH_FOUNDATIONS.md](docs/MATH_FOUNDATIONS.md) | InfoNCE loss, GAT equations, transformer math |
| [FEATURE_DOCUMENTATION.md](docs/FEATURE_DOCUMENTATION.md) | Node features, edge features, what embeddings capture |
| [API_REFERENCE.md](docs/API_REFERENCE.md) | How to use the similarity API |
| [FUTURE_IMPROVEMENTS.md](docs/FUTURE_IMPROVEMENTS.md) | Planned improvements, known issues |
| [PROGRESS_REPORT.md](docs/PROGRESS_REPORT.md) | Full project report with results and analysis |

---

## Getting Started

```bash
git clone https://github.com/yourusername/player-similarity.git
cd player-similarity
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

Then open `player_similarity_training.ipynb` and run through it.

---

## Future Work

![Position Groups](docs/figures/position_groups.png)

1. **Consolidate positions** - Reduce 14 positions to 7 functional groups (CB, FB, DM, CM, Winger, Forward, GK)
2. **Action distribution** - Predict what % of actions are passes/dribbles/shots (captures style, not just position)
3. **Style clustering** - Discover archetypes within positions ("aggressive CB" vs "ball-playing CB")
4. **Scout interface** - Streamlit app for interactive queries

See [docs/FUTURE_IMPROVEMENTS.md](docs/FUTURE_IMPROVEMENTS.md) for the full roadmap.

---

## Acknowledgments

- **StatsBomb** for the open data
- The GNN/Transformer research community

---

## Contact

**Armen Bzdikian**  
📧 bzdikiana11@gmail.com
