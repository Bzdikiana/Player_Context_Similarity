# Technical Documentation
## Player Similarity Model — v3 (GAT) & v4 (Sheaf NN)

**Author:** Armen Bzdikian | **Last Updated:** April 2026

> This document contains full architecture specifications, layer dimensions, and code references.
> For motivation and model overview, see [FINAL_REPORT.md](FINAL_REPORT.md).
> For mathematical derivations, see [MATH_FOUNDATIONS.md](MATH_FOUNDATIONS.md).
> For feature definitions, see [FEATURE_DOCUMENTATION.md](FEATURE_DOCUMENTATION.md).

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Data Pipeline](#2-data-pipeline)
3. [Model Architecture — Event Graph Encoders](#3-model-architecture--event-graph-encoders)
4. [Model Architecture — Temporal Pipeline](#4-model-architecture--temporal-pipeline)
5. [Training Pipeline](#5-training-pipeline)
6. [Inference and Retrieval](#6-inference-and-retrieval)
7. [Configuration Files](#7-configuration-files)
8. [Code Structure](#8-code-structure)

---

## 1. System Overview

### 1.1 Purpose

This system learns **player embeddings** via deep learning on StatsBomb 360 event data. The core principle:

> **Two players are similar if, given similar game situations, they make similar decisions.**

### 1.2 Components

| Component | Module | Role |
|---|---|---|
| Stats360Adapter | `src/datasets/adapters/stats360_adapter.py` | Load and normalize raw events |
| EventGraphBuilder | `src/datasets/builders/event_graph_builder.py` | Event → PyG graph |
| EventGraphEncoder (GAT v3) | `src/models/encoders/event_graph_encoder.py` | Graph → 128-D event embedding |
| SheafGraphEncoder (v4) | `src/models/encoders/sheaf_graph_encoder.py` | Graph → 128-D event embedding |
| TemporalTransformerEncoder | `src/models/encoders/temporal_transformer.py` | Sequence → 128-D player representation |
| ProjectionHead | `src/models/encoders/fusion_heads.py` | 128 → 64-D L2-normalized embedding |
| GameStateConditionedHead | `src/models/encoders/fusion_heads.py` | FiLM + 6 classification heads |
| MultiTaskLoss | `src/training/losses.py` | InfoNCE + Uniformity + GameState |
| CosineSimilarity | `src/retrieval/similarity.py` | Nearest-neighbour search |

### 1.3 Architecture Overview

<!--
  DIAGRAM PLACEHOLDER: Full System Architecture
  ===============================================
  Reproduce the ASCII block diagram below as a polished flowchart:

  [StatsBomb 360 Event] -> [EventGraphBuilder] -> [GNN Encoder] -> [128-D Event Emb (cached)]
                                                                         |
                                                               sequences per player
                                                                         |
                                                           [TemporalTransformerEncoder]
                                                                         |
                                                              [ProjectionHead 128->64]
                                                                         |
                                                           [64-D L2-norm Player Fingerprint]
                                                                         |
                                                            [CosineSimilarity / API]
-->

```
StatsBomb 360 Events
         |
         v
 ┌─────────────────────┐
 │  Stats360Adapter    │  ─── Load + merge events & freeze frames
 └─────────────────────┘
         |
         v
 ┌─────────────────────┐
 │ EventGraphBuilder   │  ─── Each event → PyTorch Geometric Data object
 └─────────────────────┘      node_features [N,66], edge_attr [E,4], context [8]
         |
         v
 ┌─────────────────────────────────────────────────────────────────────┐
 │                  GNN ENCODER (choose one)                           │
 │                                                                     │
 │  EventGraphEncoder (v3/gat_split)    SheafGraphEncoder (v4/sheaf)  │
 │  ─────────────────────────────       ────────────────────────────  │
 │  3 × EdgeAwareGATConv                3 × SheafDiffusionLayer       │
 │  Split W_edge_tm / W_edge_op         Node-conditioned F per edge   │
 │  4 attention heads per layer         Team-split sheaf paths        │
 │  FiLM after each layer               FiLM after each layer        │
 │  Attention-weighted pooling          Attention-weighted pooling    │
 │              └───────────────────────────────────┘                 │
 │                               |                                    │
 │                  128-D event embedding  ← CACHED                  │
 └─────────────────────────────────────────────────────────────────────┘
         |
     sequences
         |
         v
 ┌─────────────────────────────────────────┐
 │  TemporalTransformerEncoder             │
 │  Input projection 128 → 256             │
 │  Time2Vec time encoding                 │
 │  2 × Transformer encoder layers        │
 │  Hierarchical pooling (8 segments)     │
 │  Output projection 256 → 128           │
 └─────────────────────────────────────────┘
         |             |
         v             v
 ┌───────────────┐  ┌────────────────────────────────┐
 │ ProjectionHead│  │ GameStateConditionedHead        │  ← training only
 │ 128 → 64, L2  │  │  FiLM(z_p, context)            │
 └───────────────┘  │  6 × Focal Loss heads          │
         |          └────────────────────────────────┘
         v
  64-D Player Embedding
```

---

## 2. Data Pipeline

### 2.1 Stats360Adapter

`src/datasets/adapters/stats360_adapter.py`

| Method | Description |
|---|---|
| `load_competition_events(comp_id, season_id)` | Fetch events for one competition/season; returns `List[EventRecord]` |
| `get_unique_players(events)` | Aggregate player stats from event list |
| SSL verify disabled | Required for StatsBomb API on some environments |

**Processing steps:**
1. Fetch match list for competition/season
2. For each match: fetch events + 360 data, merge on event `id`
3. Normalize pitch coordinates, orient left-to-right for the acting team
4. Build `EventRecord` objects with all freeze-frame context
5. Filter non-actionable events (Starting XI, Half Start, Substitution, Injury Stoppage)
6. Cache to `outputs/events_cache.pkl`

### 2.2 EventGraphBuilder

`src/datasets/builders/event_graph_builder.py`

**Config (`EventGraphConfig`):**

| Field | Default | Description |
|---|---|---|
| `node_feature_dim` | 32 (base) | Raw before expansion |
| `use_position_encoding` | True | Include player position one-hot |
| `use_location_features` | True | Include normalized x, y |
| `use_role_features` | True | Include is_actor, on_ball, is_teammate, is_opponent |
| `use_edge_features` | True | Include distance, same_team, rel_x, rel_y |
| `mask_actor_position` | True | Zero out actor node's position encoding |
| `max_players_per_event` | 22 | Maximum nodes in any graph |

**Output `Data` object:**

| Field | Shape | Content |
|---|---|---|
| `node_features` | `[N, 66]` | Full node feature matrix |
| `edge_index` | `[2, E]` | Fully-connected edge pairs |
| `edge_attr` | `[E, 4]` | Edge features |
| `context_features` | `[8]` | Match context vector |
| `batch_mask` | `[N]` | Node-to-batch assignment |
| `attention_mask` | `[1, N]` | Valid node mask |
| `player_ids` | `[N]` | Player IDs for actor identification |

### 2.3 Two-Level Caching

| Cache | File | When Built | Contents |
|---|---|---|---|
| Event cache | `outputs/events_cache.pkl` | First run | All `EventRecord` objects, player info dict |
| GNN embeddings | `outputs/event_embeddings_<cfg_tag>.pt` | Per model type | `embeddings [M, 128]`, `metadata` list |

The `cfg_tag` encodes `mask{0/1}_edge{0/1}_{MODEL_VERSION}` so different model configurations produce separate cache files.

### 2.4 Player Filtering (Training)

| Filter | Value | Rationale |
|---|---|---|
| `MIN_MATCHES` | 2 | At least 2 full matches |
| `MIN_EVENTS_PER_MATCH` | 10 | Enough on-ball activity per match |
| `MIN_TOTAL_EVENTS` | 50 | Stable embedding requirement |
| `MAX_SEQ_LEN` | 128 | Sequence truncation for Transformer |

---

## 3. Model Architecture — Event Graph Encoders

### 3.1 EventGraphEncoder (v3, `gat_split`)

`src/models/encoders/event_graph_encoder.py`

#### Specification

| Parameter | Value |
|---|---|
| Input node dim | 66 |
| Input edge dim | 4 |
| Context dim | 8 |
| Hidden dim | 128 |
| Output dim | 128 |
| GAT layers | 3 |
| Attention heads per layer | 4 |
| Residual connections | Yes |
| Normalization | LayerNorm |
| Dropout | 0.1 |
| Pooling | Attention-weighted over all nodes |
| Context conditioning | FiLM after each layer |

#### Edge-Aware Attention (Split)

The **split** variant maintains separate weight matrices for teammate and opponent edges:

```
W_edge_tm  — applied to every teammate-to-node edge feature projection
W_edge_op  — applied to every opponent-to-node edge feature projection
```

Attention for each head:

```
alpha_vu = softmax over N(v) of LeakyReLU( a^T * [W*h_v || W*h_u || W_edge*e_vu] )
h_v^(l+1) = sigma( sum_{u in N(v)} alpha_vu * W * h_u^(l) )
            concatenated across 4 heads
```

Full formulas in [MATH_FOUNDATIONS.md § 5](MATH_FOUNDATIONS.md#5-graph-neural-networks).

#### FiLM Conditioning (per GAT layer)

After each GAT layer, the context vector modulates all node features:

```python
# context c: [B, 8]
gamma, beta = MLP(c)          # gamma, beta: [B, hidden_dim]
h_v = (1 + gamma) * h_v + beta
```

Weights initialized to near-zero to preserve stable early training.

<!--
  DIAGRAM PLACEHOLDER: GAT v3 Single Layer Detail
  =================================================
  Show one GAT layer in full:
  - Left: N input node vectors h_v^(l) [128-D]
  - Middle: EdgeAwareGATConv block
    - Edge features e_vu [4-D] split into W_tm and W_op paths
    - Attention score computation (multi-head, 4 heads)
    - Weighted aggregation
  - Right: N output vectors h_v^(l+1) [128-D]
  - Below: FiLM block (context [8-D] -> MLP -> gamma, beta -> scale+shift)
  - Stacked x3 to show 3 layers
  - Final: attention-weighted pooling -> single 128-D event embedding
-->

#### Attention Pooling (final)

```
alpha_v = softmax( MLP(h_v^(3)) )
h_G = sum_v alpha_v * h_v^(3)   # 128-D event embedding
```

---

### 3.2 SheafGraphEncoder (v4, `sheaf`)

`src/models/encoders/sheaf_graph_encoder.py`

#### Specification

| Parameter | Value |
|---|---|
| Input node dim | 66 |
| Input edge dim | 4 |
| Context dim | 8 |
| Hidden dim | 128 |
| Output dim | 128 |
| Sheaf layers | 3 |
| Restriction map width | role-conditioned (actor/tm/op labels) |
| Team-split | Separate sheaf paths for tm and op edges |
| Normalization | LayerNorm |
| Dropout | 0.1 |
| Pooling | Attention-weighted over all nodes |
| Context conditioning | FiLM after each layer |

#### Sheaf Diffusion

In a standard sheaf neural network, each directed edge `(u, v)` has an associated restriction map `F_{u->v}` — a learned linear transformation that converts node `u`'s representation into the "stalk" over the shared edge space.

The sheaf Laplacian gradient is:

```
delta(h)_{vu} = F_{v->e} * h_v - F_{u->e} * h_u
```

Diffusion minimizes this disagreement term — adjacent nodes are "pulled toward agreement" through their restriction maps. Because each edge's `F` matrices are different (conditioned on the roles of both endpoints), different role pairings produce different kinds of agreement.

**Node-conditioned restriction maps:**

```
F_{v->e} = MLP_tm( role_concat(v, u) )   if same team
F_{v->e} = MLP_op( role_concat(v, u) )   if different team
```

`role_concat(v, u)` concatenates both nodes' role vectors (actor/teammate/opponent flags), making the transformation a function of **who is communicating with whom**.

**Team-split paths:** Sheaf diffusion is run separately for teammate edges and opponent edges before being combined, preserving the same motivation as the GAT split model.

<!--
  DIAGRAM PLACEHOLDER: Sheaf NN Layer Detail
  ============================================
  Show one SheafDiffusionLayer:
  - Left: Three node types: actor (gold), teammate (blue), opponent (red)
  - Edge GK->CB: small restriction matrix F_{GK->CB} shown as a 2x2 block
  - Edge CB->ST: different restriction matrix F_{CB->ST}
  - Sheaf Laplacian: disagreement signal (delta) computed for each edge
  - Diffusion: nodes updated by aggregating disagreement from all edges
  - Separate boxes for tm_path and op_path (team-split)
  - FiLM block below: same as GAT — context modulates after diffusion
  - Compare in inset: GAT has one W per layer; Sheaf has F per edge pair
-->

#### Comparison to GAT

| Aspect | GAT v3 | Sheaf v4 |
|---|---|---|
| Edge information flow | Attention-weighted sum | Restriction map + diffusion |
| Edge weight type | Scalar attention coefficient | d×d transformation matrix |
| Role specialization | Split W_tm/W_op at projection | Node-conditioned F per edge |
| Computational cost | O(N × d × heads) | O(E × d²) (higher due to per-edge matrices) |
| Expressivity | Medium — shared W across all same-type edges | High — each edge pair has unique F |

---

## 4. Model Architecture — Temporal Pipeline

### 4.1 TemporalTransformerEncoder

`src/models/encoders/temporal_transformer.py`

#### Specification

| Parameter | Value |
|---|---|
| Input dim | 128 |
| Hidden dim | 256 |
| Output dim | 128 |
| Transformer layers | 2 |
| Attention heads | 4 |
| FFN dim | 1024 (4× hidden) |
| FFN activation | GELU |
| Normalization | Pre-norm (LayerNorm before attention) |
| Time encoding | Positional (dim/2) + Time2Vec (dim/4 → dim/2) |
| Pooling | Hierarchical: 8 segments |
| Dropout | 0.1 |
| Max sequence length | 256 (trained on up to 128) |

#### Input Projection

```
128-D event embedding
  → Linear(128, 256), LayerNorm, Dropout
  → + time_encoding [256-D]
```

#### Time2Vec

Learnable time encoding combining linear and sinusoidal components:

```
t2v(τ, j) = ω_j * τ + φ_j           if j = 0  (linear)
            sin(ω_j * τ + φ_j)       if j > 0  (periodic)
```

`τ` is the normalized position in the sequence (0 to 1). Full derivation in [MATH_FOUNDATIONS.md § 6](MATH_FOUNDATIONS.md#6-temporal-transformer).

<!--
  DIAGRAM PLACEHOLDER: TemporalTransformerEncoder Detail
  =======================================================
  Show:
  - Input: horizontal sequence of 128-D event embeddings (e1, e2, ... e_T)
  - Time2Vec layer adding positional encoding to each
  - 2-layer Transformer tower with:
    - Pre-Norm LayerNorm boxes
    - Multi-head self-attention arcs (show 4 heads)
    - FFN blocks
  - Hierarchical pooling at the bottom:
    - Group into 8 segments with colour coding
    - Each segment -> within-segment attention -> one 256-D segment vector
    - 8 segment vectors -> segment-level Transformer -> final attention pooling
  - Output: single 128-D player representation (after output projection)
-->

#### Hierarchical Pooling

```
1. Divide T events into S=8 equal segments
2. Per-segment: attention-weighted mean → 256-D segment embedding
3. Segment Transformer (1 layer, 4 heads) over S embeddings
4. Final learned attention pooling → 256-D summary
5. Output projection: Linear(256, 128), LayerNorm
```

This captures style at two scales: local (within-possession patterns over ~15 events) and global (consistency/variation across a full match).

---

### 4.2 ProjectionHead

`src/models/encoders/fusion_heads.py`

```
128-D player representation
  → Linear(128, 128), BatchNorm, ReLU, Dropout(0.1)
  → Linear(128, 64)
  → L2 normalize
```

Output: one 64-D unit vector per player. All players lie on the surface of a 64-D unit hypersphere. Cosine similarity = dot product.

---

### 4.3 GameStateConditionedHead

`src/models/encoders/fusion_heads.py`

Used only during training. Conditions the player's embedding on match state to predict 6 action attributes.

#### Architecture

```
Inputs:
  z_p      ∈ R^64    — player embedding
  h_state  ∈ R^128   — match state encoding (from temporal encoder output)

FiLM modulation:
  γ = tanh(W_γ * z_p + b_γ)     # initialized to ~0
  β = W_β * z_p + b_β           # initialized to ~0
  h̃ = (1 + γ) ⊙ h_state + β

Per-attribute heads (6 independent):
  ŷ_a = softmax(W_a * h̃ + b_a)  for a ∈ {action_type, direction_zone, ...}
```

#### Attribute Heads

| Attribute | Output Classes | Loss Function |
|---|---|---|
| action_type | 34 | Focal Loss (γ=2.0, ls=0.1) |
| direction_zone | 6 | Focal Loss (γ=2.0, ls=0.1) |
| distance_zone | 4 | Focal Loss (γ=2.0, ls=0.1) |
| height_zone | 3 | Focal Loss (γ=2.0, ls=0.1) |
| pressure_flag | 2 | Focal Loss (γ=2.0, ls=0.1) |
| progression_zone | 3 | Focal Loss (γ=2.0, ls=0.1) |

Full Focal Loss derivation in [MATH_FOUNDATIONS.md § 4.4](MATH_FOUNDATIONS.md#44-focal-loss).

<!--
  DIAGRAM PLACEHOLDER: GameStateConditionedHead Detail
  ======================================================
  Show:
  - Player embedding z_p (64-D, purple box)
  - Match state h_state (128-D, grey box)
  - FiLM block: z_p -> W_gamma, W_beta -> gamma, beta scalars applied to h_state
  - Output: modulated h_tilde (128-D)
  - 6 separate linear head outputs stacked vertically:
      action_type (34), direction_zone (6), distance_zone (4),
      height_zone (3), pressure_flag (2), progression_zone (3)
  - Each head has a Focal Loss label
  - Caption: "Zero-initialized FiLM weights = identity at training start"
-->

---

## 5. Training Pipeline

### 5.1 Loss Functions

`src/training/losses.py`

**Total loss:**

```
L_total = L_InfoNCE + 0.1 * L_uniformity + 0.15 * L_gamestate
```

| Loss | Class | Weight | Purpose |
|---|---|---|---|
| InfoNCE | `InfoNCELoss` | 1.0 | Pull same-player together, push apart |
| Uniformity | `UniformityLoss` | 0.1 | Prevent collapse (target: [−2.5, −4.0]) |
| Game-State Conditioned | `GameStateConditionedLoss` | 0.15 | Force embedding to encode decision style |
| Focal Loss | `FocalLoss` | (per head) | Handle class imbalance (passes >> shots) |

Full derivations in [MATH_FOUNDATIONS.md](MATH_FOUNDATIONS.md).

### 5.2 Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 20 (Sheaf v4) / 10 (GAT v3 baseline) |
| Steps per epoch | 100 |
| Batch size | 32 players |
| Learning rate | 1 × 10⁻⁴ |
| Optimizer | AdamW (weight_decay = 0.01) |
| LR scheduler | CosineAnnealingLR (T_max = epochs × steps) |
| Gradient clipping | max norm = 1.0 |
| Temperature (InfoNCE) | 0.07 |
| Uniformity weight | 0.1 |
| Game-state weight | 0.15 |

### 5.3 Training Step

Each step:

```python
# 1. Sample batch
seqs, tp, masks, labs, nxt, pos, st_emb, gs_lab = create_training_batch(
    valid_players, all_event_embeddings, event_metadata, event_action_attrs,
    player_primary_position, BATCH_SIZE
)

# 2. Forward
emb = projection_head(temporal_encoder(seqs, tp, masks)['player_embedding'])

# 3. Multi-task loss
ld = loss_fn(emb, labs, state_embeddings=st_emb, gamestate_labels=gs_lab)
loss = ld['total_loss']

# 4. Backward
loss.backward()
clip_grad_norm_(all_params, max_norm=1.0)
optimizer.step()
scheduler.step()
```

The GNN encoder is **frozen** during temporal training — it was already encoded and cached. Only `temporal_encoder`, `projection_head`, and `loss_fn.gamestate_head` are trained.

### 5.4 Versioned Outputs

Each run produces three files under `outputs/`:

| File | Contents |
|---|---|
| `run_<TAG>_model_weights.pt` | `temporal_encoder`, `projection_head`, `event_encoder`, `gamestate_head` state dicts + config dict |
| `run_<TAG>_player_embeddings.pt` | `embeddings [P, 64]`, `player_ids`, `player_info`, `run_tag`, `model_type`, `model_version` |
| `run_<TAG>_training_history.json` | Per-epoch loss, accuracies, uniformity, sim gap, per-attribute accuracies, config |

Nothing is ever overwritten. All outputs are identified by `RUN_TAG = YYYYMMDD_HHMMSS`.

### 5.5 Optional Hyperparameter Tuning

`src/training/gnn_tuning.py`

```python
GNNHyperparameterTuner(config, train_fn, **data_kwargs)
tuner.run()          # runs configured number of trials
tuner.best_params()  # returns best hyperparameter dict
tuner.results_dataframe()  # full trial results table
```

Searchable parameters: `learning_rate`, `temperature`, `batch_size`, `uniformity_weight`, `gamestate_loss_weight`, `dropout`, `n_temporal_layers`, `n_heads`, `gradient_clip`, `weight_decay`.

---

## 6. Inference and Retrieval

### 6.1 Generating Player Embeddings

After training, each player's full event history is passed through the frozen temporal encoder and projection head:

```python
temporal_encoder.eval(); projection_head.eval()

for pid, eidxs in filtered_players.items():
    ev_emb = all_event_embeddings[eidxs[:MAX_SEQ_LEN]]  # [T, 128]
    # pad to MAX_SEQ_LEN if T < MAX_SEQ_LEN
    out = temporal_encoder(ev_emb.unsqueeze(0), tp, mk)
    player_embeddings[pid] = projection_head(out['player_embedding'])
```

Output: one 64-D L2-normalized vector per player.

### 6.2 Similarity Computation

`src/retrieval/similarity.py`

Since all embeddings are L2-normalized:

```
sim(p_a, p_b) = z_a · z_b  (dot product = cosine similarity)
```

Top-K retrieval:

```python
sims = embeddings_tensor @ query_embedding  # [P]
top_k = sims.argsort(descending=True)[:k]
```

### 6.3 SimilarityAPI

`src/retrieval/api.py`

```python
class SimilarityAPI:
    def find_similar(self, player_name: str, k: int = 10) -> List[Dict]
    def compare(self, player1: str, player2: str) -> float
    def get_embedding(self, player_name: str) -> torch.Tensor
    def search_by_position(self, position: str, k: int = 20) -> List[Dict]
```

---

## 7. Configuration Files

`src/configs/`

| File | Contents |
|---|---|
| `model.yaml` | Architecture hyperparameters (hidden_dim, n_layers, n_heads, dropout, pooling) |
| `train.yaml` | Training settings (epochs, batch_size, lr, temperature, loss weights) |
| `data.yaml` | Competition list, cache paths, filtering thresholds |
| `eval.yaml` | Precision@K settings, position group definitions |
| `tuning.yaml` | Hyperparameter search ranges and strategy |

Runtime configuration is also exposed directly in **Cell 2** of `training_pipeline.ipynb`. The YAML files are the canonical source of defaults.

---

## 8. Code Structure

```
MLSE_Player_Similarities/
├── training_pipeline.ipynb          # Standalone training (edit Cell 2, Run All)
├── analysis_pipeline.ipynb          # 7 VIZ panels + interactive player search
├── src/
│   ├── __init__.py
│   ├── configs/                     # YAML configuration files
│   │   ├── model.yaml
│   │   ├── train.yaml
│   │   ├── data.yaml
│   │   ├── eval.yaml
│   │   └── tuning.yaml
│   ├── datasets/
│   │   ├── adapters/
│   │   │   └── stats360_adapter.py      # StatsBomb open data loader
│   │   ├── builders/
│   │   │   └── event_graph_builder.py   # Event → PyG graph
│   │   └── schema_contracts.py          # EventRecord, PlayerRef, MatchContext schemas
│   ├── models/
│   │   ├── layers/
│   │   │   ├── edge_aware_gat.py        # EdgeAwareGATConv (split W_tm/W_op)
│   │   │   ├── film_layer.py            # FiLM conditioning module
│   │   │   └── sheaf_layer.py           # SheafDiffusionLayer (restriction maps)
│   │   └── encoders/
│   │       ├── event_graph_encoder.py   # EventGraphEncoder (GAT v3)
│   │       ├── sheaf_graph_encoder.py   # SheafGraphEncoder (Sheaf v4)
│   │       ├── temporal_transformer.py  # Time2Vec + hierarchical Transformer
│   │       └── fusion_heads.py          # ProjectionHead, GameStateConditionedHead
│   ├── training/
│   │   ├── losses.py                    # InfoNCE, Uniformity, GameState, Focal
│   │   ├── train.py                     # Training utilities
│   │   ├── metrics.py                   # Precision@K, embedding diagnostics
│   │   ├── callbacks.py                 # Checkpoint, early stopping helpers
│   │   └── gnn_tuning.py               # GNNHyperparameterTuner
│   ├── retrieval/
│   │   ├── similarity.py                # CosineSimilarity
│   │   ├── api.py                       # SimilarityAPI
│   │   └── index.py                     # FAISS/brute-force index wrapper
│   ├── evaluation/                      # Precision@K, cluster analysis
│   ├── baselines/
│   │   ├── optimal_transport.py         # Wasserstein distance baseline
│   │   └── ratio_similarity.py          # Aggregated stat cosine baseline
│   └── tests/
│       ├── test_builders.py
│       ├── test_layers.py
│       ├── test_losses.py
│       ├── test_retrieval.py
│       └── test_schemas.py
├── outputs/                             # All versioned run outputs
│   ├── events_cache.pkl
│   ├── event_embeddings_mask1_edge1_v3split.pt
│   ├── event_embeddings_mask1_edge1_v4sheaf.pt
│   ├── run_<TAG>_model_weights.pt
│   ├── run_<TAG>_player_embeddings.pt
│   └── run_<TAG>_training_history.json
├── docs/
│   ├── FINAL_REPORT.md
│   ├── TECHNICAL_DOCUMENTATION.md      # ← this file
│   ├── MATH_FOUNDATIONS.md
│   ├── FEATURE_DOCUMENTATION.md
│   ├── PROGRESS_REPORT.md
│   ├── FUTURE_IMPROVEMENTS.md
│   └── API_REFERENCE.md
└── requirements.txt
```

---

**Author:** Armen Bzdikian | **Contact:** bzdikiana11@gmail.com | **Last Updated:** April 2026
