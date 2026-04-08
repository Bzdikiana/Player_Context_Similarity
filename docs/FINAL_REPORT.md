# Context-Aware Player Similarity — Final Report

**Author:** Armen Bzdikian  
**Date:** April 2026  
**Version:** v4 (Sheaf NN + GAT)

> *For full mathematical derivations, see [MATH_FOUNDATIONS.md](MATH_FOUNDATIONS.md)*  
> *For architecture specs and code references, see [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md)*  
> *For feature definitions, see [FEATURE_DOCUMENTATION.md](FEATURE_DOCUMENTATION.md)*

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Data and Data Processing](#2-data-and-data-processing)
3. [Methods](#3-methods)
4. [Results](#4-results)
5. [What Comes Next](#5-what-comes-next)
6. [Appendix — Assumptions, Limitations & Technical Links](#appendix)

---

## 1. Introduction

Traditional football analytics compares players using aggregated statistics — goals per 90, pass completion rate, tackles won. These metrics capture outcomes but ignore the decision-making process behind them. Two players can have identical pass completion rates while one plays conservative backward passes and the other attempts progressive through balls. The statistics match; the playing styles are fundamentally different.

This project asks a different question:

> **If two players were placed in the same game situation, would they make similar decisions?**

We build a deep learning system that learns compact 64-dimensional player "fingerprints" — called **embeddings** — from StatsBomb 360 event data. Players whose fingerprints are close together tend to make similar decisions under similar circumstances, regardless of whether their traditional statistics agree.

The system reads the positions of all 22 players at each on-ball event, understands how each player's decisions evolve over a match, and condenses all of that into a single short vector per player encoding their **behavioural signature**.

The result is a similarity engine that can answer queries like *"Who plays most like Messi?"* — not based on goal tallies, but on how they read the game, choose actions, and respond to pressure.

### 1.1 What Defines "Similar"?

Two players are similar in this framework if, placed in the same game situation — same pitch configuration, same score, same minute — they tend to make the same choices. A player who almost always turns and plays short under pressure has a different signature from one who almost always drives forward. The embeddings capture those tendencies.

### 1.2 Two Models

We developed and compared two distinct GNN architectures to encode the spatial context of each event:

| | Model 1 — GAT (v3) | Model 2 — Sheaf NN (v4) |
|---|---|---|
| Core idea | Attention over nearby players | Learned restriction maps per edge |
| Key strength | Edge-aware spatial attention | Role-dependent perception between players |
| Teammate/opponent handling | Separate weight matrices (split) | Separate sheaf paths + node-conditioned maps |
| Complexity | Moderate | Higher — captures richer relational structure |
| Best for | Fast training, solid baseline | Richer interaction modelling |

Both models feed into the same downstream pipeline (Temporal Transformer + Projection Head + contrastive training).

---

## 2. Data and Data Processing

### 2.1 Data Source

All data comes from **StatsBomb's open-data repository**, specifically competitions that include **360 freeze-frame** information. Standard event data records what happened — a pass from point A to point B. The 360 data additionally records **the positions of all visible players at the moment of each event**. This matters enormously: the freeze-frame context lets us know not only that a player passed, but that they passed while under pressure from two defenders with a teammate making a run behind the defensive line.

### 2.2 Competitions Used

We train across 8 competitions to ensure the model learns general football decision-making rather than league-specific habits.

| Competition | Season | Approx. Matches |
|---|---|---|
| Bundesliga | 2023/24 | 306 |
| FIFA World Cup | 2022 | 64 |
| La Liga | 2020/21 | 380 |
| Ligue 1 | 2022/23 | 380 |
| Ligue 1 | 2021/22 | 380 |
| MLS | 2023 | 476 |
| UEFA Euro | 2024 | 51 |
| UEFA Euro | 2020 | 51 |
| **Total** | | **~2,088 matches** |

### 2.3 Scale

After loading and filtering:

- **~700,000 on-ball events** processed
- **2,034 unique players** meeting the minimum activity threshold
- Events span passes, carries, shots, duels, pressures, and more

### 2.4 Event Distribution

The event type breakdown mirrors real football accurately — passes dominate, shots are rare. This imbalance shapes how we train the model (see Section 3.6).

| Event Type | Share | Why It Matters |
|---|---|---|
| Pass | ~38% | Core decision: direction, distance, risk |
| Carry | ~23% | Ball progression patterns |
| Ball Receipt | ~16% | First-touch tendencies |
| Pressure | ~8% | Defensive engagement choices |
| Duel | ~4% | Physical contest behaviour |
| Shot | ~1% | High-value, selective — rare but distinctive |
| Other | ~10% | Clearances, interceptions, recoveries |

### 2.5 Processing Pipeline

Each raw event goes through a structured pipeline before training:

```
Raw StatsBomb Event
        |
        v
  Stats360Adapter          <- Loads event + 360 freeze frame, normalizes pitch
        |
        v
  EventGraphBuilder        <- Converts event to a graph of players
        |
        v
  GNN Encoder (cached)     <- Produces a 128-D event embedding per event
        |
        v
  Temporal Transformer     <- Sequences of events -> player-level representation
        |
        v
  Projection Head          <- Compresses to 64-D, L2-normalized
        |
        v
  Player Embedding (64-D)
```

**Key processing decisions:**

- **Pitch normalization:** All coordinates are rotated so the acting team always attacks left-to-right. This ensures spatial features are directionally consistent across all competitions and venues.
- **Actor position masking:** The acting player's position label is hidden during training. This forces the model to learn style from decisions, not from the shortcut of knowing "this is a striker."
- **Two-level caching:** Raw events are cached once; GNN embeddings are cached after the first encoding run. Subsequent training experiments skip both expensive steps.

### 2.6 Player Filtering

Only players with at least 2 qualifying matches, 10 events per match, and 50 total on-ball events are included. This ensures each player's fingerprint is built from meaningful data.

---

## 3. Methods

### 3.1 Overview: Four Stages from Freeze Frame to Fingerprint

| Stage | What Goes In | What Comes Out | Purpose |
|---|---|---|---|
| 1. Event Graph | 360 freeze frame | Graph of up to 22 players | Encode spatial context of each event |
| 2. GNN Encoder | Player graph | 128-D event embedding | Learn how players interact spatially |
| 3. Temporal Transformer | Sequence of event embeddings | 128-D player representation | Aggregate decisions across a match |
| 4. Projection Head | 128-D representation | 64-D fingerprint | Compact, comparable similarity space |

---

### 3.2 Stage 1 — Building the Event Graph

> *Full feature dimensions: [FEATURE_DOCUMENTATION.md](FEATURE_DOCUMENTATION.md#2-node-features-graph)*

Each on-ball event is converted into a graph. Every visible player is a **node**; every pair of players is connected by an **edge** describing their spatial relationship.

**What each node knows:** pitch position (normalized x, y), role (actor? teammate? opponent?), what type of action is happening.

**What each edge knows:** distance between the two players, whether they are on the same team, relative spatial displacement.

**What the graph knows (context):** match period, minute, current score differential, home or away.

<!--
  DIAGRAM PLACEHOLDER: Event Graph Structure
  ===========================================
  Suggested content:
  - A freeze frame snapshot (actual or schematic) of a real event
  - Overlay graph nodes as circles on the pitch: actor (gold), teammates (blue), opponents (red)
  - Edges connecting all visible players, labelled with distance / same-team
  - Caption the context vector in a corner box (score, minute, period)
  - Show ~18-22 player nodes and the dense edge connectivity
-->

The graph captures not just *what action is happening*, but *who is where* and *what the match situation is* at the moment of the decision.

---

### 3.3 Stage 2 — GNN Encoder (Two Architectures)

The GNN reads the event graph and outputs a single vector summarizing the spatial situation, the player relationships, and the match context.

We built two distinct architectures:

---

#### Model 1: Edge-Aware GAT (v3 — `gat_split`)

**Core idea:** Each player's representation is updated by attending to their neighbours. The spatial relationship between two players (distance, relative position, same team) directly influences how much one player's representation contributes to the other's update.

The v3 **split** variant uses separate learned weight matrices for teammate edges (`W_edge_tm`) and opponent edges (`W_edge_op`). The model learns that "a teammate 10 metres away" and "an opponent 10 metres away" carry fundamentally different information.

**Why this makes sense for football:** Players perceive their teammates differently from opponents. A midfielder assesses a nearby teammate's run differently from a nearby defender's press. Separate paths encode this perceptual distinction.

After the attention step, **FiLM conditioning** modulates each player's updated representation based on the match context: the same spatial configuration is interpreted differently at 0-0 in the 10th minute vs 0-2 in the 85th.

<!--
  DIAGRAM PLACEHOLDER: GAT Layer — Attention Mechanism
  ======================================================
  Suggested content:
  - Central node (actor, gold) surrounded by 3 teammate nodes (blue) and 4 opponent nodes (red)
  - Arrows from each neighbour into the actor, thickness = attention weight
  - Split labelling: W_edge_tm (blue arrows), W_edge_op (red arrows)
  - Side box: FiLM block showing context -> gamma, beta -> scale/shift node features
  - Multi-head note: 4 heads run in parallel, concatenated
-->

Three such layers run in sequence — by layer 3, each player's representation encodes information aggregated from their neighbours' neighbours. An attention-weighted pooling over all nodes produces the final **128-D event embedding**.

---

#### Model 2: Sheaf Neural Network (v4 — `sheaf`)

**Core idea:** In a standard GNN, every player "speaks the same language" — their features live in the same shared vector space. A Sheaf NN relaxes this: it learns a small **restriction map** (a transformation matrix) for each edge, allowing the model to describe how one player's local perspective *transforms* when communicated to another.

**Football motivation:** A goalkeeper and a striker genuinely perceive the same on-pitch configuration differently. The goalkeeper's "reading" of a centre-back's positioning reflects defensive organization; the striker's reading of the same CB reflects forward press opportunities. The sheaf construction gives each player-to-player connection its own transformation, encoding this role-dependent perception.

In our implementation:
- Restriction maps are **conditioned on both nodes' roles** (actor, teammate, opponent), so the transformation adapts to who is communicating with whom
- Teammate and opponent edges again use **separate paths**, preserving the same insight from the GAT split model
- Sheaf diffusion learns to minimize "disagreement" across edges through these role-specific transformations

<!--
  DIAGRAM PLACEHOLDER: Sheaf NN — Restriction Maps
  ==================================================
  Suggested content:
  - Three nodes: GK, CB, ST — show edge GK->CB with restriction map F_{GK,CB} (small 2x2 matrix)
  - Edge CB->ST with F_{CB,ST} (different matrix, visually distinct)
  - Arrow showing sheaf Laplacian: pulling representations toward agreement through each unique F
  - Contrast box: "GAT: all edges share W" vs "Sheaf: each edge has its own F"
  - Label: "role-dependent perception"
  - Show that both tm and op paths are separate (same as GAT split insight)
-->

---

#### GAT vs Sheaf — Side-by-Side

| Property | GAT v3 | Sheaf NN v4 |
|---|---|---|
| Core operation | Attention-weighted neighbour aggregation | Diffusion via learned restriction maps |
| Edge specialization | Split tm/op weight matrices | Node-conditioned restriction maps + tm/op paths |
| Layers | 3 | 3 |
| Context conditioning | FiLM after each layer | FiLM after each layer |
| Output | 128-D event embedding | 128-D event embedding |
| Key assumption | Relationships captured by attention weights | Different roles need different transformations |
| When it helps most | General spatial understanding | Capturing cross-role perceptual differences |

Both share the same downstream Temporal Transformer and Projection Head — the only difference is in how the event-level graph is encoded.

---

### 3.4 Stage 3 — Temporal Transformer

A player's style is defined not by a single event but by patterns across many decisions. The Temporal Transformer aggregates a player's sequence of event embeddings into a single player-level representation.

**Why a Transformer?** Self-attention lets the model identify which events in a player's history are most informative for characterizing their style — a crucial pass in a tight moment may tell more than 20 routine carries.

**Time2Vec:** Each event's position in the sequence is encoded with a linear component (simple ordering) and periodic components (first-half vs. second-half patterns, end-of-game behaviour). Full derivation in [MATH_FOUNDATIONS.md](MATH_FOUNDATIONS.md#6-temporal-transformer).

**Hierarchical pooling:** Divides the sequence into 8 temporal segments, summarizes each with within-segment attention, then summarizes across segments. This captures local patterns (decisions within a possession) and global patterns (consistency of style across the full match).

<!--
  DIAGRAM PLACEHOLDER: Temporal Transformer Flow
  ================================================
  Suggested content:
  - Horizontal row of event embedding boxes e1...e128
  - Time2Vec layer below adding a time signal to each
  - 2 stacked Transformer layers with attention arc arrows between events
  - Hierarchical pooling visualization:
      - Group events into 8 colour-coded segments
      - Within-segment attention -> 8 segment vectors
      - Segment Transformer -> final attention pooling
  - Output: one 128-D player representation box on the right
-->

---

### 3.5 Stage 4 — Projection Head

A brief 2-layer network compresses the 128-D player representation to the final **64-D fingerprint**, followed by L2 normalization. L2 normalization places every player on the surface of a unit sphere, where comparing any two players reduces to measuring the angle between them.

---

### 3.6 Training: Three Simultaneous Signals

Training teaches the model through three complementary loss functions working at the same time:

---

**Signal 1 — Contrastive Learning (InfoNCE)**

*Motivation:* Pull the same player's embeddings together; push different players apart.

Each training step samples 32 players. Each player contributes two sequences from different matches. The model is rewarded for placing both sequences from the same player close together, while keeping sequences from different players apart.

$$\mathcal{L}_{\text{contrastive}} = -\log \frac{\exp(\text{sim}(z_i, z_i^+) / \tau)}{\sum_{j} \exp(\text{sim}(z_i, z_j) / \tau)}$$

Temperature $\tau = 0.07$ controls sharpness. Full derivation: [MATH_FOUNDATIONS.md § 2](MATH_FOUNDATIONS.md#2-contrastive-learning-infonce).

---

**Signal 2 — Uniformity Loss**

*Motivation:* Prevent embedding collapse — the failure where all players map to the same region of the space.

The uniformity loss penalizes clustering; it pushes embeddings to spread evenly across the sphere. A healthy uniformity value of approximately −3.9 means the space is well-used. Full derivation: [MATH_FOUNDATIONS.md § 3](MATH_FOUNDATIONS.md#3-uniformity-loss).

---

**Signal 3 — Game-State Conditioned Head**

*Motivation:* Force the embedding to encode *decision-making*, not just player identity.

A small auxiliary network takes a player's embedding and the current match state, and must predict 6 aspects of the player's next action:

| Attribute | Description | Classes |
|---|---|---|
| Action type | What they do (pass, dribble, shot, etc.) | 34 |
| Direction zone | Where the action is directed | 6 |
| Distance zone | How far the action reaches | 4 |
| Height zone | Ground, low, or high | 3 |
| Pressure flag | Under pressure or not | 2 |
| Progression zone | How much play advances | 3 |

If the embedding truly encodes a player's style, it should allow predicting what they would do in a given situation. By end of training we see ~79% accuracy at predicting action type across 34 classes (random baseline: 2.9%).

The conditioning mechanism — **FiLM modulation** — allows predictions to be sensitive to context. A player's behaviour under pressure in the 85th minute when losing is modelled differently from their behaviour under similar spatial pressure while winning 2-0. Full derivation: [MATH_FOUNDATIONS.md § 4](MATH_FOUNDATIONS.md#4-game-state-conditioned-loss).

<!--
  DIAGRAM PLACEHOLDER: Game-State Conditioned Head
  ==================================================
  Suggested content:
  - Two inputs: Player embedding (64-D, purple) and Match state (score, min, period -> 128-D, grey)
  - FiLM block: match state -> gamma, beta -> scale and shift the player embedding
  - Output: modulated h (128-D)
  - 5 classification head boxes below: action_type (34), direction (6), distance (4), height (3), pressure (2), progression (3)
  - Each head produces one prediction
  - Caption: "If the embedding knows how you play, it can predict what you'd do in this game state"
-->

**Combined Training Loss:**

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{contrastive}} + 0.1 \cdot \mathcal{L}_{\text{uniformity}} + 0.15 \cdot \mathcal{L}_{\text{game-state}}$$

The weights (0.1 and 0.15) keep auxiliary tasks as guides rather than letting them override the primary contrastive objective.

---

### 3.7 Full Pipeline Diagram

<!--
  DIAGRAM PLACEHOLDER: Full Pipeline Architecture
  =================================================
  Suggested content — a clean vertical/horizontal flow chart:
  
  [StatsBomb 360 Event] 
        |
  [EventGraphBuilder] -> nodes (players), edges (spatial), context (match state)
        |
  +---------------------------------+
  | GNN ENCODER (choose one)        |
  | Left path:  GAT v3              |
  |   3x Edge-Aware GAT layers      |
  |   Split tm/op projections       |
  |   FiLM conditioning             |
  | Right path: Sheaf NN v4         |
  |   3x Sheaf Diffusion layers     |
  |   Node-conditioned restriction  |
  |   FiLM conditioning             |
  |                                 |
  | Both -> Attention Pooling       |
  | -> 128-D Event Embedding        |
  | (CACHED TO DISK after 1st run)  |
  +---------------------------------+
        |
  [TEMPORAL TRANSFORMER]
    2-layer Transformer + Time2Vec
    Hierarchical pooling (8 segments)
    -> 128-D Player Representation
        |
        +-------------------+
        |                   |
  [PROJECTION HEAD]   [GAME-STATE HEAD]  <- training only
  128 -> 64, L2       FiLM + 6 classifiers
  normalized          Focal Loss
        |
  [64-D Player Fingerprint]
        |
  [Cosine Similarity] -> "Who plays like X?"
-->

---

## 4. Results

> *This section presents metrics from training runs completed April 2026. Diagram placeholders mark where visualizations from the analysis notebook will be inserted.*

### 4.1 Training Runs Completed

| Run Tag | Model | Epochs | Players Embedded |
|---|---|---|---|
| `20260402_205106` | Sheaf NN (v4) | 20 | 2,034 |
| `20260402_222606` | Sheaf NN (v4) | 20 | 2,034 |
| `v2_single_edge` baseline | GAT (v3) | 10 | 2,034 |

### 4.2 Training Metrics

| Metric | GAT v3 (10 epochs) | Sheaf v4 (20 epochs) |
|---|---|---|
| Game-state accuracy (mean) | 78.6% | *(to be filled after validation)* |
| Action type accuracy (34 cls) | 79.7% | *(to be filled)* |
| Uniformity loss | −3.92 | *(to be filled)* |
| Similarity gap (pos − neg) | +0.094 | *(to be filled)* |
| Players embedded | 2,034 | 2,034 |

**Game-State Accuracy by Attribute (GAT v3 baseline, epoch 10):**

| Attribute | Accuracy | Random Baseline | Improvement |
|---|---|---|---|
| Action type (34 classes) | 79.7% | 2.9% | **27×** |
| Direction zone (6 classes) | 63.8% | 16.7% | **3.8×** |
| Distance zone (4 classes) | 79.1% | 25.0% | **3.2×** |
| Height zone (3 classes) | 89.3% | 33.3% | **2.7×** |
| Pressure flag (2 classes) | 81.8% | 50.0% | **1.6×** |
| Progression zone (3 classes) | 78.2% | 33.3% | **2.3×** |

All attributes substantially exceed random chance. Action type at 79.7% across 34 classes — 27× the random baseline — is the strongest confirmation that the embeddings encode genuine decision-making patterns.

### 4.3 Training Curves

<!--
  DIAGRAM PLACEHOLDER: Training Curves
  ======================================
  4-panel plot (from analysis_pipeline.ipynb):
  1. Total loss over epochs — GAT v3 (blue) and Sheaf v4 (orange) on same axes
  2. Game-state accuracy over epochs — both models
  3. Uniformity loss over epochs — both models
  4. Similarity gap (pos_sim - neg_sim) over epochs — both models
  
  Use outputs/run_20260402_*_training_history.json for Sheaf data.
  Use outputs/v2_single_edge/*_training_history.json for GAT data.
-->

### 4.4 Embedding Space

<!--
  DIAGRAM PLACEHOLDER: UMAP / PCA Projection
  ============================================
  2D scatter of all 2,034 player embeddings:
  - Colour by position group: GK (black), CB (dark blue), FB (medium blue),
    CDM (green), CM (lime), CAM (yellow), WF (orange), ST (red)
  - Label 8-10 landmark players (Messi, Van Dijk, De Bruyne, Mbappe, etc.)
  - Circle the GK cluster to highlight goalkeeper isolation
  - Optional: draw convex hull per position group
  - Run for both GAT v3 and Sheaf v4 and compare side-by-side
-->

Key observations from the GAT baseline:
- Goalkeepers form a clearly isolated cluster — their event patterns are highly distinctive
- Position groups cluster naturally, with stylistic variation spread *within* each group
- Embeddings occupy ~28–30 effective dimensions (out of 64), indicating the space is well-used

### 4.5 Similarity Examples

<!--
  DIAGRAM PLACEHOLDER: Similarity Heatmap
  =========================================
  For a curated set of ~20-25 well-known players:
  - Show cosine similarity matrix as a coloured heatmap (blue=low, red=high)
  - Cluster players by position group along both axes
  - Highlight: Messi-similar cluster, Van Dijk-similar cluster, goalkeeper block
  - Include one example per position group
-->

**Selected similarity results (from GAT v3):**

- **Messi** — Creative ball-carrying attackers who dribble in tight space, seek key passes behind the line, and shoot from central/half-space positions.
- **Virgil van Dijk** — Dominant ball-playing centre-backs making long diagonal passes, winning aerial duels, and positioning to intercept.
- **Kylian Mbappé** — High-speed attackers who drive forward on carries, exploit depth, and shoot after one-on-one situations.

These results emerge from the learned embedding space, not from any hard-coded rules.

### 4.6 Validation Approach

**Position-based Precision@K:** The top-K most similar players to any given player should predominantly share their positional role. This serves as a minimum sanity check — if the model cannot retrieve same-position players, it has not learned meaningful structure.

**Expert benchmark (planned):** A curated set of anchor players with expected similar/dissimilar pairs, evaluated by football domain experts. This provides qualitative ground truth for whether similarity captures *style* beyond *role*.

<!--
  DIAGRAM PLACEHOLDER: Precision@K Bar Chart
  ============================================
  Bar chart with position groups on x-axis, Precision@1 / @5 / @10 as grouped bars:
  - GK expected highest (most distinctive patterns)
  - Midfield expected more spread (high stylistic variation within the group)
  - Show side-by-side comparison: GAT v3 vs Sheaf v4
  - Horizontal dashed line = random chance per group
-->

---

## 5. What Comes Next

### 5.1 More Training

Training curves for both models show game-state accuracy still improving near the final epoch. Running 30–50 epochs is likely to yield meaningfully better embeddings with the infrastructure already in place.

### 5.2 Hyperparameter Tuning

The pipeline includes an automated tuner (`GNNHyperparameterTuner` in `src/training/gnn_tuning.py`) that searches over temperature, batch size, learning rate, and loss weights. Running a proper sweep before the main training run could close the gap between current embeddings and their potential ceiling.

### 5.3 Hard Negative Mining

The 31 "negative" players per training batch are currently sampled randomly. **Hard negatives** — two players in the same position group but with different styles — force the model to learn finer style distinctions rather than just separating roles. This is likely one of the highest-impact improvements available without new data.

### 5.4 Situation-Conditioned Similarity

The current system produces one fingerprint per player. A powerful extension is **situation-specific fingerprints**: "Who plays like Messi in build-up?" vs "Who plays like Messi in transition?" This requires filtering each player's events by game phase before embedding — the pipeline already supports this through event metadata tags.

### 5.5 What Better Data Would Unlock

The most significant improvements would come from richer data sources:

| Data Source | What It Adds | How It Improves the Model |
|---|---|---|
| **Premier League 360** | ~380 more matches, broad global player pool | Reduces league imbalance, expands coverage |
| **Serie A 360** | Italian tactical variety | Broader stylistic diversity |
| **Full tracking data (10Hz)** | All players every 100ms, not just freeze frame snapshots | Off-ball movement, pressing shape, runs behind play |
| **Outcome data (xG, xT)** | Quality of each decision's outcome | Enable outcome-aware similarity (clinical vs wasteful) |
| **Biomechanical / physical data** | Speed, acceleration, physical profile | Pair physical attributes with decision-making style |
| **Tactical event tags** | Game phase (build-up, transition, set piece) | Better FiLM conditioning context |
| **Multi-season data** | Same player across 2+ seasons | Track style evolution over a career |

The single highest-impact addition would be **full tracking data** — freeze frames only capture the instant of an event, while tracking data would let the model see off-ball runs, pressing triggers, and defensive shape. Much of what makes a player distinctive happens *between* on-ball events.

### 5.6 Model Improvements

- **Outcome awareness:** Add an auxiliary prediction head for whether an action succeeded (pass completion, shot on target). This lets the model distinguish progressive intent from progressive execution.
- **Reliability-weighted similarity:** Weight similarity scores by each player's event count — fingerprints from 50 events are noisier than those from 500.
- **Explanation layer:** Surface *why* two players are similar — what action types, zones, and pressure contexts are most shared — rather than only providing a similarity score.
- **Multi-scale temporal modelling:** Currently, sequences are truncated at 128 events. Longer sequences with hierarchical chunking could capture across-match style consistency.

### 5.7 Expert Validation and Scouting Integration

Before deployment, structured expert review is essential:

- Present similarity results for a curated player set to football analysts or scouts
- Ask them to rate: does this match their qualitative assessment?
- Identify specific failure modes: where does the model confuse playing style with positional role?
- Use feedback to prioritize model and data improvements

The output of this review would directly guide the next development cycle.

---

<a name="appendix"></a>
## Appendix — Assumptions, Limitations & Technical Links

### A.1 Data and Processing Assumptions

| Assumption | What We Assume | When It Might Break |
|---|---|---|
| Freeze frames are representative | Visible players approximate the true on-pitch configuration | Players outside camera view are missing — may undercount defensive shape on far side |
| Pitch normalization is consistent | All pitches 120×80 yards, coordinates comparable across venues | Non-standard pitches or source coordinate errors |
| Events are comparable across competitions | A pass in Bundesliga and a pass in MLS are modelled identically | Significant tactical differences between leagues |
| Position labels are static | Player positions from lineup data do not change mid-match | Full-backs pushing into midfield, positional rotations |
| Minimum 50 events is sufficient | Produces a stable, representative embedding | Players near threshold have noisier fingerprints |
| Events are independent within a batch | Training treats each sequence as independent | Players in the same match interact; their events are correlated |

### A.2 Model Assumptions

| Assumption | Motivation | Limitation |
|---|---|---|
| Decision-making defines similarity | We want style, not statistics | Cannot distinguish a clinical finisher from a wasteful but equally decisive one |
| Temporal patterns matter | Sequences reveal style better than isolated events | Cross-match style variation within a single player is not fully captured |
| Match-state context improves conditioning | A player's choices change with score and time | The 8-D context is coarse — richer tactical context would improve FiLM |
| FiLM across layers is sufficient | Context modulates at every GNN layer | Physical attributes, fatigue, opponent quality not modelled |
| In-batch negatives are sufficient | Standard contrastive learning practice | 32 negatives from 2,034 players is sparse; hard negatives would improve quality |

### A.3 How the Models Align with Data Processing

- **Actor position masking** removes the shortcut that would let the model cheat by using position labels. The GNN must learn *how* the player acts, not *what position label* they carry.
- **Event graph construction** directly operationalizes the 360 freeze frame: players become nodes, spatial distances become edges, match state becomes the FiLM conditioning signal.
- **Temporal aggregation** uses the natural time ordering of events per player per match, matching the structural reality of the data.
- **Player filtering** ensures the model trains on players with enough events for a stable fingerprint — aligning data quality requirements with model input needs.
- **Two-level caching** reflects the staged pipeline: GNN encoding is expensive (done once per model type), temporal training is cheap (done every experimental run).

### A.4 Model and Data Limitations

| Limitation | Impact | Potential Path Forward |
|---|---|---|
| No Premier League / Serie A 360 data | Key players absent; league imbalance | Acquire or license additional 360 data |
| On-ball events only | Off-ball movement, pressing runs, defensive shape invisible | Requires full tracking data |
| Outcome-blind | Cannot distinguish clinical from wasteful decision-making | Outcome-conditioned auxiliary prediction head |
| No physical attributes | Cannot separate physically dominant from technical players of similar type | Fuse external player attribute data at projection head |
| Static position labels | Positional fluidity during matches partially invisible | Per-event inferred position from event context |
| Low-event player noise | 50-event minimum can produce unstable fingerprints | Reliability weighting; higher threshold |
| League imbalance | MLS and Ligue 1 contribute disproportionately | Stratified sampling or competition weighting during training |
| No temporal gap modelling | Style shifts over a season not captured | Multi-season embeddings with time-aware contrastive learning |

### A.5 Links to Full Technical Documentation

| Topic | Document |
|---|---|
| Full architecture specs, layer dimensions, code references | [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md) |
| All mathematical derivations in full | [MATH_FOUNDATIONS.md](MATH_FOUNDATIONS.md) |
| Every input feature, dimension-by-dimension | [FEATURE_DOCUMENTATION.md](FEATURE_DOCUMENTATION.md) |
| Full roadmap and improvement tracking | [FUTURE_IMPROVEMENTS.md](FUTURE_IMPROVEMENTS.md) |
| Python API reference | [API_REFERENCE.md](API_REFERENCE.md) |

### A.6 Glossary

| Term | Plain-Language Definition |
|---|---|
| **Embedding / Fingerprint** | A 64-number vector representing a player's decision-making style |
| **GNN** | Graph Neural Network — learns on graphs of connected nodes and edges |
| **GAT** | Graph Attention Network — weights each neighbour's contribution via learned attention |
| **Sheaf NN** | A GNN where each edge has its own learned transformation, enabling role-dependent communication |
| **FiLM** | Feature-wise Linear Modulation — conditions a module on an external signal (here, match context) |
| **Contrastive Learning** | Training approach that pulls similar examples together and pushes dissimilar ones apart |
| **InfoNCE** | The specific contrastive loss used — treats all other batch members as negatives |
| **Uniformity Loss** | Regularizer that spreads embeddings evenly across the sphere, preventing collapse |
| **Time2Vec** | Learnable time encoding with linear and periodic components |
| **Hierarchical Pooling** | Multi-stage sequence summarization capturing local and global patterns |
| **Focal Loss** | Loss that focuses on hard examples — critical given class imbalance (passes >> shots) |
| **Precision@K** | Fraction of top-K similar players sharing the same positional role |
| **360 Freeze Frame** | Positions of all visible players at the moment of an on-ball event |
| **Cosine Similarity** | Dot product of L2-normalized vectors — the angle between fingerprints (range −1 to +1) |

---

*Report prepared by Armen Bzdikian, April 2026*  
*Contact: bzdikiana11@gmail.com*
