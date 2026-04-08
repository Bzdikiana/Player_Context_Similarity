# Future Improvements & Roadmap
## Player Similarity Model

**Author:** Armen Bzdikian | **Last Updated:** April 2026

> This document tracks the full improvement roadmap — what has been completed and what comes next.
> For a narrative summary, see [FINAL_REPORT.md § 5](FINAL_REPORT.md#5-what-comes-next).

---

## What Has Been Completed

These items from earlier development cycles have been shipped:

| Item | When | Details |
|---|---|---|
| Consolidate 14 → 26 position labels | v2 | 25 StatsBomb positions + unknown; 8 analysis groups for eval |
| Edge-aware GAT with split tm/op projections | v3 | `W_edge_tm` / `W_edge_op` — separate teammate and opponent projection paths |
| FiLM conditioning in GNN | v3 | Context modulates node features after each GAT layer |
| Game-state conditioned training head | v3 | 6 attribute heads, FiLM modulation, replaces earlier action prediction |
| Uniformity loss | v3 | Weight 0.1, target range [−2.5, −4.0] |
| Focal Loss for class imbalance | v3 | γ=2.0, label smoothing=0.1 for all 6 attribute heads |
| Actor position masking | v3 | Prevents label shortcut; model must learn style from decisions |
| Versioned output pipeline | v3 | `RUN_TAG = YYYYMMDD_HHMMSS`; nothing overwritten |
| Split training/analysis notebooks | v3 | `training_pipeline.ipynb` + `analysis_pipeline.ipynb` |
| GNN hyperparameter tuner | v3 | `GNNHyperparameterTuner` built and ready to run |
| Sheaf Neural Network encoder | v4 | `SheafGraphEncoder` — node-conditioned restriction maps, team-split paths |
| 20-epoch production runs (Sheaf v4) | v4 | `run_20260402_205106`, `run_20260402_222606` |

---

## Near-Term Improvements

### 1. Longer Training

**Status:** Not yet run at scale for GAT v3

**Current state:** GAT v3 ran 10 epochs; Sheaf v4 ran 20. Training curves for both show game-state accuracy still improving near the end of the run.

**Plan:**
- Run GAT v3 to 30 epochs for direct comparison with Sheaf v4
- Run Sheaf v4 to 50 epochs and track convergence
- Watch for: uniformity plateau, game-state acc saturation, similarity gap stability

---

### 2. Hyperparameter Tuning

**Status:** Infrastructure built; not yet run at scale

**Current defaults (untuned):**

| Parameter | Current Value | Search Range |
|---|---|---|
| Temperature | 0.07 | 0.05, 0.07, 0.10 |
| Uniformity weight | 0.1 | 0.05, 0.10, 0.20 |
| Game-state weight | 0.15 | 0.05, 0.10, 0.20 |
| Batch size | 32 | 32, 64 |
| Learning rate | 1e-4 | 5e-5, 1e-4, 3e-4 |
| Dropout | 0.1 | 0.05, 0.10, 0.15 |
| Temporal layers | 2 | 2, 3 |
| Attention heads | 4 | 4, 8 |

**Plan:**
```python
# In training_pipeline.ipynb:
RUN_TUNING = True
TUNING_TRIALS = 20
TUNING_EPOCHS = 5
TUNING_STEPS = 50
```

---

### 3. Expert Validation

**Status:** Not yet completed

**Why this is critical:** The model produces intuitively reasonable results for well-known players, but no ground-truth similarity benchmark exists. Without expert validation, we cannot know whether the model captures *style* or merely *role*.

**Plan:**
- Build a curated benchmark: 20–30 anchor players × 3 "expected similar" and 3 "expected different" players per anchor
- Score: how often does the model's top-K retrieval include the expected similar players?
- Identify systematic failure modes: which position groups or play styles does the model misrepresent?
- Use feedback to prioritize model and data improvements

---

## Medium-Term Improvements

### 4. Hard Negative Mining

**Problem:** 32 random players per batch as negatives. Two creative midfielders with similar styles may rarely appear in the same batch — so the model never has to distinguish them.

**Design:**
```python
def sample_hard_negatives(pid, valid_players, player_positions, k=8):
    # 1. Find players in the same position group
    same_pos_players = [p for p in valid_players if player_positions.get(p) == player_positions.get(pid)]
    # 2. Sample k of these as hard negatives
    return random.choices(same_pos_players, k=k)
```

Mix: 50% random negatives + 50% same-position hard negatives.

**Expected impact:** Sharper within-position style separation; better Precision@K for position groups with high stylistic variance (CM, CAM, ST).

---

### 5. Situation-Conditioned Similarity

**Problem:** One embedding per player summarizes their entire career in the training data. Cannot answer: "Who plays like Messi in build-up vs transition?"

**Design:**
- Filter each player's events by game phase before embedding
- Game phases derived from: possession metadata, field position at event, match state
- Produce multiple embeddings per player: `z_buildup`, `z_transition`, `z_press`, `z_defensive`

**Challenge:** Splits reduce event counts per player per phase — may push many players below the minimum threshold.

---

### 6. Reliability Weighting

**Problem:** Players with 51 events have noisier embeddings than players with 500. The current similarity function treats both equally.

**Design:**

$$\text{sim\_weighted}(p_a, p_b) = \text{sim}(z_a, z_b) \cdot w(n_a, n_b)$$

$$w(n_a, n_b) = \min\left(\frac{\min(n_a, n_b)}{n_{\text{ref}}}, 1\right)$$

where $n_{\text{ref}} = 200$ events and $n_a, n_b$ are event counts. This smoothly reduces the score when either player has few events. The `ReliabilityHead` scaffold already exists in `src/models/encoders/fusion_heads.py`.

---

### 7. Explanation Layer

**Problem:** The API returns "Player A is most similar to Player B (0.74)" but gives no reason.

**Design:** For a similar pair, compute and surface:
- Shared top action types (by frequency in event histories)
- Overlapping zones of operation on the pitch
- Pressure response concordance (how often both players play backward vs forward under pressure)
- Pass direction/distance distribution comparison

This does not require additional training — it is post-hoc analysis on the metadata already cached alongside embeddings.

---

## Longer-Term: Data Wishlist

The single largest bottleneck is data. Here is what we would want and why:

| Data | Source | Priority | What It Unlocks |
|---|---|---|---|
| Premier League 360 data | StatsBomb licensed | High | 380 more matches, all major global players |
| Serie A 360 data | StatsBomb licensed | High | Italian tactical variety; more defender archetypes |
| Full tracking data (10 Hz) | Tracab / OPTA / etc. | Very High | Off-ball movement — the biggest current blind spot |
| Expected Threat (xT) per action | Derived or licensed | Medium | Action quality conditioning — distinguish intent from execution |
| Biomechanical player data | Wyscout / InStat | Medium | Pair decision-making with physical profile |
| Multi-season 360 data | StatsBomb licensed | Low-Med | Track style evolution; longitudinal player similarity |
| GPS/accelerometry | Clubs directly | Low (complex) | Fatigue effects on decision-making |

**Full tracking data would be the most transformative.** Freeze frames give us positions at the moment of each event — tracking data gives positions at 10 Hz throughout the match, including off-ball runs, defensive press shapes, and off-ball movement patterns. A large fraction of what distinguishes players happens when they do not have the ball.

---

## Longer-Term: Model Improvements

### Outcome-Aware Training

**Problem:** The current model is deliberately outcome-blind — it measures what a player *tries*, not whether it *works*. A player who attempts ambitious through balls that rarely connect is treated the same as one whose through balls are completed 80% of the time.

**Design:** Add an outcome prediction head alongside the game-state conditioned head:

```
Inputs: z_p (64-D), event_context (128-D)
Target: binary outcome (pass completed? shot on target? duel won?)
Loss: BCE with reliability weighting
```

This would let the retrieval API offer two similarity modes: "same decisions" vs "same outcomes."

### Multi-Scale Temporal Modelling

**Problem:** Sequences are truncated at 128 events. A player's style across an entire season (thousands of events) is represented by a single 128-event window.

**Design:** Run the temporal encoder on multiple windows per player, then aggregate using a player-level attention pooling — similar to the hierarchical approach but at the match/season level rather than within a single sequence.

### Cross-League Transfer / Domain Adaptation

**Problem:** MLS and Ligue 1 data are over-represented in the training set. A Ligue 1 midfielder's embedding may be more influenced by league-specific tactical patterns than by their individual style.

**Design:** Competition-aware training with either:
- Competition embedding concatenated to context vector
- Domain adversarial training: auxiliary head predicts which competition an event came from, but main model trained to fool it (invariance)

---

## Reference: Current Model Versions

| Version | Key Architecture | Cache Tag | Status |
|---|---|---|---|
| v2 | GAT (single shared edge W) | `mask1_edge1` | Superseded |
| v3 (`gat_split`) | Edge-aware GAT, split tm/op W | `mask1_edge1_v3split` | Baseline |
| **v4 (`sheaf`)** | **Sheaf NN, node-conditioned F, team-split** | **`mask1_edge1_v4sheaf`** | **Current** |

---

**Author:** Armen Bzdikian | **Contact:** bzdikiana11@gmail.com | **Last Updated:** April 2026
