# Feature Documentation
## Player Similarity Model — v3 (GAT) & v4 (Sheaf NN)

**Author:** Armen Bzdikian | **Last Updated:** April 2026

> This document describes every input feature to the model, dimension by dimension.
> For architectural context, see [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md).
> For mathematical details, see [MATH_FOUNDATIONS.md](MATH_FOUNDATIONS.md).

---

## Table of Contents

1. [Raw Event Data](#1-raw-event-data)
2. [Node Features (Graph)](#2-node-features-graph)
3. [Edge Features (Graph)](#3-edge-features-graph)
4. [Context Features (Match State)](#4-context-features-match-state)
5. [Temporal Features](#5-temporal-features)
6. [Game-State Attribute Labels](#6-game-state-attribute-labels)
7. [Position Labels and Groups](#7-position-labels-and-groups)
8. [Feature Assumptions and Limitations](#8-feature-assumptions-and-limitations)

---

## 1. Raw Event Data

### 1.1 StatsBomb Event Record (`EventRecord`)

Each event from StatsBomb is parsed into an `EventRecord` schema contract (`src/datasets/schema_contracts.py`):

| Field | Type | Description |
|---|---|---|
| `event_id` | str | Unique event identifier |
| `match_id` | str | Match identifier |
| `event_type` | str | One of 33 StatsBomb event types |
| `location` | Location or None | Pitch coordinates `(x, y)` |
| `end_location` | Location or None | End coordinates `(x, y)` for passes, carries, shots |
| `timestamp` | float | Time in match (seconds elapsed) |
| `period` | int | 1 = first half, 2 = second half, 3–4 = extra time, 5 = penalties |
| `actor` | PlayerRef | Acting player: `player_id`, `player_name`, `position`, `team_id` |
| `context` | MatchContext | `score_for`, `score_against`, `is_home` |
| `freeze_frame` | List[FreezeEntry] | Each visible player: `location`, `teammate`, `actor` |
| `tags` | Dict[str, Any] | Sub-attributes: `pass_height`, `under_pressure`, etc. |

### 1.2 Event Type Categories

33 StatsBomb event types are encoded (index 0–32), plus index 33 as the "unknown" catch-all:

```
0: Pass                    12: Interception          24: Ball Recovery
1: Ball Receipt*           13: Miscontrol            25: 50/50
2: Carry                   14: Block                 26: Referee Ball-Drop
3: Clearance               15: Bad Behaviour         27: Shield
4: Dispossessed            16: Ball Receipt**        28: Tactical Shift
5: Dribble                 17: Error                 29: Starting XI
6: Dribbled Past           18: Goal Keeper           30: Substitution
7: Duel                    19: Half Start            31: Injury Stoppage
8: Foul Committed          20: Half Time             32: Player On/Off
9: Foul Won                21: Own Goal Against      33: Unknown
10: Goalkeeper             22: Own Goal For
11: Shot                   23: Pressure
```

Events 29–32 (Starting XI, Half Start, Substitution, Injury Stoppage) are **filtered out** — they are administrative events, not decisions.

---

## 2. Node Features (Graph)

Each node represents one visible player in the freeze frame. Total dimension: **66**.

| Range | Dims | Feature | Construction |
|---|---|---|---|
| 0–25 | 26 | Position one-hot | 25 StatsBomb positions + 1 unknown position |
| 26–27 | 2 | Normalized pitch location | `x / 120`, `y / 80` |
| 28 | 1 | `is_actor` | 1 if this is the on-ball player, 0 otherwise |
| 29 | 1 | `on_ball` | 1 if this player currently possesses the ball |
| 30 | 1 | `is_teammate` | 1 if same team as actor, 0 otherwise |
| 31 | 1 | `is_opponent` | 1 if different team from actor, 0 otherwise |
| 32–65 | 34 | Event type one-hot | 33 event types + 1 unknown; non-zero only for actor node |

**Implementation notes:**
- `is_actor` and `on_ball` are typically both 1 only for the actor node. They are provided separately for flexibility in models that may distinguish these roles.
- Event type dims 32–65 are **non-zero only for the actor node**. All other nodes have zeros in this range, meaning non-actors contribute no event-type signal.
- When `MASK_ACTOR_POSITION = True` (default): dims 0–25 for the actor node are **zeroed out**. This prevents the model from taking a shortcut: "this node has position = striker → this is a shooting event → this player is a striker." The model must instead learn style from the spatial context and action sequence.

### 2.1 StatsBomb Positions (26 classes)

| Index | Position | Index | Position |
|---|---|---|---|
| 0 | Unknown | 13 | Left Midfield |
| 1 | Goalkeeper | 14 | Left Center Midfield |
| 2 | Right Back | 15 | Center Midfield |
| 3 | Right Center Back | 16 | Right Center Midfield |
| 4 | Center Back | 17 | Right Midfield |
| 5 | Left Center Back | 18 | Left Attacking Midfield |
| 6 | Left Back | 19 | Center Attacking Midfield |
| 7 | Right Wing Back | 20 | Right Attacking Midfield |
| 8 | Left Wing Back | 21 | Left Wing |
| 9 | Right Defensive Midfield | 22 | Right Wing |
| 10 | Center Defensive Midfield | 23 | Left Center Forward |
| 11 | Left Defensive Midfield | 24 | Striker |
| 12 | Center Midfield | 25 | Right Center Forward |

---

## 3. Edge Features (Graph)

Edges connect all pairs of visible players (fully connected graph). Direction is bidirectional (both `(v, u)` and `(u, v)` edges exist). Total dimension: **4**.

| Index | Feature | Construction |
|---|---|---|
| 0 | Distance (normalized) | Euclidean distance / pitch diagonal ≈ 144 yards |
| 1 | Same-team flag | 1 if both players on the same team, 0 otherwise |
| 2 | Relative x | `(x_u − x_v) / 120` |
| 3 | Relative y | `(y_u − y_v) / 80` |

**Notes:**
- Distance alone would not distinguish direction; features 2 and 3 add directional information.
- Pitch diagonal ≈ $\sqrt{120^2 + 80^2} \approx 144$ yards, so distance feature ∈ [0, 1].
- For the GAT split model (v3) and the Sheaf team-split (v4), `same_team` (index 1) determines which projection path is used.

---

## 4. Context Features (Match State)

A global context vector appended to each graph. Total dimension: **8**.

| Index | Feature | Construction |
|---|---|---|
| 0–4 | Period one-hot | 5 periods: 1st half, 2nd half, ET1, ET2, Penalties |
| 5 | Normalized minute | `minute / 90` (unbounded, may exceed 1 in extra time) |
| 6 | Score differential | `(actor_team_score − opponent_score) / 5`, clipped to [−1, +1] |
| 7 | Is home | 1 if acting player's team is the home team, 0 otherwise |

**Usage:** This context vector drives **FiLM conditioning** in both the GNN encoder (modulates node features after each layer) and the GameStateConditionedHead during training (provides the match-state component for predicting next actions).

**Limitations:**
- The context is coarse — tactical formation, possession phase, pressing intensity are not encoded
- Score differential is clipped and scaled, losing information at score margins > 5

---

## 5. Temporal Features

### 5.1 Time2Vec Encoding

Applied to normalized position $\tau$ in the event sequence (0 = first event, 1 = last):

| Component | Formula | Purpose |
|---|---|---|
| Linear (i=0) | $\omega_0 \tau + \phi_0$ | Captures monotone time trend |
| Periodic (i>0) | $\sin(\omega_i \tau + \phi_i)$ | Captures cyclical patterns (half structure, end-of-game) |

Dimension: half of the hidden dim (128), split equally between linear and periodic components.

All $\omega_i, \phi_i$ are **learnable parameters**, initialized from the standard positional encoding frequencies.

### 5.2 Sequence Construction

For each player's embedding generation:
- Events are sorted chronologically per match
- Up to `MAX_SEQ_LEN = 128` events are used per player
- If a player has fewer events, zero-padding is applied and a boolean mask tracks real vs. padded positions
- The temporal position $\tau$ is a linearly spaced vector from 0 to 1 over `MAX_SEQ_LEN` positions

---

## 6. Game-State Attribute Labels

Used only during training to supervise the GameStateConditionedHead. Derived from raw event data.

| Attribute | Classes | Derivation |
|---|---|---|
| `action_type` | 34 | Direct event type index from EVENT_TYPE_CATEGORIES |
| `direction_zone` | 6 | Computed from end_location − location (see below) |
| `distance_zone` | 4 | Euclidean distance of action (see below) |
| `height_zone` | 3 | From `pass_height` tag: Ground=0, Low=1, High=2 |
| `pressure_flag` | 2 | From `under_pressure` tag: 0=not pressured, 1=under pressure |
| `progression_zone` | 3 | From Δx of action (see below) |

### 6.1 Direction Zone

Computed from the angle of the action vector (end − start):

| Zone | Condition |
|---|---|
| 0 | Forward-right: angle < −15° (toward right flank) |
| 1 | Forward: −15° ≤ angle ≤ 15° (straight forward) |
| 2 | Forward-left: angle > 15° (toward left flank) |
| 3 | Lateral or back-right: dx near 0, dy ≠ 0 |
| 4 | Backward: dx < −1 |
| 5 | Stationary: |dx| < 1 and |dy| < 1 |

### 6.2 Distance Zone

| Zone | Distance (yards) |
|---|---|
| 0 | 0–10 (short pass, touch) |
| 1 | 10–25 (medium pass) |
| 2 | 25–50 (long pass, cross) |
| 3 | 50+ (goal kick, very long ball) |

### 6.3 Progression Zone

Based on `Δx = end_x − start_x` (positive = toward opponent's goal):

| Zone | Δx |
|---|---|
| 0 | Δx < −5 (backward pass / move) |
| 1 | −5 ≤ Δx ≤ 5 (lateral or slight back/forward) |
| 2 | Δx > 5 (progressive pass / carry) |

---

## 7. Position Labels and Groups

### 7.1 Raw Position Labels

Taken from StatsBomb lineup data (see Section 2.1 for the 26-class list). These are the labels used in the node feature one-hot encoding.

### 7.2 Analysis Position Groups (8 classes)

For analysis, visualization, and Precision@K evaluation, positions are aggregated into 8 groups:

| Group | StatsBomb Positions Included |
|---|---|
| GK | Goalkeeper |
| CB | Center Back, Right Center Back, Left Center Back |
| FB | Right Back, Left Back, Right Wing Back, Left Wing Back |
| CDM | Right Defensive Mid, Center Defensive Mid, Left Defensive Mid |
| CM | Center Midfield, Right Center Mid, Left Center Mid, Right Mid, Left Mid |
| CAM | Left Attacking Mid, Center Attacking Mid, Right Attacking Mid |
| WF | Left Wing, Right Wing |
| ST | Striker, Left Center Forward, Right Center Forward |

### 7.3 Training Use of Position

- During **GNN training (event encoding):** Position is part of node features (0–25), optionally masked for the actor
- During **temporal training:** Position is not directly used — the model receives event embeddings that already contain position information from the GNN
- During **evaluation:** Position group labels are used for Precision@K and UMAP colouring only

---

## 8. Feature Assumptions and Limitations

| Feature | Assumption | Known Limitation |
|---|---|---|
| Pitch coordinates | StatsBomb uses a consistent 120×80 yard frame across all matches | Oval or non-standard pitches may introduce small inconsistencies |
| Freeze frame completeness | Visible players represent the true on-pitch configuration | Players partially outside camera angle are absent — may undercount far-side opponents |
| Static position labels | Each player's lineup position is their role throughout the event | Positional fluidity (inverted wingers, overlapping full-backs) is not captured at the event level |
| Event type mapping | All 33 event types are mutually exclusive and consistently applied | Some events are misclassified or absent in open-data versions vs. full licensed data |
| Score differential | 5-goal clip captures relevant range | High-scoring matches where margin > 5 are treated identically to 5-0 leads |
| Under pressure tag | Accurately reflects defensive pressure at event time | Based on referee/data provider judgment; not fully consistent across competitions |
| Normalization of minute | `minute / 90` means extra time has τ > 1 | Not a hard constraint — Time2Vec generalizes past 1.0, but coverage is thin in training data |

---

**Author:** Armen Bzdikian | **Contact:** bzdikiana11@gmail.com | **Last Updated:** April 2026
