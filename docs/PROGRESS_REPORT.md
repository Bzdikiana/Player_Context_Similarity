# Progress Report — Context-Aware Player Similarity Model

**Author:** Armen Bzdikian
**Date:** April 2026
**Version:** v4 (Sheaf NN) — latest production run

---

## What This Project Does

Football clubs traditionally scout and compare players using career statistics: goals, assists, pass completion rates, tackles. These numbers describe outputs, but they cannot distinguish *why* two players produce similar statistics, or whether a player who looks average by conventional metrics might actually be making excellent decisions that their team does not convert.

This project takes a different approach. Instead of asking "what did this player achieve?", we ask:

> **Given the same game situation — the same positions of all 22 players, the same score, the same minute — would this player make the same decision as another?**

We build a system that reads football event data, understands the spatial and situational context of each action, and learns a compact summary of each player's decision-making style. Two players whose summaries are close together in the model's space tend to respond to game situations in similar ways — regardless of where they play or what their statistics say.

---

## Version History

The project has gone through four development stages:

| Version | Core Change | Why We Made It |
|---|---|---|
| v1.0 | Basic contrastive learning on event data | Establish a working proof of concept |
| v2.0 | Graph attention network for spatial context, split edge projections | Properly model the positions of all players, not just the actor |
| v3.0 | Game-state conditioned training (GAT split model) | Force embeddings to encode decision-making, not just player identity |
| **v4.0** | **Sheaf Neural Network encoder** | Richer model of how players of different roles perceive each other |

The current report covers v3 and v4.

---

## What We Built

### The Data

We process **~700,000 on-ball events** from 8 StatsBomb competitions (2020–2024), covering approximately 2,088 matches. Each event includes the positions of all visible players at the moment of the action — not just where the ball was, but where every player was standing.

Training produces fingerprints for **2,034 players** who appeared in at least two matches with sufficient activity.

The competitions span leagues (Bundesliga, La Liga, Ligue 1, MLS) and international tournaments (World Cup 2022, Euro 2020, Euro 2024) to ensure the system learns general football patterns rather than the conventions of a single competition.

### The Pipeline

Each event is processed in four stages:

1. **Event context graph** — All visible players become nodes in a graph, connected by their spatial relationships. The graph also knows the match state (score, minute, period).

2. **Graph Neural Network** — Two different GNN architectures (GAT and Sheaf NN — described below) read the graph and produce a 128-number summary of that event's spatial context.

3. **Temporal Transformer** — A player's sequence of event summaries across a match is processed by a Transformer, which identifies which events are most characteristic of their style. The output is a single 128-number player-level summary.

4. **Projection to fingerprint** — A two-layer network compresses the summary to 64 numbers and normalizes it, placing every player on a shared sphere where proximity means similarity.

### Two Models

We developed two GNN architectures that differ in how they model player relationships:

**Model 1 — GAT (v3):** Uses graph attention — each player's representation is updated by attending to their neighbours, with more attention paid to the most spatially relevant ones. Teammate and opponent edges use separate weight paths, reflecting the fact that a nearby teammate and a nearby opponent carry different information.

**Model 2 — Sheaf NN (v4):** A more expressive model where each edge has its own learned transformation matrix, rather than all edges sharing a single weight. This allows the model to capture that a goalkeeper and a striker literally "see" the same on-pitch situation differently. Different role pairings produce different kinds of information exchange.

Both models are followed by the same Temporal Transformer and Projection Head, so comparisons between them are fair.

### Training: What the Model Learns From

Training uses three simultaneous objectives:

- **Contrastive learning:** Two sequences from the same player (from different matches) should produce similar fingerprints. Two sequences from different players should produce different fingerprints.
- **Anti-collapse regularization:** All 2,034 players should be spread across the fingerprint space, not clustered together.
- **Game-state prediction:** Given a player's fingerprint and the current match state, can we predict what kind of action they would take? If the fingerprint truly captures decision-making style, this should be possible. By the end of training, the model predicts action type (34 categories) with ~79% accuracy — about 27 times better than random guessing.

---

## What We Found

### The Model Learns

The most direct evidence that the model is working:

| Metric | Value | Why It Means Something |
|---|---|---|
| Action type prediction (34 classes) | 79.7% | Random baseline is 2.9% — the fingerprint encodes *what* a player does |
| Similarity gap (same player vs different player) | +0.094 | Fingerprints correctly place same-player sequences closer together |
| Uniformity | −3.92 | Fingerprints are spread across the space — no collapse |

The game-state accuracy rising from 59% to 79% over training is the clearest signal: the system is learning something real about how players make decisions.

### The Embedding Space Makes Sense

When all 2,034 fingerprints are projected to 2D for visualization:
- Goalkeepers form their own distinct cluster — their event patterns (goal kicks, distribution, long passing) are highly distinctive
- Outfield positions show their own clusters, with players spread within each group based on style
- Well-known players come out in expected company: Messi's nearest neighbours are creative attacking players who dribble in tight spaces and seek passes behind the defensive line

These structure patterns are not hard-coded — they emerge from the learned representation.

### Where It Works Well and Where It Struggles

**Works well:**
- Goalkeepers are clearly separated from all outfield players
- Players with distinctive styles (extreme ball-carriers, dominant defensive anchors) have tight, stable clusters
- Cross-league similarity retrieval returns sensible results for well-known players

**Known limitations:**
- Players with fewer than ~100 events have noisier fingerprints
- The model cannot distinguish a player who attempts ambitious actions from one who executes them successfully (it sees decisions, not outcomes)
- Some Premier League and Serie A players are not in the dataset — StatsBomb does not release 360 data for those competitions in open access

---

## What Comes Next

The infrastructure is in place. The main levers for improvement are:

1. **More training epochs** — the current 20-epoch runs still show improvement near the end
2. **Harder training examples** — sampling players from the same position group as "negatives" would force finer style discrimination
3. **Better data** — full tracking data (player positions every 100ms, not just at the moment of an event) would let the model see off-ball movement, the biggest blindspot
4. **Expert review** — having football analysts evaluate specific similarity results and identify failure modes would directly guide the next development cycle

For a complete roadmap of planned improvements, see [FUTURE_IMPROVEMENTS.md](FUTURE_IMPROVEMENTS.md).

---

## Documents in This Project

| Document | What It Contains |
|---|---|
| [FINAL_REPORT.md](FINAL_REPORT.md) | Full written report: methods, results, diagrams, limitations |
| [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md) | Architecture specs, layer dimensions, code references |
| [MATH_FOUNDATIONS.md](MATH_FOUNDATIONS.md) | Full mathematical derivations of all loss functions and model components |
| [FEATURE_DOCUMENTATION.md](FEATURE_DOCUMENTATION.md) | Every model input feature described dimension-by-dimension |
| [FUTURE_IMPROVEMENTS.md](FUTURE_IMPROVEMENTS.md) | Roadmap with completed items and next steps |
| [API_REFERENCE.md](API_REFERENCE.md) | Python API reference for the similarity retrieval module |

---

*Armen Bzdikian — April 2026 — bzdikiana11@gmail.com*
