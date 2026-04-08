# Mathematical Foundations
## Player Similarity Model — v3 (GAT) & v4 (Sheaf NN)

**Author:** Armen Bzdikian | **Last Updated:** April 2026

> This document contains full mathematical derivations for all model components.
> For motivation and high-level descriptions, see [FINAL_REPORT.md](FINAL_REPORT.md).
> For architecture specs, see [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md).

---

## Table of Contents

1. [Notation](#1-notation)
2. [Contrastive Learning — InfoNCE](#2-contrastive-learning--infonce)
3. [Uniformity Loss](#3-uniformity-loss)
4. [Game-State Conditioned Loss](#4-game-state-conditioned-loss)
5. [Graph Neural Networks — GAT (v3)](#5-graph-neural-networks--gat-v3)
6. [Sheaf Neural Network (v4)](#6-sheaf-neural-network-v4)
7. [Temporal Transformer](#7-temporal-transformer)
8. [Similarity Computation](#8-similarity-computation)

---

## 1. Notation

### 1.1 General

| Symbol | Description |
|---|---|
| $x, y$ | Pitch coordinates (yards, 0–120 × 0–80) |
| $d$ | Dimensionality |
| $\tau$ | Temperature parameter |
| $\|\cdot\|$ | Euclidean / L2 norm |
| $\odot$ | Element-wise (Hadamard) product |
| $\sigma(\cdot)$ | Activation function (ReLU or GELU as specified) |

### 1.2 Player and Event Notation

| Symbol | Description |
|---|---|
| $p_i$ | Player $i$ |
| $e_j$ | Event $j$ |
| $z_i \in \mathbb{R}^{64}$ | L2-normalized embedding for player $i$ |
| $h_v^{(l)} \in \mathbb{R}^{128}$ | Node $v$ hidden state at GNN layer $l$ |
| $c \in \mathbb{R}^{8}$ | Match context vector |
| $w_v \in \mathbb{R}^{66}$ | Node feature vector for player $v$ |
| $e_{vu} \in \mathbb{R}^{4}$ | Edge feature vector between $v$ and $u$ |

### 1.3 Graph Notation

| Symbol | Description |
|---|---|
| $G = (V, E)$ | Graph with vertices $V$, edges $E$ |
| $\mathcal{N}(v)$ | Neighbourhood of node $v$ (all other visible players) |
| $\alpha_{vu}$ | Attention weight from $v$ to $u$ |
| $F_{v \to \text{e}}$ | Restriction map from node $v$ onto edge $\text{e}$ (Sheaf NN) |
| $h_G \in \mathbb{R}^{128}$ | Graph-level pooled event embedding |

---

## 2. Contrastive Learning — InfoNCE

### 2.1 Objective

Pull embeddings of the **same player** (from different event sequences across different matches) together, while pushing embeddings of **different players** apart.

### 2.2 Symmetric InfoNCE Loss

For a batch of $N$ players, each with two views $z_i$ and $z_i^+$:

$$\mathcal{L}_{\text{InfoNCE}} = -\frac{1}{2N} \sum_{i=1}^{N} \left[ \log \frac{e^{\text{sim}(z_i, z_i^+)/\tau}}{\sum_{j=1}^{N} e^{\text{sim}(z_i, z_j)/\tau}} + \log \frac{e^{\text{sim}(z_i^+, z_i)/\tau}}{\sum_{j=1}^{N} e^{\text{sim}(z_j^+, z_i)/\tau}} \right]$$

Where:
- $\text{sim}(a, b) = a \cdot b$ (dot product; equals cosine similarity since $\|a\| = \|b\| = 1$)
- $\tau = 0.07$ (temperature)
- Numerically stabilized by subtracting the maximum logit before exponentiating

### 2.3 Temperature Effect

| $\tau$ | Effect on Gradients | Practical Consequence |
|---|---|---|
| Low (0.01–0.05) | Strong penalty on hard negatives | Risk of instability if many hard negatives in batch |
| **$\tau = 0.07$** | **Balanced (our setting)** | **Good separation without instability** |
| High (0.3–0.5) | Soft; all negatives treated nearly equally | Slow convergence, coarser separation |

### 2.4 Gradient Interpretation

The gradient of $\mathcal{L}_{\text{InfoNCE}}$ with respect to $z_i$ is:

$$\nabla_{z_i} \mathcal{L} = -\frac{1}{\tau} \left( z_i^+ - \sum_{j} p_{ij} z_j \right)$$

where $p_{ij} = \frac{e^{z_i \cdot z_j / \tau}}{\sum_k e^{z_i \cdot z_k / \tau}}$ is the softmax distribution over the batch.

The term $\sum_j p_{ij} z_j$ is a weighted centroid of all batch embeddings weighted by current similarity. The gradient pushes $z_i$ away from this centroid and toward $z_i^+$, with **harder negatives (higher $p_{ij}$) receiving larger gradient contributions** — automatically focusing learning on confusable player pairs.

---

## 3. Uniformity Loss

### 3.1 Purpose

Prevents **embedding collapse** — the failure mode where all embeddings converge to the same point (or low-dimensional subspace), making similarity scores meaningless.

### 3.2 Formula

For a set of $N$ L2-normalized embeddings $\{z_i\}$ on the unit hypersphere:

$$\mathcal{L}_{\text{uniformity}} = \log \frac{1}{N(N-1)} \sum_{i \neq j} e^{-t \|z_i - z_j\|^2}$$

With $t = 2.0$.

### 3.3 Simplification for Unit Vectors

Since $\|z_i\|_2 = 1$:

$$\|z_i - z_j\|^2 = \|z_i\|^2 - 2 z_i \cdot z_j + \|z_j\|^2 = 2 - 2(z_i \cdot z_j)$$

Therefore:

$$\mathcal{L}_{\text{uniformity}} = \log \frac{1}{N(N-1)} \sum_{i \neq j} e^{-2t(1 - z_i \cdot z_j)}$$

### 3.4 Interpretation Table

| $\mathcal{L}_u$ Value | Interpretation |
|---|---|
| Close to 0 | Collapsed: all embeddings near identical |
| −1.0 to −2.0 | Moderate spread |
| **−2.5 to −4.0** | **Healthy: well-distributed (our value: −3.92)** |
| Below −5.0 | Highly spread; may be overly uniform |

### 3.5 Relationship to Entropy

The uniformity loss is a Monte Carlo approximation of the negative log of the average pairwise Gaussian kernel:

$$\mathcal{L}_u \approx \log \mathbb{E}_{z_i, z_j \sim p} \left[ e^{-t\|z_i - z_j\|^2} \right]$$

Minimizing $\mathcal{L}_u$ maximizes this expectation, which corresponds to maximizing the entropy of the embedding distribution over the hypersphere — uniform distribution is the maximum-entropy measure.

---

## 4. Game-State Conditioned Loss

### 4.1 Purpose

Force the embedding $z_p$ to encode **decision-making patterns**, not just player identity. If $z_p$ captures style, it should be possible to condition on $z_p$ and a game state to predict what the player would do.

### 4.2 FiLM Modulation

Given player embedding $z_p \in \mathbb{R}^{64}$ and match-state encoding $h_s \in \mathbb{R}^{128}$:

$$\gamma = \tanh(W_\gamma z_p + b_\gamma), \qquad \beta = W_\beta z_p + b_\beta$$

$$\tilde{h} = (1 + \gamma) \odot h_s + \beta$$

**Initialization:** $W_\gamma$, $W_\beta$ are initialized to near-zero. At training start, $\gamma \approx 0$, $\beta \approx 0$, and $\tilde{h} \approx h_s$. This means the auxiliary task does not destabilize early contrastive training.

### 4.3 Per-Attribute Classification

The modulated representation $\tilde{h}$ feeds into 6 independent linear classifiers:

$$\hat{y}_a = \text{softmax}(W_a \tilde{h} + b_a) \qquad \forall \, a \in \{\text{action\_type, direction\_zone, distance\_zone, height\_zone, pressure\_flag, progression\_zone}\}$$

### 4.4 Focal Loss

Each attribute head is trained with Focal Loss, which addresses class imbalance:

$$\text{FL}(p_t) = -(1 - p_t)^\gamma \log(p_t)$$

With $\gamma = 2.0$ and label smoothing $\epsilon = 0.1$ applied to form soft targets:

$$\tilde{y}_c = \begin{cases} 1 - \epsilon & \text{if } c = y \\ \epsilon / (C-1) & \text{otherwise} \end{cases}$$

The factor $(1 - p_t)^2$ downweights easy examples (common pass actions with high predicted probability) and focuses the gradient on hard/rare ones (shots, headers, duels) — critical given that passes constitute ~38% of all events.

### 4.5 Combined Game-State Loss

$$\mathcal{L}_{\text{game-state}} = \frac{1}{6} \sum_{a} \text{FL}(\hat{y}_a, y_a)$$

Mean over all 6 attribute heads.

### 4.6 Total Training Loss

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{InfoNCE}} + 0.1 \cdot \mathcal{L}_{\text{uniformity}} + 0.15 \cdot \mathcal{L}_{\text{game-state}}$$

---

## 5. Graph Neural Networks — GAT (v3)

### 5.1 Edge-Aware Multi-Head Attention

For node $v$ at layer $l$, with 4 attention heads concatenated:

$$h_v^{(l+1)} = \Big\|_{k=1}^{4} \sigma\left(\sum_{u \in \mathcal{N}(v)} \alpha_{vu}^{(k)} W^{(k)} h_u^{(l)}\right)$$

Attention coefficients for head $k$:

$$e_{vu}^{(k)} = \text{LeakyReLU}\left(a^{(k)T} \left[W^{(k)} h_v^{(l)} \, \| \, W^{(k)} h_u^{(l)} \, \| \, W_e e_{vu}\right]\right)$$

$$\alpha_{vu}^{(k)} = \frac{\exp(e_{vu}^{(k)})}{\sum_{w \in \mathcal{N}(v)} \exp(e_{vw}^{(k)})}$$

The edge feature projection $W_e e_{vu}$ is the key difference from standard GAT — the spatial relationship between $v$ and $u$ directly enters the attention logit.

### 5.2 Split Edge Projections (v3 Innovation)

The edge weight matrix $W_e$ is split:

$$W_e = \begin{cases} W_e^{\text{tm}} & \text{if } u \text{ and } v \text{ are on the same team} \\ W_e^{\text{op}} & \text{if } u \text{ and } v \text{ are on different teams} \end{cases}$$

This allows the model to learn asymmetric representations: the information flowing across a teammate edge is parametrically different from that flowing across an opponent edge.

### 5.3 FiLM Conditioning (per layer)

After each GAT layer, all node representations are modulated by the global context vector:

$$\gamma^{(l)}, \beta^{(l)} = \text{MLP}^{(l)}(c), \qquad c \in \mathbb{R}^8$$

$$\tilde{h}_v^{(l)} = (1 + \gamma^{(l)}) \odot h_v^{(l)} + \beta^{(l)}$$

Each layer has its own MLP with independent weights. This allows match context to influence how attention patterns form at different depths of the network.

### 5.4 Graph-Level Attention Pooling

After $L=3$ GAT layers, pool all $N$ node representations to one event embedding:

$$a_v = \text{softmax}_V\left(\text{MLP}(h_v^{(L)})\right)$$

$$h_G = \sum_{v \in V} a_v \cdot h_v^{(L)} \in \mathbb{R}^{128}$$

The actor node (player with the ball) typically receives high attention weight, but the pooling is learned rather than hand-crafted.

---

## 6. Sheaf Neural Network (v4)

### 6.1 Cellular Sheaves on Graphs

A **cellular sheaf** on graph $G = (V, E)$ assigns to each node $v$ a vector space (the **stalk** $\mathcal{F}_v = \mathbb{R}^d$) and to each directed edge $(v \to e)$ a **restriction map** $F_{v \to e} : \mathcal{F}_v \to \mathcal{F}_e$, where $\mathcal{F}_e$ is the edge stalk.

For edge $e = (u, v)$, the **coboundary** $\delta: \prod_v \mathcal{F}_v \to \prod_e \mathcal{F}_e$ is:

$$(\delta h)_e = F_{v \to e} h_v - F_{u \to e} h_u$$

The **sheaf Laplacian** is $\Delta = \delta^T \delta$, and its action on node signals is:

$$(\Delta h)_v = \sum_{e \ni v} F_{v \to e}^T (F_{v \to e} h_v - F_{u \to e} h_u)$$

This generalizes the graph Laplacian (where $F_{v \to e} = \pm I$ for all edges) to allow different transformations per edge — the "disagreement" is measured in a space that depends on who is communicating.

### 6.2 Sheaf Diffusion Layer

A Sheaf Neural Network applies an approximation of heat diffusion on the sheaf:

$$h^{(l+1)} = h^{(l)} - \alpha \Delta^{(l)} h^{(l)}$$

Where $\Delta^{(l)}$ is the sheaf Laplacian constructed from **learned restriction maps** at layer $l$, and $\alpha$ is a step-size hyperparameter.

Expanded per node:

$$h_v^{(l+1)} = h_v^{(l)} - \alpha \sum_{u \in \mathcal{N}(v)} F_{v \to e}^{(l)T} \left( F_{v \to e}^{(l)} h_v^{(l)} - F_{u \to e}^{(l)} h_u^{(l)} \right)$$

Nodes are "pulled" toward consistency with their neighbours, but consistency is interpreted differently for each edge because $F_{v \to e}$ and $F_{u \to e}$ differ.

### 6.3 Node-Conditioned Restriction Maps

In our implementation, restriction maps are parametrized as lightweight MLPs conditioned on both endpoint roles:

$$F_{v \to e} = \text{MLP}_{\text{role}}\left( [\text{role}(v) \, \| \, \text{role}(u)] \right)$$

where $\text{role}(v) \in \{0, 1\}^3$ encodes (is\_actor, is\_teammate, is\_opponent). The role concatenation has dimension 6, so the MLP maps $\mathbb{R}^6 \to \mathbb{R}^{d \times d}$.

This means:
- An actor-to-teammate edge produces a different $F$ than an actor-to-opponent edge
- A defender-to-defender edge produces a different $F$ than a goalkeeper-to-defender edge
- All roles of the form (non-actor teammate) sharing the same role concat produce the same F within a layer

### 6.4 Team-Split Paths

By analogy with the GAT split variant, sheaf diffusion is computed in two separate paths:

$$h_v^{(l+1)} = h_v^{(l)} - \alpha_{\text{tm}} \cdot \text{SheafDiff}_{\text{tm}}(h^{(l)}) - \alpha_{\text{op}} \cdot \text{SheafDiff}_{\text{op}}(h^{(l)})$$

Where $\text{SheafDiff}_{\text{tm}}$ operates only over teammate edges and $\text{SheafDiff}_{\text{op}}$ only over opponent edges. Independent $\alpha$ values allow the model to weight teammate vs. opponent information flow differently.

### 6.5 FiLM Conditioning and Pooling

Identical to GAT v3:

$$\tilde{h}_v^{(l)} = (1 + \gamma^{(l)}) \odot h_v^{(l+1)} + \beta^{(l)}, \qquad \text{where } \gamma^{(l)}, \beta^{(l)} = \text{MLP}^{(l)}(c)$$

Graph-level pooling: same attention-weighted pooling as GAT v3.

### 6.6 Comparison: GAT vs Sheaf Laplacian

| Property | GAT | Sheaf NN |
|---|---|---|
| Information gate | Scalar attention $\alpha_{vu} \in \mathbb{R}$ | Matrix restriction map $F_{v \to e} \in \mathbb{R}^{d \times d}$ |
| Direction of flow | One-directional (neighbour → centre) | Symmetric disagreement minimization |
| Parameter budget | $Ld^2K$ (K heads) | $L \cdot |R| \cdot d^2$ (R = distinct role pairs) |
| Expressive power | Can approximate any equivariant function on graphs | Strictly more expressive via topological sheaf structure |
| Spectral interpretation | No direct spectral link | Sheaf Laplacian has well-studied spectral properties |

---

## 7. Temporal Transformer

### 7.1 Input Projection

$$h_{\text{in}} = \text{Linear}(128, 256) \circ w + t2v(\tau)$$

where $w$ is the event embedding from the GNN and $t2v(\tau)$ is the Time2Vec encoding at position $\tau$.

### 7.2 Time2Vec

For normalized position $\tau \in [0, 1]$ (position in sequence divided by sequence length):

$$t2v(\tau)[i] = \begin{cases} \omega_i \tau + \phi_i & \text{if } i = 0 \\ \sin(\omega_i \tau + \phi_i) & \text{if } i > 0 \end{cases}$$

All $\omega_i, \phi_i$ are learnable. The linear component captures monotone time trends; the sinusoidal components capture periodic patterns (match half, end-of-game pressure).

### 7.3 Transformer Encoder Layer

Standard pre-norm formulation:

$$\tilde{h} = h + \text{MHA}(\text{LN}(h))$$
$$h' = \tilde{h} + \text{FFN}(\text{LN}(\tilde{h}))$$

Multi-Head Attention:

$$\text{MHA}(H) = \Big\|_{k=1}^{4} \text{Attention}(H W_Q^k, H W_K^k, H W_V^k) \cdot W_O^k$$

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

FFN: $\text{Linear}(256, 1024) \to \text{GELU} \to \text{Linear}(1024, 256)$.

### 7.4 Hierarchical Pooling

Let the input sequence have length $T$ (up to 128). Divide into $S = 8$ segments:

**Step 1 — within-segment pooling:**

$$s_k = \sum_{t \in \text{seg}_k} a_t h_t, \qquad a_t = \text{softmax}\left(\text{Linear}(h_t)\right)$$

**Step 2 — segment-level Transformer:**

$$[s_1', \ldots, s_S'] = \text{Transformer}([s_1, \ldots, s_S])$$

**Step 3 — final pooling:**

$$r = \sum_{k=1}^{S} b_k s_k', \qquad b_k = \text{softmax}\left(\text{Linear}(s_k')\right)$$

**Step 4 — output projection:**

$$h_{\text{player}} = \text{LN}\left(\text{Linear}(256, 128)(r)\right) \in \mathbb{R}^{128}$$

This two-stage pooling makes the representation invariant to the exact temporal ordering within a segment while being sensitive to how a player's behaviour changes across the match.

---

## 8. Similarity Computation

### 8.1 L2 Normalization

After the projection head:

$$z_i = \frac{h_{\text{proj},i}}{\|h_{\text{proj},i}\|_2}$$

All embeddings lie on the unit hypersphere $S^{63} \subset \mathbb{R}^{64}$.

### 8.2 Cosine Similarity on Unit Sphere

$$\text{sim}(z_a, z_b) = \frac{z_a \cdot z_b}{\|z_a\| \|z_b\|} = z_a \cdot z_b$$

Top-K nearest-neighbour retrieval is a simple matrix multiply:

$$\text{sims} = Z \cdot z_q \in \mathbb{R}^P \qquad (Z \in \mathbb{R}^{P \times 64}, z_q \in \mathbb{R}^{64})$$

### 8.3 Similarity Gap

$$\text{Gap} = \mathbb{E}_i\left[\text{sim}(z_i, z_i^+)\right] - \mathbb{E}_{i \neq j}\left[\text{sim}(z_i, z_j)\right]$$

A positive gap confirms the model separates same-player from different-player embeddings on average. Current value: **+0.094**.

### 8.4 Interpretation Scale

| Cosine Similarity | Interpretation |
|---|---|
| > 0.80 | Nearly indistinguishable playing style |
| 0.60 – 0.80 | Strong similarity — direct style clones |
| 0.40 – 0.60 | Related style — same position archetype |
| 0.20 – 0.40 | Weak similarity — some shared tendencies |
| < 0.20 | Distinct playing styles |

These thresholds are approximate and depend on the position group — goalkeepers cluster more tightly than central midfielders.

---

**Author:** Armen Bzdikian | **Contact:** bzdikiana11@gmail.com | **Last Updated:** April 2026
