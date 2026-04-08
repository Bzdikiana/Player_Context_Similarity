# API Reference
## Player Similarity Model — v3 (GAT) & v4 (Sheaf NN)

**Author:** Armen Bzdikian | **Last Updated:** April 2026

> Python API reference for the similarity retrieval module.
> For architecture and training details, see [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md).

---

## Quick Start

```python
from src.retrieval.api import SimilarityAPI

# Load versioned embeddings
api = SimilarityAPI(
    embeddings_path='outputs/run_20260402_205106_player_embeddings.pt'
)

# Find 10 most similar players
similar = api.find_similar("Lionel Messi", k=10)

# Direct comparison score
score = api.compare("Lionel Messi", "Lamine Yamal")
# Returns float in [-1, 1], higher = more similar

# Get raw 64-D embedding vector
emb = api.get_embedding("Lionel Messi")   # torch.Tensor, shape [64]
```

---

## Table of Contents

1. [SimilarityAPI](#1-similarityapi)
2. [Low-Level: CosineSimilarity](#2-low-level-cosinesimilarity)
3. [Low-Level: SimilarityIndex](#3-low-level-similarityindex)
4. [Data Schemas](#4-data-schemas)
5. [Model Classes](#5-model-classes)
6. [Training Classes](#6-training-classes)
7. [Loading Saved Runs](#7-loading-saved-runs)
8. [Examples](#8-examples)

---

## 1. SimilarityAPI

`src/retrieval/api.py`

### 1.1 Initialization

```python
class SimilarityAPI:
    def __init__(
        self,
        embeddings_path: str,
        player_index: Optional[dict] = None
    )
```

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `embeddings_path` | str | Path to `run_<TAG>_player_embeddings.pt` |
| `player_index` | dict, optional | `{player_id: player_name}` override — defaults to names stored in the embedding file |

**Loaded automatically from the embedding file:**
- `embeddings`: `torch.Tensor` of shape `[P, 64]`, L2-normalized
- `player_ids`: `List[int]`
- `player_info`: `Dict[player_id, {player_name, positions, n_events, ...}]`
- `model_type`: `str` — `"gat_split"` or `"sheaf"`
- `model_version`: `str` — `"v3split"` or `"v4sheaf"`

---

### 1.2 Methods

#### `find_similar`

```python
def find_similar(
    self,
    player_name: str,
    k: int = 10,
    exclude_same_team: bool = False,
    position_filter: Optional[str] = None,
) -> List[Dict]
```

Returns the top-K most similar players by cosine similarity.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `player_name` | str | Case-insensitive substring search on player names |
| `k` | int | Number of results to return (default: 10) |
| `exclude_same_team` | bool | Exclude players from same team as query player |
| `position_filter` | str or None | Filter results to a position group (e.g. `"ST"`, `"CM"`) |

**Returns:** `List[Dict]` — each dict contains:

| Key | Type | Description |
|---|---|---|
| `player_id` | int | StatsBomb player ID |
| `player_name` | str | Full player name |
| `similarity` | float | Cosine similarity score ∈ [−1, 1] |
| `rank` | int | Rank in retrieval list (1 = most similar) |
| `positions` | List[str] | StatsBomb position labels |
| `n_events` | int | Total events in training data |

---

#### `compare`

```python
def compare(self, player1: str, player2: str) -> float
```

Direct cosine similarity between two named players.

**Returns:** `float` ∈ [−1, 1]. Since all embeddings are L2-normalized, this equals the dot product `z1 · z2`.

---

#### `get_embedding`

```python
def get_embedding(self, player_name: str) -> torch.Tensor
```

**Returns:** `torch.Tensor` of shape `[64]`, L2-normalized.

---

#### `search_by_position`

```python
def search_by_position(
    self,
    position: str,
    k: int = 20
) -> List[Dict]
```

Returns the K players whose embeddings are most central to the given position group — ranked by mean similarity to all other players in that group.

**Position group values:** `"GK"`, `"CB"`, `"FB"`, `"CDM"`, `"CM"`, `"CAM"`, `"WF"`, `"ST"`

---

#### `get_archetype`

```python
def get_archetype(
    self,
    position: str,
    n_clusters: int = 3
) -> List[Dict]
```

Runs K-Means within the given position group and returns cluster centroids labelled by the closest actual player — useful for identifying style archetypes within a role.

---

## 2. Low-Level: CosineSimilarity

`src/retrieval/similarity.py`

```python
class CosineSimilarity:
    def __init__(self, normalize: bool = True)

    def __call__(
        self,
        query: torch.Tensor,
        keys: torch.Tensor
    ) -> torch.Tensor
```

**Parameters:**
- `normalize`: if True, L2-normalize `query` and `keys` before computing dot products (safe to set True even if already normalized)
- `query`: shape `[d]` or `[1, d]`
- `keys`: shape `[N, d]`

**Returns:** `torch.Tensor` shape `[N]` — cosine similarity of `query` against each row of `keys`.

**Example:**
```python
from src.retrieval.similarity import CosineSimilarity

sim_fn = CosineSimilarity(normalize=True)
sims = sim_fn(emb_query, embeddings_tensor)   # [P]
top5 = torch.argsort(sims, descending=True)[:5]
```

---

## 3. Low-Level: SimilarityIndex

`src/retrieval/index.py`

```python
class SimilarityIndex:
    def __init__(
        self,
        embeddings: torch.Tensor,
        player_ids: List[int],
        use_faiss: bool = False
    )

    def query(self, z: torch.Tensor, k: int = 10) -> Tuple[List[float], List[int]]
    def build(self) -> None
```

Brute-force matrix multiplication by default. Set `use_faiss=True` for approximate nearest-neighbour search at scale (requires `faiss` package).

---

## 4. Data Schemas

`src/datasets/schema_contracts.py`

### EventRecord

```python
@dataclass
class EventRecord:
    event_id: str
    match_id: str
    event_type: str
    location: Optional[Location]        # Location(x, y)
    end_location: Optional[Location]
    timestamp: float
    period: int
    actor: Optional[PlayerRef]          # PlayerRef(player_id, player_name, position, team_id)
    context: Optional[MatchContext]     # MatchContext(score_for, score_against, is_home)
    freeze_frame: List[FreezeEntry]     # FreezeEntry(location, teammate, actor)
    tags: Dict[str, Any]               # pass_height, under_pressure, etc.
```

### Constants

```python
POSITION_CATEGORIES: List[str]         # 25 StatsBomb positions + "Unknown"
EVENT_TYPE_CATEGORIES: List[str]       # 33 StatsBomb event types

POSITION_GROUPS: Dict[str, List[str]]  # 8 analysis groups -> list of raw positions
# Keys: "GK", "CB", "FB", "CDM", "CM", "CAM", "WF", "ST"
```

---

## 5. Model Classes

All model classes are in `src/models/`.

### EventGraphEncoder (v3)

```python
from src.models.encoders.event_graph_encoder import EventGraphEncoder

encoder = EventGraphEncoder(
    node_input_dim: int = 66,
    context_dim: int = 8,
    hidden_dim: int = 128,
    output_dim: int = 128,
    n_layers: int = 3,
    n_heads: int = 4,
    dropout: float = 0.1,
    pooling: str = 'attention',   # 'attention' | 'mean' | 'max'
    use_edge_features: bool = True,
    edge_feature_dim: int = 4,
)

# Forward
out = encoder(
    node_features,     # [N, 66]
    context_features,  # [B, 8]
    attention_mask,    # [B, N]
    edge_features,     # [E, 4]
    node_mask,         # [N] batch assignments
)
# out['event_embedding']: [B, 128]
```

### SheafGraphEncoder (v4)

```python
from src.models.encoders.sheaf_graph_encoder import SheafGraphEncoder

encoder = SheafGraphEncoder(
    node_input_dim: int = 66,
    context_dim: int = 8,
    hidden_dim: int = 128,
    output_dim: int = 128,
    n_layers: int = 3,
    dropout: float = 0.1,
    pooling: str = 'attention',
    edge_feature_dim: int = 4,
)
# Same forward signature as EventGraphEncoder
```

### TemporalTransformerEncoder

```python
from src.models.encoders.temporal_transformer import TemporalTransformerEncoder

encoder = TemporalTransformerEncoder(
    input_dim: int = 128,
    hidden_dim: int = 256,
    output_dim: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    dropout: float = 0.1,
    max_length: int = 256,
    pooling: str = 'hierarchical',   # 'hierarchical' | 'mean' | 'cls'
    use_time2vec: bool = True,
)

out = encoder(
    sequences,    # [B, T, 128]
    timepoints,   # [B, T]
    masks,        # [B, T]  — True for real events, False for padding
)
# out['player_embedding']: [B, 128]
```

### ProjectionHead

```python
from src.models.encoders.fusion_heads import ProjectionHead

head = ProjectionHead(
    input_dim: int = 128,
    hidden_dim: int = 128,
    output_dim: int = 64,
    n_layers: int = 2,
    normalize: bool = True,   # L2 normalize output
)

z = head(player_repr)   # [B, 128] -> [B, 64], L2-normalized
```

---

## 6. Training Classes

### MultiTaskLoss

```python
from src.training.losses import MultiTaskLoss

loss_fn = MultiTaskLoss(
    temperature: float = 0.07,
    use_uniformity_loss: bool = True,
    uniformity_weight: float = 0.1,
    use_gamestate_loss: bool = True,
    gamestate_weight: float = 0.15,
    state_dim: int = 128,
    gamestate_head_kwargs: dict = {...},   # n_action_types, n_direction, etc.
    use_action_loss: bool = False,
    use_position_loss: bool = False,
    embedding_dim: int = 64,
)

output = loss_fn(
    embeddings,          # [B, 64]
    player_ids,          # [B], used to identify positive pairs
    state_embeddings,    # [B, 128]
    gamestate_labels,    # Dict[attr_name, Tensor[B]]
)
# output keys: 'total_loss', 'contrastive_loss', 'uniformity_loss',
#              'gamestate_loss', 'gamestate_acc', '{attr}_acc'
```

### GNNHyperparameterTuner

```python
from src.training.gnn_tuning import GNNHyperparameterTuner, default_tuning_config

config = default_tuning_config(
    strategy='random',       # 'random' | 'grid'
    n_trials=20,
    max_epochs_per_trial=5,
    steps_per_epoch=50,
    metric='val_loss',
    direction='min',
)

tuner = GNNHyperparameterTuner(
    config=config,
    train_fn=my_trial_function,
    **data_kwargs,
)

results = tuner.run()
best = tuner.best_params()        # Dict[str, Any]
df = tuner.results_dataframe()    # pandas DataFrame of all trials
```

---

## 7. Loading Saved Runs

### Load embeddings

```python
import torch

data = torch.load('outputs/run_20260402_205106_player_embeddings.pt', weights_only=False)
embeddings    = data['embeddings']   # [P, 64]
player_ids    = data['player_ids']   # List[int]
player_info   = data['player_info']  # Dict[player_id, {...}]
model_type    = data['model_type']   # 'sheaf' or 'gat_split'
model_version = data['model_version']
```

### Load model weights

```python
weights = torch.load('outputs/run_20260402_205106_model_weights.pt', weights_only=False)
config  = weights['config']

temporal_encoder.load_state_dict(weights['temporal_encoder'])
projection_head.load_state_dict(weights['projection_head'])
event_encoder.load_state_dict(weights['event_encoder'])
# Optionally:
# loss_fn.gamestate_head.load_state_dict(weights['gamestate_head'])
```

### Load training history

```python
import json

with open('outputs/run_20260402_205106_training_history.json') as f:
    history = json.load(f)

# Keys: loss, contrastive_loss, uniformity_loss, gamestate_loss,
#       gamestate_acc, embedding_std, pos_sim, neg_sim,
#       per_attr_acc (dict of lists), config
```

---

## 8. Examples

### Full similarity search

```python
from src.retrieval.api import SimilarityAPI

api = SimilarityAPI('outputs/run_20260402_205106_player_embeddings.pt')

# Top 5 players similar to Messi among strikers
results = api.find_similar("Messi", k=5, position_filter="ST")

for r in results:
    print(f"{r['rank']:>2}. {r['player_name']:<30} sim={r['similarity']:.3f}")
```

### Comparing two players directly

```python
score = api.compare("Virgil van Dijk", "Ruben Dias")
print(f"Similarity: {score:.3f}")
# > 0.6 suggests strong stylistic alignment
```

### Batch similarity matrix for a squad

```python
from src.retrieval.similarity import CosineSimilarity
import torch

squad_names = ["Player A", "Player B", "Player C", ...]
squad_embs = torch.stack([api.get_embedding(n) for n in squad_names])

sim_fn = CosineSimilarity(normalize=False)   # Already normalized
sim_matrix = squad_embs @ squad_embs.t()    # [N, N]
```

### Loading and using model for re-inference

```python
import torch
from src.models.encoders.sheaf_graph_encoder import SheafGraphEncoder
from src.models.encoders.temporal_transformer import TemporalTransformerEncoder
from src.models.encoders.fusion_heads import ProjectionHead

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load weights
weights = torch.load('outputs/run_20260402_205106_model_weights.pt', weights_only=False)
config = weights['config']

event_encoder = SheafGraphEncoder(
    node_input_dim=config['node_input_dim'],
    context_dim=config['context_dim'],
    hidden_dim=config['hidden_dim'],
    output_dim=config['hidden_dim'],
    edge_feature_dim=config['edge_feature_dim'],
).to(DEVICE)
event_encoder.load_state_dict(weights['event_encoder'])
event_encoder.eval()

temporal_encoder = TemporalTransformerEncoder(
    input_dim=config['hidden_dim'],
    hidden_dim=config['hidden_dim'] * 2,
    output_dim=config['hidden_dim'],
).to(DEVICE)
temporal_encoder.load_state_dict(weights['temporal_encoder'])
temporal_encoder.eval()

projection_head = ProjectionHead(
    input_dim=config['hidden_dim'],
    output_dim=config['embedding_dim'],
    normalize=True,
).to(DEVICE)
projection_head.load_state_dict(weights['projection_head'])
projection_head.eval()
```

---

**Author:** Armen Bzdikian | **Contact:** bzdikiana11@gmail.com | **Last Updated:** April 2026
