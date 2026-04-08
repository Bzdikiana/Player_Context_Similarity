"""
Hyperparameter Tuning for GNN Player-Similarity Model

Provides a modular, configurable tuning component that integrates with the
existing player_similarity_training pipeline.  Reuses pre-built event
embeddings and metadata so that data loading / extraction is never repeated.

Supports:
  - Grid search, random search, and Bayesian (Optuna) backends
  - YAML / JSON / dict configuration of search spaces
  - Early stopping per trial via patience on validation metric
  - Best-parameter export for seamless hand-off to the main training loop
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import yaml


# ---------------------------------------------------------------------------
# Search-space specification
# ---------------------------------------------------------------------------

@dataclass
class HParamSpec:
    """Single hyper-parameter search axis."""

    name: str
    # One of: "categorical", "float", "int", "log_float", "log_int"
    param_type: str
    low: Optional[float] = None
    high: Optional[float] = None
    choices: Optional[list] = None
    # Only used by grid search
    n_grid: int = 5

    def sample(self, rng: random.Random) -> Any:
        if self.param_type == "categorical":
            return rng.choice(self.choices)
        if self.param_type == "float":
            return rng.uniform(self.low, self.high)
        if self.param_type == "int":
            return rng.randint(int(self.low), int(self.high))
        if self.param_type == "log_float":
            return math.exp(rng.uniform(math.log(self.low), math.log(self.high)))
        if self.param_type == "log_int":
            return int(round(math.exp(rng.uniform(math.log(self.low), math.log(self.high)))))
        raise ValueError(f"Unknown param_type: {self.param_type}")

    def grid_values(self) -> list:
        if self.param_type == "categorical":
            return list(self.choices)
        if self.param_type == "float":
            return [self.low + i * (self.high - self.low) / max(self.n_grid - 1, 1) for i in range(self.n_grid)]
        if self.param_type == "int":
            vals = sorted({int(round(v)) for v in np.linspace(self.low, self.high, self.n_grid)})
            return vals
        if self.param_type == "log_float":
            return [math.exp(v) for v in np.linspace(math.log(self.low), math.log(self.high), self.n_grid)]
        if self.param_type == "log_int":
            return sorted({int(round(math.exp(v))) for v in np.linspace(math.log(self.low), math.log(self.high), self.n_grid)})
        raise ValueError(f"Unknown param_type: {self.param_type}")


# ---------------------------------------------------------------------------
# Tuning configuration
# ---------------------------------------------------------------------------

@dataclass
class TuningConfig:
    """Full tuning configuration."""

    # Search strategy: "grid", "random", "bayesian"
    strategy: str = "random"

    # Budget
    n_trials: int = 20
    max_epochs_per_trial: int = 5
    steps_per_epoch: int = 100

    # Early stopping *within* each trial
    patience: int = 3
    min_delta: float = 1e-4

    # Metric to optimise ("val_loss", "contrastive_loss", "sim_gap", "action_accuracy")
    metric: str = "val_loss"
    # "min" if lower is better, "max" if higher is better
    direction: str = "min"

    # Reproducibility
    seed: int = 42

    # Persistence
    results_dir: str = "tuning_results"

    # Search space (list of HParamSpec or raw dicts)
    search_space: List[Union[HParamSpec, Dict[str, Any]]] = field(default_factory=list)

    # -------------------------------------------------------------------
    # Serialisation helpers
    # -------------------------------------------------------------------
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "TuningConfig":
        with open(path, "r") as f:
            raw = yaml.safe_load(f)
        return cls._from_dict(raw)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "TuningConfig":
        with open(path, "r") as f:
            raw = json.load(f)
        return cls._from_dict(raw)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TuningConfig":
        return cls._from_dict(d)

    @classmethod
    def _from_dict(cls, d: Dict[str, Any]) -> "TuningConfig":
        space_raw = d.pop("search_space", [])
        space = [
            HParamSpec(**s) if isinstance(s, dict) else s
            for s in space_raw
        ]
        return cls(search_space=space, **d)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "strategy": self.strategy,
            "n_trials": self.n_trials,
            "max_epochs_per_trial": self.max_epochs_per_trial,
            "steps_per_epoch": self.steps_per_epoch,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "metric": self.metric,
            "direction": self.direction,
            "seed": self.seed,
            "results_dir": self.results_dir,
            "search_space": [
                {"name": s.name, "param_type": s.param_type,
                 "low": s.low, "high": s.high,
                 "choices": s.choices, "n_grid": s.n_grid}
                for s in self.search_space
            ],
        }
        return d


# ---------------------------------------------------------------------------
# Trial result
# ---------------------------------------------------------------------------

@dataclass
class TrialResult:
    trial_id: int
    params: Dict[str, Any]
    best_metric: float
    epoch_metrics: List[Dict[str, float]]
    wall_time: float
    stopped_early: bool = False


# ---------------------------------------------------------------------------
# Candidate generators
# ---------------------------------------------------------------------------

def _generate_grid(space: List[HParamSpec]) -> List[Dict[str, Any]]:
    names = [s.name for s in space]
    grids = [s.grid_values() for s in space]
    return [dict(zip(names, combo)) for combo in itertools.product(*grids)]


def _generate_random(space: List[HParamSpec], n: int, rng: random.Random) -> List[Dict[str, Any]]:
    return [{s.name: s.sample(rng) for s in space} for _ in range(n)]


# ---------------------------------------------------------------------------
# Core tuner
# ---------------------------------------------------------------------------

class GNNHyperparameterTuner:
    """
    Orchestrates hyperparameter search for the GNN player-similarity model.

    The *train_fn* callback is the single integration point: it receives a
    parameter dict and pre-loaded data references, runs a short training
    loop, and returns per-epoch metric dicts.  This keeps the tuner agnostic
    to model construction details while letting the notebook / script control
    exactly how models are built and trained.

    Parameters
    ----------
    config : TuningConfig
        Search strategy, budget, metric, search space, etc.
    train_fn : callable
        ``(params: dict, **shared_data) -> list[dict[str, float]]``
        Must return a list of per-epoch metric dicts.  Each dict should
        contain the key specified by ``config.metric``.
    shared_data : dict
        Keyword arguments forwarded to *train_fn* on every trial (e.g.
        event_embeddings, event_metadata, valid_players …).
    """

    def __init__(
        self,
        config: TuningConfig,
        train_fn: Callable[..., List[Dict[str, float]]],
        **shared_data: Any,
    ):
        self.config = config
        self.train_fn = train_fn
        self.shared_data = shared_data

        self.rng = random.Random(config.seed)
        self.results: List[TrialResult] = []
        self._results_dir = Path(config.results_dir)
        self._results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> List[TrialResult]:
        """Execute the full tuning sweep and return all trial results."""
        if self.config.strategy == "bayesian":
            # _generate_bayesian runs trials inline via ask/tell loop
            self._bayesian_already_run = False
            _ = self._generate_candidates()
            if self._bayesian_already_run:
                self._save_results()
                self._print_summary()
                return self.results

        candidates = self._generate_candidates()
        total = len(candidates)

        print(f"\n{'='*70}")
        print(f"  GNN Hyperparameter Tuning — {self.config.strategy} search")
        print(f"  Trials: {total} | Epochs/trial: {self.config.max_epochs_per_trial} "
              f"| Steps/epoch: {self.config.steps_per_epoch}")
        print(f"  Metric: {self.config.metric} ({self.config.direction})")
        print(f"{'='*70}\n")

        for idx, params in enumerate(candidates):
            trial_id = idx + 1
            print(f"[Trial {trial_id}/{total}] {params}")

            start = time.time()
            epoch_metrics, stopped_early = self._run_single_trial(params)
            wall = time.time() - start

            best = self._pick_best_metric(epoch_metrics)
            result = TrialResult(
                trial_id=trial_id,
                params=params,
                best_metric=best,
                epoch_metrics=epoch_metrics,
                wall_time=wall,
                stopped_early=stopped_early,
            )
            self.results.append(result)

            tag = " (early-stopped)" if stopped_early else ""
            print(f"  -> {self.config.metric}={best:.5f}  ({wall:.1f}s){tag}\n")

        self._save_results()
        self._print_summary()
        return self.results

    def best_params(self) -> Dict[str, Any]:
        """Return parameters of the best trial so far."""
        if not self.results:
            raise RuntimeError("No trials have been run yet.")
        if self.config.direction == "min":
            best = min(self.results, key=lambda r: r.best_metric)
        else:
            best = max(self.results, key=lambda r: r.best_metric)
        return best.params

    def best_result(self) -> TrialResult:
        """Return the full TrialResult for the best trial."""
        if not self.results:
            raise RuntimeError("No trials have been run yet.")
        if self.config.direction == "min":
            return min(self.results, key=lambda r: r.best_metric)
        return max(self.results, key=lambda r: r.best_metric)

    def results_dataframe(self):
        """If pandas is available, return a tidy DataFrame of all trials."""
        import pandas as pd
        rows = []
        for r in self.results:
            row = {"trial_id": r.trial_id, "best_metric": r.best_metric,
                   "wall_time": r.wall_time, "stopped_early": r.stopped_early}
            row.update(r.params)
            rows.append(row)
        return pd.DataFrame(rows).sort_values(
            "best_metric", ascending=(self.config.direction == "min"),
        ).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _generate_candidates(self) -> List[Dict[str, Any]]:
        space = self.config.search_space
        if self.config.strategy == "grid":
            return _generate_grid(space)
        if self.config.strategy == "random":
            return _generate_random(space, self.config.n_trials, self.rng)
        if self.config.strategy == "bayesian":
            return self._generate_bayesian(space)
        raise ValueError(f"Unknown strategy: {self.config.strategy}")

    def _generate_bayesian(self, space: List[HParamSpec]) -> List[Dict[str, Any]]:
        """Bayesian optimisation via Optuna (optional dependency)."""
        try:
            import optuna
        except ImportError:
            print("WARNING: optuna not installed — falling back to random search. "
                  "Install with: pip install optuna")
            return _generate_random(space, self.config.n_trials, self.rng)

        # Build an Optuna study; each suggest call adds a trial.
        direction = "minimize" if self.config.direction == "min" else "maximize"
        study = optuna.create_study(direction=direction)

        candidates: List[Dict[str, Any]] = []
        for _ in range(self.config.n_trials):
            trial = study.ask()
            params: Dict[str, Any] = {}
            for s in space:
                if s.param_type == "categorical":
                    params[s.name] = trial.suggest_categorical(s.name, s.choices)
                elif s.param_type == "float":
                    params[s.name] = trial.suggest_float(s.name, s.low, s.high)
                elif s.param_type == "int":
                    params[s.name] = trial.suggest_int(s.name, int(s.low), int(s.high))
                elif s.param_type == "log_float":
                    params[s.name] = trial.suggest_float(s.name, s.low, s.high, log=True)
                elif s.param_type == "log_int":
                    params[s.name] = trial.suggest_int(s.name, int(s.low), int(s.high), log=True)
            candidates.append(params)

            # Run the trial inline so Optuna can update its surrogate
            epoch_metrics, _ = self._run_single_trial(params)
            metric_val = self._pick_best_metric(epoch_metrics)
            study.tell(trial, metric_val)

        # For Bayesian, trials are already executed inside the loop above.
        # Mark via a sentinel so run() skips re-execution.
        self._bayesian_already_run = True
        return candidates

    def _run_single_trial(
        self,
        params: Dict[str, Any],
    ) -> Tuple[List[Dict[str, float]], bool]:
        """Run one trial: call train_fn with params, apply early stopping."""
        epoch_metrics: List[Dict[str, float]] = self.train_fn(
            params,
            max_epochs=self.config.max_epochs_per_trial,
            steps_per_epoch=self.config.steps_per_epoch,
            **self.shared_data,
        )

        # Apply per-trial early-stopping retroactively
        metric_key = self.config.metric
        is_min = self.config.direction == "min"
        best_val = float("inf") if is_min else float("-inf")
        wait = 0
        stopped_early = False
        trimmed: List[Dict[str, float]] = []

        for m in epoch_metrics:
            val = m.get(metric_key, float("inf") if is_min else float("-inf"))
            improved = (val < best_val - self.config.min_delta) if is_min else (val > best_val + self.config.min_delta)
            if improved:
                best_val = val
                wait = 0
            else:
                wait += 1
            trimmed.append(m)
            if wait >= self.config.patience:
                stopped_early = True
                break

        return trimmed, stopped_early

    def _pick_best_metric(self, epoch_metrics: List[Dict[str, float]]) -> float:
        key = self.config.metric
        vals = [m[key] for m in epoch_metrics if key in m]
        if not vals:
            return float("inf") if self.config.direction == "min" else float("-inf")
        return min(vals) if self.config.direction == "min" else max(vals)

    def _save_results(self):
        out = []
        for r in self.results:
            out.append({
                "trial_id": r.trial_id,
                "params": r.params,
                "best_metric": r.best_metric,
                "wall_time": r.wall_time,
                "stopped_early": r.stopped_early,
                "epoch_metrics": r.epoch_metrics,
            })
        path = self._results_dir / "tuning_results.json"
        with open(path, "w") as f:
            json.dump(out, f, indent=2, default=str)
        print(f"Results saved to {path}")

    def _print_summary(self):
        best = self.best_result()
        print(f"\n{'='*70}")
        print("  TUNING COMPLETE")
        print(f"{'='*70}")
        print(f"  Best trial:  #{best.trial_id}")
        print(f"  Best {self.config.metric}: {best.best_metric:.5f}")
        print(f"  Parameters:")
        for k, v in best.params.items():
            print(f"    {k}: {v}")
        print(f"{'='*70}\n")


# ---------------------------------------------------------------------------
# Convenience: default search space
# ---------------------------------------------------------------------------

def default_search_space() -> List[HParamSpec]:
    """Sensible default search space for the GNN player-similarity model."""
    return [
        HParamSpec(name="learning_rate",      param_type="log_float", low=1e-5, high=1e-3),
        HParamSpec(name="temperature",        param_type="float",     low=0.03, high=0.20),
        HParamSpec(name="batch_size",         param_type="categorical", choices=[16, 32, 64]),
        HParamSpec(name="uniformity_weight",  param_type="float",     low=0.0,  high=0.5),
        HParamSpec(name="gamestate_loss_weight", param_type="float", low=0.0, high=0.3),
        HParamSpec(name="dropout",            param_type="float",     low=0.0,  high=0.3),
        HParamSpec(name="n_temporal_layers",  param_type="int",       low=1,    high=4),
        HParamSpec(name="n_heads",            param_type="categorical", choices=[2, 4, 8]),
        HParamSpec(name="gradient_clip",      param_type="float",     low=0.5,  high=2.0),
        HParamSpec(name="weight_decay",       param_type="log_float", low=1e-6, high=1e-2),
    ]


def default_tuning_config(**overrides) -> TuningConfig:
    """Return a ready-to-use TuningConfig with sensible defaults."""
    defaults = {
        "strategy": "random",
        "n_trials": 20,
        "max_epochs_per_trial": 3,
        "steps_per_epoch": 50,
        "patience": 2,
        "metric": "val_loss",
        "direction": "min",
        "seed": 42,
        "results_dir": "tuning_results",
    }
    defaults.update(overrides)
    space = defaults.pop("search_space", None) or default_search_space()
    return TuningConfig(search_space=space, **defaults)
