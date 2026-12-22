"""LightGBM Quantile Forecaster for Solhelm (Phase 3A, Training partition CV).

Trains separate LightGBM quantile regression heads on log1p(Y_t) for
q in {0.05, 0.50, 0.90, 0.95}, inverts predictions via expm1(.) clipped at 0,
enforces non-crossing monotonicity (q05 <= q50 <= q90 <= q95) via quantile
rearrangement at inference, and logs raw quantile crossing diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

DEFAULT_QUANTILES: tuple[float, ...] = (0.05, 0.50, 0.90, 0.95)


@dataclass(frozen=True)
class PredictionResult:
    """Inference output containing monotonic quantiles and raw crossing statistics."""

    quantiles: tuple[float, ...]
    preds: np.ndarray
    raw_preds: np.ndarray
    n_rows: int
    n_rows_crossed: int
    pct_rows_crossed: float
    pair_crossings: dict[str, int]


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Compute mean pinball (check) loss at quantile q in (0, 1)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yt - yp
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def group_kfold_splits(
    groups: Sequence[Any] | np.ndarray,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic event-grouped K-fold splits (balanced by group size, zero group leakage)."""
    g = np.asarray(groups)
    unique_groups, counts = np.unique(g, return_counts=True)
    if n_splits < 2 or n_splits > len(unique_groups):
        raise ValueError(f"n_splits={n_splits} invalid for {len(unique_groups)} unique groups")

    order = sorted(range(len(unique_groups)), key=lambda i: (-int(counts[i]), str(unique_groups[i])))
    fold_sizes = np.zeros(n_splits, dtype=np.int64)
    group_to_fold: dict[Any, int] = {}
    for idx in order:
        f = int(np.argmin(fold_sizes))
        group_to_fold[unique_groups[idx]] = f
        fold_sizes[f] += int(counts[idx])

    fold_ids = np.array([group_to_fold[val] for val in g], dtype=np.int64)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_splits):
        val_idx = np.where(fold_ids == f)[0]
        train_idx = np.where(fold_ids != f)[0]
        splits.append((train_idx, val_idx))
    return splits


def enforce_monotonic_quantiles(
    raw_preds: np.ndarray,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> PredictionResult:
    """Enforce q_1 <= q_2 <= ... <= q_K via row-wise sorting and record raw crossing counts."""
    raw = np.asarray(raw_preds, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != len(quantiles):
        raise ValueError(f"Expected shape (N, {len(quantiles)}), got {raw.shape}")

    q_tuple = tuple(float(q) for q in quantiles)
    n_rows = int(raw.shape[0])
    pair_crossings: dict[str, int] = {}
    any_cross = np.zeros(n_rows, dtype=bool)
    for j in range(len(q_tuple) - 1):
        crossed = raw[:, j] > raw[:, j + 1]
        label = f"q{int(round(q_tuple[j]*100)):02d}>q{int(round(q_tuple[j+1]*100)):02d}"
        pair_crossings[label] = int(np.sum(crossed))
        any_cross |= crossed

    n_crossed = int(np.sum(any_cross))
    pct_crossed = 100.0 * n_crossed / n_rows if n_rows > 0 else 0.0
    mono = np.sort(raw, axis=1)
    return PredictionResult(
        quantiles=q_tuple,
        preds=mono,
        raw_preds=raw,
        n_rows=n_rows,
        n_rows_crossed=n_crossed,
        pct_rows_crossed=pct_crossed,
        pair_crossings=pair_crossings,
    )


class LightGBMQuantileForecaster:
    """Multi-quantile LightGBM forecaster trained on log1p(Y_t) and inverted via expm1."""

    def __init__(
        self,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        horizon_min: int = 30,
        num_boost_round: int = 300,
        learning_rate: float = 0.05,
        num_leaves: int = 63,
        min_data_in_leaf: int = 50,
        feature_fraction: float = 0.8,
        bagging_fraction: float = 0.8,
        bagging_freq: int = 1,
        lambda_l2: float = 1.0,
        seed: int = 42,
        num_threads: int = 4,
    ) -> None:
        self.quantiles = tuple(sorted(float(q) for q in quantiles))
        self.horizon_min = int(horizon_min)
        self.num_boost_round = int(num_boost_round)
        self.learning_rate = float(learning_rate)
        self.num_leaves = int(num_leaves)
        self.min_data_in_leaf = int(min_data_in_leaf)
        self.feature_fraction = float(feature_fraction)
        self.bagging_fraction = float(bagging_fraction)
        self.bagging_freq = int(bagging_freq)
        self.lambda_l2 = float(lambda_l2)
        self.seed = int(seed)
        self.num_threads = int(num_threads)
        self.models_: dict[float, lgb.Booster] = {}
        self.feature_names_: list[str] = []

    def _base_params(self, q: float) -> dict[str, Any]:
        return {
            "objective": "quantile",
            "alpha": float(q),
            "metric": "quantile",
            "boosting_type": "gbdt",
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": self.min_data_in_leaf,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "lambda_l2": self.lambda_l2,
            "verbose": -1,
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": self.num_threads,
            "seed": self.seed,
            "feature_fraction_seed": self.seed,
            "bagging_seed": self.seed,
            "data_random_seed": self.seed,
        }

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: np.ndarray,
        feature_names: Sequence[str] | None = None,
    ) -> "LightGBMQuantileForecaster":
        if isinstance(X, pd.DataFrame):
            x_arr = X.to_numpy(dtype=np.float64)
            fnames = list(X.columns)
        else:
            x_arr = np.asarray(X, dtype=np.float64)
            fnames = list(feature_names) if feature_names is not None else [f"f{i}" for i in range(x_arr.shape[1])]

        y_arr = np.asarray(y, dtype=np.float64)
        if np.any(~np.isfinite(x_arr)) or np.any(~np.isfinite(y_arr)) or np.any(y_arr < 0.0):
            raise ValueError("Training X and y must be finite and y >= 0")

        y_log = np.log1p(y_arr)
        self.feature_names_ = fnames
        self.models_ = {}

        for q in self.quantiles:
            dtrain = lgb.Dataset(x_arr, label=y_log, feature_name=fnames, free_raw_data=False)
            booster = lgb.train(
                params=self._base_params(q),
                train_set=dtrain,
                num_boost_round=self.num_boost_round,
            )
            self.models_[q] = booster
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> PredictionResult:
        if not self.models_:
            raise RuntimeError("Forecaster must be fit before calling predict()")
        x_arr = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        raw_cols = []
        for q in self.quantiles:
            pred_log = self.models_[q].predict(x_arr)
            pred_vkm = np.maximum(np.expm1(pred_log), 0.0)
            raw_cols.append(pred_vkm)
        raw_preds = np.column_stack(raw_cols)
        return enforce_monotonic_quantiles(raw_preds, quantiles=self.quantiles)

    def feature_importances_gain(self) -> pd.Series:
        """Return normalized gain importance averaged across all fitted quantile heads."""
        if not self.models_:
            raise RuntimeError("Forecaster must be fit before querying feature importances")
        total = np.zeros(len(self.feature_names_), dtype=np.float64)
        for q in self.quantiles:
            imp = self.models_[q].feature_importance(importance_type="gain").astype(np.float64)
            s = float(np.sum(imp))
            if s > 0.0:
                total += imp / s
        total /= len(self.quantiles)
        return pd.Series(total, index=self.feature_names_, name="mean_norm_gain").sort_values(ascending=False)


def run_event_grouped_cv(
    full_df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str = "y_max_e_vkm",
    persistence_col: str = "e_mag_t",
    event_col: str = "event_id",
    n_splits: int = 5,
    horizon_min: int = 30,
    seed: int = 42,
    forecaster_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run event-grouped K-fold CV strictly on valid rows of the Training partition."""
    valid = full_df[full_df["is_valid_row"]].copy() if "is_valid_row" in full_df.columns else full_df.copy()
    X = valid[list(feature_cols)].to_numpy(dtype=np.float64)
    y = valid[target_col].to_numpy(dtype=np.float64)
    pers = valid[persistence_col].to_numpy(dtype=np.float64)
    events = valid[event_col].to_numpy()

    splits = group_kfold_splits(events, n_splits=n_splits)
    quantiles = DEFAULT_QUANTILES
    oof_preds = np.full((len(valid), len(quantiles)), np.nan, dtype=np.float64)
    oof_raw = np.full((len(valid), len(quantiles)), np.nan, dtype=np.float64)

    total_crossed = 0
    pair_crossings_total: dict[str, int] = {}
    imp_list: list[pd.Series] = []
    fold_info: list[dict[str, Any]] = []
    kw = dict(forecaster_kwargs or {})

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        tr_events = set(events[tr_idx].tolist())
        va_events = set(events[va_idx].tolist())
        assert tr_events.isdisjoint(va_events), f"Event leakage detected in fold {fold_idx}"

        model = LightGBMQuantileForecaster(
            quantiles=quantiles,
            horizon_min=horizon_min,
            seed=seed,
            **kw,
        )
        model.fit(X[tr_idx], y[tr_idx], feature_names=feature_cols)
        pred_res = model.predict(X[va_idx])
        oof_preds[va_idx] = pred_res.preds
        oof_raw[va_idx] = pred_res.raw_preds

        total_crossed += pred_res.n_rows_crossed
        for k, v in pred_res.pair_crossings.items():
            pair_crossings_total[k] = pair_crossings_total.get(k, 0) + v
        imp_list.append(model.feature_importances_gain())
        fold_info.append(
            {
                "fold": fold_idx,
                "n_train_rows": int(len(tr_idx)),
                "n_val_rows": int(len(va_idx)),
                "n_train_storms": len(tr_events),
                "n_val_storms": len(va_events),
                "val_rows_crossed": pred_res.n_rows_crossed,
            }
        )

    assert np.all(np.isfinite(oof_preds)), "Non-finite OOF predictions encountered"

    q_idx = {q: i for i, q in enumerate(quantiles)}
    high_act = y >= 1.0
    tier0_tail = y >= 2.086

    pinball: dict[str, dict[str, float]] = {}
    for q in (0.50, 0.90, 0.95):
        key = f"q{int(round(q * 100)):02d}"
        yp = oof_preds[:, q_idx[q]]
        pinball[key] = {
            "lgb_overall": pinball_loss(y, yp, q),
            "pers_overall": pinball_loss(y, pers, q),
            "lgb_ge_1.0": pinball_loss(y[high_act], yp[high_act], q),
            "pers_ge_1.0": pinball_loss(y[high_act], pers[high_act], q),
        }

    coverage: dict[str, dict[str, float]] = {}
    for q in (0.90, 0.95):
        key = f"q{int(round(q * 100)):02d}"
        yp = oof_preds[:, q_idx[q]]
        coverage[key] = {
            "lgb_overall": float(np.mean(y <= yp)),
            "pers_overall": float(np.mean(y <= pers)),
            "lgb_ge_2.086": float(np.mean(y[tier0_tail] <= yp[tier0_tail])),
            "pers_ge_2.086": float(np.mean(y[tier0_tail] <= pers[tier0_tail])),
        }

    mean_imp = pd.concat(imp_list, axis=1).mean(axis=1).sort_values(ascending=False)

    return {
        "horizon_min": horizon_min,
        "n_splits": n_splits,
        "n_rows": int(len(valid)),
        "n_storms": int(len(np.unique(events))),
        "n_high_act_ge_1.0": int(np.sum(high_act)),
        "n_tail_ge_2.086": int(np.sum(tier0_tail)),
        "raw_rows_crossed": int(total_crossed),
        "raw_pct_rows_crossed": 100.0 * total_crossed / len(valid),
        "pair_crossings": pair_crossings_total,
        "pinball": pinball,
        "coverage": coverage,
        "top_15_features": [(str(k), float(v)) for k, v in mean_imp.head(15).items()],
        "folds": fold_info,
    }
