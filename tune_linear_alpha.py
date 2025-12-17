"""
Grid-search the best alpha for Linear AR blending on prepared overlap datasets.

Usage:
  python tune_linear_alpha.py
  python tune_linear_alpha.py --data-root prepared_data_price_overlap --alpha-start 0.0 --alpha-end 1.0 --alpha-step 0.05
"""

from __future__ import annotations

import argparse
import json
import os
from glob import glob
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from linear_model import LinearForecaster


def _numeric_key(path: str) -> int:
    stem = os.path.splitext(os.path.basename(path))[0]
    try:
        return int(stem)
    except ValueError:
        return 0


def _extract(df: pd.DataFrame, prefix: str) -> Tuple[np.ndarray, List[str]]:
    part = df[df["label"].str.startswith(prefix)].copy()
    part["idx"] = part["label"].str.extract(r"_(\d+)").astype(int)
    part = part.sort_values("idx")
    return part["value"].to_numpy(dtype=np.float32), part["date"].tolist()


def load_split(split_dir: str):
    files = sorted(glob(os.path.join(split_dir, "*.csv")), key=_numeric_key)
    Xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    anchors: List[float] = []
    for path in files:
        df = pd.read_csv(path)
        x_vals, _ = _extract(df, "x_")
        y_vals, _ = _extract(df, "y_")
        Xs.append(x_vals)
        ys.append(y_vals)
        anchors.append(float(x_vals[-1]))
    X = np.stack(Xs).astype(np.float32)
    y = np.stack(ys).astype(np.float32)
    anchors_arr = np.asarray(anchors, dtype=np.float32)
    return X, y, anchors_arr


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    err = np.abs(y_pred - y_true)
    denom = np.maximum(np.abs(y_true), 1e-8)
    return float(np.mean(err / denom) * 100.0)


def evaluate_alpha(X: np.ndarray, y: np.ndarray, alpha: float) -> float:
    horizons = y.shape[1]
    preds = []
    for i in range(len(X)):
        preds.append(LinearForecaster.predict_trend_autoregressive(X[i], horizons, alpha=alpha))
    preds_arr = np.stack(preds, axis=0)
    return mape(y, preds_arr)


def tune_for_horizon(horizon_dir: str, alpha_grid: List[float]) -> Dict[str, float]:
    train_dir = os.path.join(horizon_dir, "train")
    val_dir = os.path.join(horizon_dir, "val")
    parts = []
    if os.path.isdir(train_dir):
        parts.append(train_dir)
    if os.path.isdir(val_dir):
        parts.append(val_dir)
    if not parts:
        raise FileNotFoundError(f"No train/val data found in {horizon_dir}")

    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    for part in parts:
        Xp, yp, _ = load_split(part)
        X_list.append(Xp)
        y_list.append(yp)
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    best_alpha = None
    best_mape = float("inf")
    for alpha in alpha_grid:
        score = evaluate_alpha(X, y, alpha)
        if score < best_mape:
            best_mape = score
            best_alpha = alpha
    return {"alpha": best_alpha, "mape": best_mape, "samples": int(len(X))}


def main():
    parser = argparse.ArgumentParser(description="Tune alpha for Linear AR (pred vs last).")
    parser.add_argument("--data-root", default="prepared_data_price_overlap", help="Root folder with horizon subfolders.")
    parser.add_argument("--alpha-start", type=float, default=0.0)
    parser.add_argument("--alpha-end", type=float, default=1.0)
    parser.add_argument("--alpha-step", type=float, default=0.05)
    parser.add_argument("--output", default="linear_ar_best_alpha.json", help="Where to save best alphas.")
    args = parser.parse_args()

    alpha_grid = np.arange(args.alpha_start, args.alpha_end + 1e-9, args.alpha_step, dtype=np.float32).tolist()
    horizons = ["week", "month", "four_months", "year"]
    results: Dict[str, Dict[str, float]] = {}

    for name in horizons:
        horizon_dir = os.path.join(args.data_root, name)
        if not os.path.isdir(horizon_dir):
            continue
        print(f"Tuning alpha for horizon={name} ...")
        res = tune_for_horizon(horizon_dir, alpha_grid)
        results[name] = res
        print(f"  best alpha={res['alpha']:.3f}, mape={res['mape']:.3f}, samples={res['samples']}")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved best alphas to {args.output}")


if __name__ == "__main__":
    main()
