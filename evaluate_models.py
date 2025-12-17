from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from linear_model import LinearForecaster
from lstm_model import LSTMForecaster
from ngbm_model import forecast_ngbm


@dataclass(frozen=True)
class HorizonConfig:
    name: str
    window: int
    horizon: int


def _numeric_key(path: str) -> int:
    stem = os.path.splitext(os.path.basename(path))[0]
    try:
        return int(stem)
    except ValueError:
        return 0


def _extract(df: pd.DataFrame, prefix: str) -> np.ndarray:
    part = df[df["label"].str.startswith(prefix)].copy()
    part["idx"] = part["label"].str.extract(r"_(\d+)").astype(int)
    part = part.sort_values("idx")
    return part["value"].to_numpy(dtype=np.float32)


def load_horizon_config(data_root: str, horizon_name: str) -> HorizonConfig:
    meta_path = Path(data_root) / horizon_name / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return HorizonConfig(name=horizon_name, window=int(meta["window"]), horizon=int(meta["horizon"]))


def load_split(data_root: str, horizon_name: str, split: str, max_samples: int | None) -> Tuple[np.ndarray, np.ndarray]:
    split_dir = Path(data_root) / horizon_name / split
    files = sorted(glob(str(split_dir / "*.csv")), key=_numeric_key)
    if max_samples is not None:
        files = files[:max_samples]
    if not files:
        raise FileNotFoundError(f"No samples found in {split_dir}")

    Xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for path in files:
        df = pd.read_csv(path)
        Xs.append(_extract(df, "x_"))
        ys.append(_extract(df, "y_"))
    return np.stack(Xs).astype(np.float32), np.stack(ys).astype(np.float32)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float32).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float32).ravel()
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-8)) * 100.0)
    return {"mae": mae, "mse": mse, "rmse": rmse, "mape": mape}


def load_lstm_ckpt(path: str) -> tuple[LSTMForecaster, Dict[str, float]]:
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")
    model = LSTMForecaster(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    scaler = ckpt.get("scaler", {})
    return model, scaler


@torch.no_grad()
def predict_lstm(model: LSTMForecaster, scaler: Dict[str, float], x_abs: np.ndarray) -> np.ndarray:
    anchor = float(x_abs[-1])
    x_rel = (x_abs / anchor) - 1.0
    mean_x = float(scaler.get("mean_x", 0.0))
    std_x = float(scaler.get("std_x", 1.0))
    mean_y = float(scaler.get("mean_y", 0.0))
    std_y = float(scaler.get("std_y", 1.0))
    x_norm = ((x_rel - mean_x) / std_x).astype(np.float32)
    x_t = torch.from_numpy(x_norm).unsqueeze(0).unsqueeze(-1)  # (1,T,1)
    y_norm, _ = model(x_t)
    y_norm = y_norm.cpu().numpy().astype(np.float32).ravel()
    y_rel = y_norm * std_y + mean_y
    y_abs = anchor * (1.0 + y_rel)
    return y_abs.astype(np.float32)


def parse_csv_list(value: str) -> List[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def parse_n_grid(spec: str) -> np.ndarray:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise ValueError("n-grid must be 'start,stop,steps' (e.g. -2,2,41)")
    start = float(parts[0])
    stop = float(parts[1])
    steps = int(float(parts[2]))
    return np.linspace(start, stop, steps)


def main():
    parser = argparse.ArgumentParser(description="Evaluate forecasting models on prepared datasets.")
    parser.add_argument("--data-root", default="prepared_data_price_overlap")
    parser.add_argument("--splits", default="test", help="Comma-separated: train,val,test")
    parser.add_argument("--horizons", default="week,month,four_months,year", help="Comma-separated horizon names.")
    parser.add_argument(
        "--models",
        default="linear_trend,linear_ar,ngbm,ngbm_fourier,lstm",
        help="Comma-separated: linear_trend,linear_ar,ngbm,ngbm_fourier,lstm",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap per (horizon,split) for speed.")
    parser.add_argument("--linear-ar-alpha", type=float, default=0.0)
    parser.add_argument("--ngbm-p", type=float, default=0.5)
    parser.add_argument("--ngbm-no-optimize-n", action="store_true", help="Disable n grid search (faster).")
    parser.add_argument("--ngbm-n-grid", default="-2,2,41", help="start,stop,steps (used when optimizing n).")
    parser.add_argument("--ngbm-fourier-z", type=int, default=3)
    parser.add_argument("--lstm-dir", default="models_lstm")
    parser.add_argument("--output", default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    splits = parse_csv_list(args.splits)
    horizons = parse_csv_list(args.horizons)
    models = parse_csv_list(args.models)

    optimize_n = not args.ngbm_no_optimize_n
    n_grid = parse_n_grid(args.ngbm_n_grid) if optimize_n else None

    rows = []
    for horizon_name in horizons:
        cfg = load_horizon_config(args.data_root, horizon_name)

        lstm_model = None
        lstm_scaler: Dict[str, float] | None = None
        if "lstm" in models:
            ckpt_path = Path(args.lstm_dir) / f"lstm_{horizon_name}.pt"
            if ckpt_path.exists():
                lstm_model, lstm_scaler = load_lstm_ckpt(str(ckpt_path))
            else:
                print(f"[warn] missing LSTM checkpoint: {ckpt_path} (skip)")

        for split in splits:
            X, y_true = load_split(args.data_root, horizon_name, split, args.max_samples)
            horizon = int(cfg.horizon)

            pred_by_model: Dict[str, List[np.ndarray]] = {m: [] for m in models}
            for i in range(len(X)):
                x_win = X[i]
                if "linear_trend" in models:
                    pred_by_model["linear_trend"].append(LinearForecaster.predict_trend(x_win, horizon))
                if "linear_ar" in models:
                    pred_by_model["linear_ar"].append(
                        LinearForecaster.predict_trend_autoregressive(x_win, horizon, alpha=args.linear_ar_alpha)
                    )
                if "ngbm" in models:
                    pred_by_model["ngbm"].append(
                        forecast_ngbm(
                            x_win,
                            horizon,
                            p=args.ngbm_p,
                            optimize_n=optimize_n,
                            n_grid=n_grid,
                            apply_fourier=False,
                            fourier_Z=args.ngbm_fourier_z,
                        )
                    )
                if "ngbm_fourier" in models:
                    pred_by_model["ngbm_fourier"].append(
                        forecast_ngbm(
                            x_win,
                            horizon,
                            p=args.ngbm_p,
                            optimize_n=optimize_n,
                            n_grid=n_grid,
                            apply_fourier=True,
                            fourier_Z=args.ngbm_fourier_z,
                        )
                    )
                if "lstm" in models and lstm_model is not None and lstm_scaler is not None:
                    pred_by_model["lstm"].append(predict_lstm(lstm_model, lstm_scaler, x_win))

            for model_name, preds in pred_by_model.items():
                if not preds:
                    continue
                y_pred = np.stack(preds).astype(np.float32)
                met = metrics(y_true, y_pred)
                rows.append(
                    {
                        "horizon": horizon_name,
                        "split": split,
                        "model": model_name,
                        "samples": int(len(X)),
                        "points": int(len(X) * horizon),
                        **met,
                    }
                )

    df = pd.DataFrame(rows).sort_values(["horizon", "split", "model"])
    if df.empty:
        raise SystemExit("No results (check inputs / missing splits).")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    print(df.to_string(index=False))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
