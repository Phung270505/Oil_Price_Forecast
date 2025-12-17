from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from lstm_model import LSTMForecaster


@dataclass(frozen=True)
class HorizonConfig:
    name: str
    window: int
    horizon: int


@dataclass(frozen=True)
class StandardScaler:
    mean_x: float
    std_x: float
    mean_y: float
    std_y: float

    @staticmethod
    def fit(x_rel: np.ndarray, y_rel: np.ndarray) -> "StandardScaler":
        mean_x = float(np.mean(x_rel))
        std_x = float(np.std(x_rel) + 1e-8)
        mean_y = float(np.mean(y_rel))
        std_y = float(np.std(y_rel) + 1e-8)
        return StandardScaler(mean_x, std_x, mean_y, std_y)

    def norm_x(self, x_rel: np.ndarray) -> np.ndarray:
        return (x_rel - self.mean_x) / self.std_x

    def norm_y(self, y_rel: np.ndarray) -> np.ndarray:
        return (y_rel - self.mean_y) / self.std_y

    def denorm_y(self, y_norm: np.ndarray) -> np.ndarray:
        return y_norm * self.std_y + self.mean_y


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _numeric_key(path: str) -> int:
    stem = os.path.splitext(os.path.basename(path))[0]
    try:
        return int(stem)
    except ValueError:
        return 0


def _extract_series(df: pd.DataFrame, prefix: str) -> np.ndarray:
    part = df[df["label"].str.startswith(prefix)].copy()
    part["idx"] = part["label"].str.extract(r"_(\d+)").astype(int)
    part = part.sort_values("idx")
    return part["value"].to_numpy(dtype=np.float32)


def load_horizon_config(data_root: str, horizon_name: str) -> HorizonConfig:
    meta_path = Path(data_root) / horizon_name / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return HorizonConfig(
        name=horizon_name,
        window=int(meta["window"]),
        horizon=int(meta["horizon"]),
    )


def load_split(data_root: str, cfg: HorizonConfig, split: str) -> Tuple[np.ndarray, np.ndarray]:
    split_dir = Path(data_root) / cfg.name / split
    files = sorted(glob(str(split_dir / "*.csv")), key=_numeric_key)
    if not files:
        raise FileNotFoundError(f"No samples found in {split_dir}")
    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    for path in files:
        df = pd.read_csv(path)
        x_vals = _extract_series(df, "x_")
        y_vals = _extract_series(df, "y_")
        if len(x_vals) != cfg.window:
            raise ValueError(f"{path} expected window={cfg.window} got={len(x_vals)}")
        if len(y_vals) != cfg.horizon:
            raise ValueError(f"{path} expected horizon={cfg.horizon} got={len(y_vals)}")
        X_list.append(x_vals)
        y_list.append(y_vals)
    X = np.stack(X_list).astype(np.float32)
    y = np.stack(y_list).astype(np.float32)
    return X, y


def to_relative(x_abs: np.ndarray, y_abs: np.ndarray, anchor: float) -> Tuple[np.ndarray, np.ndarray]:
    x_rel = (x_abs / anchor) - 1.0
    y_rel = (y_abs / anchor) - 1.0
    return x_rel, y_rel


class WindowDataset(Dataset):
    def __init__(self, X_abs: np.ndarray, y_abs: np.ndarray, scaler: StandardScaler):
        self.X_abs = X_abs
        self.y_abs = y_abs
        self.scaler = scaler

    def __len__(self) -> int:
        return int(self.X_abs.shape[0])

    def __getitem__(self, idx: int):
        x_abs = self.X_abs[idx]
        y_abs = self.y_abs[idx]
        anchor = float(x_abs[-1])
        x_rel, y_rel = to_relative(x_abs, y_abs, anchor)
        x_norm = self.scaler.norm_x(x_rel).astype(np.float32)
        y_norm = self.scaler.norm_y(y_rel).astype(np.float32)
        x_t = torch.from_numpy(x_norm).unsqueeze(-1)  # (T,1)
        y_t = torch.from_numpy(y_norm)  # (H,)
        return x_t, y_t, torch.tensor(anchor, dtype=torch.float32), torch.from_numpy(y_abs.astype(np.float32))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-8)) * 100.0)
    return {"mae": mae, "mape": mape, "mse": mse, "rmse": rmse}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, scaler: StandardScaler, device: torch.device) -> Tuple[float, Dict[str, float]]:
    model.eval()
    losses: List[float] = []
    y_true_all: List[np.ndarray] = []
    y_pred_all: List[np.ndarray] = []

    loss_fn = nn.SmoothL1Loss(reduction="mean")
    for x, y_norm, anchors, y_abs in loader:
        x = x.to(device)
        y_norm = y_norm.to(device)
        pred_norm, _ = model(x)
        loss = loss_fn(pred_norm, y_norm).item()
        losses.append(loss)

        pred_norm_np = pred_norm.detach().cpu().numpy()
        y_rel = scaler.denorm_y(pred_norm_np)
        anchors_np = anchors.detach().cpu().numpy().astype(np.float32)
        pred_abs = anchors_np[:, None] * (1.0 + y_rel)

        y_true_all.append(y_abs.numpy().astype(np.float32))
        y_pred_all.append(pred_abs.astype(np.float32))

    mean_loss = float(np.mean(losses)) if losses else float("inf")
    if not y_true_all:
        return mean_loss, {}
    y_true_arr = np.vstack(y_true_all)
    y_pred_arr = np.vstack(y_pred_all)
    return mean_loss, compute_metrics(y_true_arr, y_pred_arr)


def train_one(
    data_root: str,
    cfg: HorizonConfig,
    *,
    out_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    hidden1: int,
    hidden2: int,
    dropout: float,
    device: torch.device,
) -> Path:
    X_train, y_train = load_split(data_root, cfg, "train")
    X_val, y_val = load_split(data_root, cfg, "val")
    X_test, y_test = load_split(data_root, cfg, "test")

    anchors_train = X_train[:, -1]
    x_rel_train = (X_train / anchors_train[:, None]) - 1.0
    y_rel_train = (y_train / anchors_train[:, None]) - 1.0
    scaler = StandardScaler.fit(x_rel_train, y_rel_train)

    bs_train = min(batch_size, len(X_train))
    bs_val = min(batch_size, len(X_val))
    bs_test = min(batch_size, len(X_test))
    train_loader = DataLoader(WindowDataset(X_train, y_train, scaler), batch_size=bs_train, shuffle=True)
    val_loader = DataLoader(WindowDataset(X_val, y_val, scaler), batch_size=bs_val, shuffle=False)
    test_loader = DataLoader(WindowDataset(X_test, y_test, scaler), batch_size=bs_test, shuffle=False)

    model = LSTMForecaster(input_size=1, hidden1=hidden1, hidden2=hidden2, horizon=cfg.horizon, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.SmoothL1Loss(reduction="mean")

    best_mape = float("inf")
    best_path = Path(out_dir) / f"lstm_{cfg.name}.pt"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: List[float] = []
        for x, y_norm, _, _ in train_loader:
            x = x.to(device)
            y_norm = y_norm.to(device)
            pred, _ = model(x)
            loss = loss_fn(pred, y_norm)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        train_loss = float(np.mean(train_losses)) if train_losses else float("inf")
        val_loss, val_metrics = evaluate(model, val_loader, scaler, device)
        val_mape = float(val_metrics.get("mape", float("inf"))) if val_metrics else float("inf")

        print(f"[{cfg.name}] epoch {epoch:03d} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | val_mape={val_mape:.3f}%")

        if val_mape < best_mape:
            best_mape = val_mape
            no_improve = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_kwargs": {
                        "input_size": 1,
                        "hidden1": hidden1,
                        "hidden2": hidden2,
                        "horizon": cfg.horizon,
                        "dropout": dropout,
                    },
                    "window": cfg.window,
                    "horizon": cfg.horizon,
                    "best_val": val_metrics,
                    "data": {"data_root": data_root, "splits": {"train": len(X_train), "val": len(X_val), "test": len(X_test)}},
                    "scaler": {"mean_x": scaler.mean_x, "std_x": scaler.std_x, "mean_y": scaler.mean_y, "std_y": scaler.std_y},
                },
                best_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{cfg.name}] early stop (no improve {patience}). best_val_mape={best_mape:.3f}%")
                break

    try:
        ckpt = torch.load(best_path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_loss, test_metrics = evaluate(model, test_loader, scaler, device)
    ckpt["test"] = {"loss": float(test_loss), "metrics": test_metrics}
    torch.save(ckpt, best_path)
    print(f"[{cfg.name}] test: loss={test_loss:.6f} | mape={test_metrics.get('mape', float('nan')):.3f}%")

    return best_path


def main():
    parser = argparse.ArgumentParser(description="Train nonlinear LSTM forecaster on prepared overlap dataset.")
    parser.add_argument("--data-root", default="prepared_data_price_overlap", help="Dataset root with train/val/test folders.")
    parser.add_argument("--horizons", nargs="*", default=["week", "month", "four_months", "year"])
    parser.add_argument("--out-dir", default="models_lstm", help="Folder to store checkpoints.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--hidden1", type=int, default=64)
    parser.add_argument("--hidden2", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU.")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"device={device}")

    for horizon_name in args.horizons:
        cfg = load_horizon_config(args.data_root, horizon_name)
        path = train_one(
            args.data_root,
            cfg,
            out_dir=args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            hidden1=args.hidden1,
            hidden2=args.hidden2,
            dropout=args.dropout,
            device=device,
        )
        print(f"[{horizon_name}] saved: {path}")


if __name__ == "__main__":
    main()
