"""
Tạo dữ liệu từ DCOILBRENTEU_filled.csv:
- Lọc từ start-date (mặc định 2000-01-01)
- Tạo cửa sổ cho 4 horizon (week, month, four_months, year)
- Chia sẵn train/val/test theo thời gian với quy tắc:
    * test = 30% cuối, không overlap
    * train+val = 70% đầu
    * train và val đều có overlapping windows (stride = 0.5 * (window+horizon))
      => val dùng đoạn cuối của phần 70%, train dùng phần đầu của 70% (cùng stride).

Kết quả: prepared_data_price_overlap/<horizon>/{train,val,test}/*.csv + metadata.json
Format: label/date/value như trước.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


HORIZONS = {
    "week": {"window": 7, "horizon": 1},
    "month": {"window": 30, "horizon": 7},
    "four_months": {"window": 120, "horizon": 30},
    "year": {"window": 365, "horizon": 90},
}


def slice_with_stride(
    dates: np.ndarray,
    values: np.ndarray,
    window: int,
    horizon: int,
    start_idx: int,
    end_idx: int,
    stride: int,
) -> List[pd.DataFrame]:
    samples = []
    max_start = end_idx - (window + horizon) + 1
    i = start_idx
    while i < max_start:
        h_start, h_end = i, i + window
        f_start, f_end = h_end, h_end + horizon
        hist = pd.DataFrame(
            {"label": [f"x_{k}" for k in range(window)], "date": dates[h_start:h_end], "value": values[h_start:h_end]}
        )
        fut = pd.DataFrame(
            {"label": [f"y_{k}" for k in range(horizon)], "date": dates[f_start:f_end], "value": values[f_start:f_end]}
        )
        samples.append(pd.concat([hist, fut], ignore_index=True))
        i += stride
    return samples


def split_indices(n: int, test_ratio: float = 0.3, train_val_ratio: float = 0.7) -> Tuple[int, int]:
    if abs(train_val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_val_ratio + test_ratio must equal 1")
    n_test = int(round(n * test_ratio))
    n_train_val = n - n_test
    return n_train_val, n_test


def prepare_horizon(dates: np.ndarray, values: np.ndarray, name: str, out_root: Path):
    cfg = HORIZONS[name]
    window, horizon = cfg["window"], cfg["horizon"]
    step = window + horizon
    stride = max(1, int(round(step * 0.5)))  # 50% overlap

    n = len(values)
    n_train_val, n_test = split_indices(n, test_ratio=0.3, train_val_ratio=0.7)
    # test indices
    test_start = n - n_test
    # train/val region
    train_val_start = 0
    train_val_end = test_start
    # split train/val 80/20 within 70%
    n_train = int(round(n_train_val * 0.8))
    n_val = n_train_val - n_train
    train_end = n_train
    val_start = n_train
    val_end = n_train_val

    out_dir = out_root / name
    for split in ["train", "val", "test"]:
        (out_dir / split).mkdir(parents=True, exist_ok=True)

    # Train samples (overlap)
    train_samples = slice_with_stride(dates, values, window, horizon, train_val_start, train_end, stride)
    # Val samples (overlap on val region)
    val_samples = slice_with_stride(dates, values, window, horizon, val_start, val_end, stride)
    # Test samples (no overlap inside region, use full step)
    test_stride = step
    test_samples = slice_with_stride(dates, values, window, horizon, test_start, n, test_stride)

    for i, df in enumerate(train_samples):
        df.to_csv(out_dir / "train" / f"{i}.csv", index=False)
    for i, df in enumerate(val_samples):
        df.to_csv(out_dir / "val" / f"{i}.csv", index=False)
    for i, df in enumerate(test_samples):
        df.to_csv(out_dir / "test" / f"{i}.csv", index=False)

    meta = {
        "window": window,
        "horizon": horizon,
        "format": "per_sample_csv",
        "scaling": "none",
        "value_type": "price",
        "counts": {"train": len(train_samples), "val": len(val_samples), "test": len(test_samples)},
        "step": step,
        "stride": stride,
        "comment": "Train/val 70% (time ordered) with 50% overlap; test 30% non-overlap.",
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[{name}] train={len(train_samples)} val={len(val_samples)} test={len(test_samples)} "
        f"| window={window} horizon={horizon} stride={stride}"
    )


def main():
    parser = argparse.ArgumentParser(description="Prepare overlapping train/val and non-overlap test data.")
    parser.add_argument("--input", default="DCOILBRENTEU_filled.csv", help="Input CSV.")
    parser.add_argument("--output-root", default="prepared_data_price_overlap", help="Output folder.")
    parser.add_argument("--start-date", default="2000-01-01", help="Use data from this date onwards.")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if not {"observation_date", "DCOILBRENTEU"}.issubset(df.columns):
        raise SystemExit("CSV cần cột observation_date, DCOILBRENTEU")
    df = df.sort_values("observation_date")
    df = df[df["observation_date"] >= args.start_date].reset_index(drop=True)
    if len(df) == 0:
        raise SystemExit(f"Không còn dữ liệu sau khi lọc từ {args.start_date}")

    dates = df["observation_date"].to_numpy()
    values = df["DCOILBRENTEU"].to_numpy(dtype=np.float32)

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for name in HORIZONS:
        prepare_horizon(dates, values, name, out_root)


if __name__ == "__main__":
    main()

