import hashlib
import json
import io
import os
import re
import sys
from dataclasses import dataclass
from datetime import date
from glob import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from linear_model import LinearForecaster
from ngbm_model import forecast_ngbm
from lstm_model import LSTMForecaster

APP_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = str(APP_DIR / "prepared_data_price_overlap")
DEFAULT_LSTM_DIR = str(APP_DIR / "models_lstm")

HORIZON_PRESETS = {
    "week": {"window": 7, "horizon": 1},
    "month": {"window": 30, "horizon": 7},
    "four_months": {"window": 120, "horizon": 30},
    "year": {"window": 365, "horizon": 90},
}

UPLOAD_TIMEFRAMES = {
    "7 ngày gần nhất": {"cfg": "week", "lookback": 7, "future": 1},
    "1 tháng gần nhất": {"cfg": "month", "lookback": 30, "future": 7},
    "4 tháng gần nhất": {"cfg": "four_months", "lookback": 120, "future": 30},
    "1 năm gần nhất": {"cfg": "year", "lookback": 365, "future": 90},
}

MODEL_OPTIONS = [
    "Linear Basic",
    "Linear Regression + Autoregressive Smoothing",
    "NGBM",
    "NGBM+Fourier",
    "LSTM",
]

MODEL_DESCRIPTIONS = {
    "Linear Basic": "Đường xu hướng tuyến tính.",
    "Linear Regression + Autoregressive Smoothing": "Xu hướng + làm mượt theo giá gần nhất.",
    "NGBM": "Nonlinear Grey Bernoulli Model.",
    "NGBM+Fourier": "NGBM + hiệu chỉnh residual Fourier.",
    "LSTM": "Neural forecast (checkpoint đã train).",
}

SERIES_COLOR_DOMAIN = ["Actual"] + [f"Pred - {m}" for m in MODEL_OPTIONS]
SERIES_COLOR_RANGE = [
    "#111827",  # Actual
    "#2563EB",  # Linear Basic
    "#06B6D4",  # Linear Regression + Autoregressive Smoothing
    "#16A34A",  # NGBM
    "#F59E0B",  # NGBM+Fourier
    "#A855F7",  # LSTM
]


@dataclass
class HorizonConfig:
    name: str
    data_dir: str
    window: int
    horizon: int
    counts: Dict[str, int]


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


def load_configs(data_root: str) -> List[HorizonConfig]:
    configs: List[HorizonConfig] = []
    for name in ["week", "month", "four_months", "year"]:
        meta_path = os.path.join(data_root, name, "metadata.json")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        configs.append(
            HorizonConfig(
                name=name,
                data_dir=os.path.join(data_root, name),
                window=int(meta["window"]),
                horizon=int(meta["horizon"]),
                counts=meta.get("counts", {}),
            )
        )
    return configs


@st.cache_data(show_spinner=False)
def load_split(data_root: str, cfg: HorizonConfig, split: str):
    split_dir = os.path.join(data_root, cfg.name, split)
    files = sorted(glob(os.path.join(split_dir, "*.csv")), key=_numeric_key)
    if not files:
        raise FileNotFoundError(f"No samples found in {split_dir}")
    Xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    anchors: List[float] = []
    x_dates_all: List[List[str]] = []
    y_dates_all: List[List[str]] = []
    for path in files:
        df = pd.read_csv(path)
        x_vals, x_dates = _extract(df, "x_")
        y_vals, y_dates = _extract(df, "y_")
        Xs.append(x_vals)
        ys.append(y_vals)
        anchors.append(float(x_vals[-1]))
        x_dates_all.append(x_dates)
        y_dates_all.append(y_dates)
    X = np.stack(Xs).astype(np.float32)
    y = np.stack(ys).astype(np.float32)
    anchors_arr = np.asarray(anchors, dtype=np.float32)
    return {"X": X, "y": y, "anchors": anchors_arr, "x_dates": x_dates_all, "y_dates": y_dates_all}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-8)) * 100.0)
    return {"mae": mae, "mape": mape, "mse": mse, "rmse": rmse}


def make_chart(history_dates, history_vals, y_dates, y_true, preds: Dict[str, np.ndarray], title: str):
    actual_dates = history_dates + y_dates
    actual_vals = list(history_vals) + list(y_true)
    dfs = [pd.DataFrame({"date": pd.to_datetime(actual_dates), "price": actual_vals, "series": "Actual"})]
    for name, y_pred in preds.items():
        pred_dates = [history_dates[-1]] + y_dates
        pred_vals = [float(history_vals[-1])] + list(y_pred)
        dfs.append(
            pd.DataFrame({"date": pd.to_datetime(pred_dates), "price": pred_vals, "series": f"Pred - {name}"})
        )
    df = pd.concat(dfs, ignore_index=True)
    vline = pd.DataFrame({"date": [pd.to_datetime(history_dates[-1])]})
    legend_values = ["Actual"] + [f"Pred - {name}" for name in preds.keys()]
    color = alt.Color(
        "series:N",
        scale=alt.Scale(domain=SERIES_COLOR_DOMAIN, range=SERIES_COLOR_RANGE),
        legend=alt.Legend(title=None, values=legend_values),
    )
    chart = alt.layer(
        alt.Chart(df)
        .mark_line(point=True)
        .encode(
            x=alt.X("date:T", title="Date", axis=alt.Axis(format="%Y-%m-%d", labelAngle=-45)),
            y=alt.Y("price:Q", title="Price"),
            color=color,
            tooltip=["date:T", "price:Q", "series:N"],
        ),
        alt.Chart(vline).mark_rule(color="gray", strokeDash=[4, 4]).encode(x="date:T"),
    ).properties(title=title, height=420)
    st.altair_chart(chart.interactive(), use_container_width=True)


def make_forecast_chart(history_dates, history_vals, future_dates, preds: Dict[str, np.ndarray], title: str):
    dfs = [pd.DataFrame({"date": pd.to_datetime(history_dates), "price": history_vals, "series": "Actual"})]
    for name, y_pred in preds.items():
        pred_dates = [history_dates[-1]] + list(future_dates)
        pred_vals = [float(history_vals[-1])] + list(y_pred)
        dfs.append(pd.DataFrame({"date": pd.to_datetime(pred_dates), "price": pred_vals, "series": f"Pred - {name}"}))

    df = pd.concat(dfs, ignore_index=True)
    vline = pd.DataFrame({"date": [pd.to_datetime(history_dates[-1])]})
    legend_values = ["Actual"] + [f"Pred - {name}" for name in preds.keys()]
    color = alt.Color(
        "series:N",
        scale=alt.Scale(domain=SERIES_COLOR_DOMAIN, range=SERIES_COLOR_RANGE),
        legend=alt.Legend(title=None, values=legend_values),
    )
    chart = alt.layer(
        alt.Chart(df)
        .mark_line(point=True)
        .encode(
            x=alt.X("date:T", title="Date", axis=alt.Axis(format="%Y-%m-%d", labelAngle=-45)),
            y=alt.Y("price:Q", title="Price"),
            color=color,
            tooltip=["date:T", "price:Q", "series:N"],
        ),
        alt.Chart(vline).mark_rule(color="gray", strokeDash=[4, 4]).encode(x="date:T"),
    ).properties(title=title, height=420)
    st.altair_chart(chart.interactive(), use_container_width=True)


def make_raw_filled_chart(raw_df: pd.DataFrame, filled_df: pd.DataFrame, *, date_col: str, value_col: str, title: str):
    raw_part = raw_df[[date_col, value_col]].copy()
    raw_part["series"] = "Raw"
    filled_part = filled_df[[date_col, value_col]].copy()
    filled_part["series"] = "Filled"

    df = pd.concat([raw_part, filled_part], ignore_index=True)
    df = df.rename(columns={date_col: "date", value_col: "value"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    color = alt.Color(
        "series:N",
        scale=alt.Scale(domain=["Filled", "Raw"], range=["#2563eb", "#111827"]),
        legend=alt.Legend(title=None),
    )
    base = alt.Chart(df).encode(
        x=alt.X("date:T", title="Date", axis=alt.Axis(format="%Y-%m-%d", labelAngle=-45)),
        y=alt.Y("value:Q", title="Value"),
        tooltip=["date:T", "value:Q", "series:N"],
        color=color,
    )
    chart = alt.layer(
        base.transform_filter(alt.datum.series == "Filled").mark_line(),
        base.transform_filter(alt.datum.series == "Raw").mark_point(filled=True, size=35, opacity=0.6),
    ).properties(title=title, height=360)
    st.altair_chart(chart.interactive(), use_container_width=True)


@st.cache_resource(show_spinner=False)
def load_lstm_ckpt(path: str):
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")
    model = LSTMForecaster(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    scaler = ckpt.get("scaler", {})
    return model, scaler, ckpt


def predict_lstm(model: LSTMForecaster, scaler: Dict[str, float], x_abs: np.ndarray) -> np.ndarray:
    anchor = float(x_abs[-1])
    x_rel = (x_abs / anchor) - 1.0
    mean_x = float(scaler.get("mean_x", 0.0))
    std_x = float(scaler.get("std_x", 1.0))
    mean_y = float(scaler.get("mean_y", 0.0))
    std_y = float(scaler.get("std_y", 1.0))
    x_norm = ((x_rel - mean_x) / std_x).astype(np.float32)
    x_t = torch.from_numpy(x_norm).unsqueeze(0).unsqueeze(-1)  # (1,T,1)
    with torch.no_grad():
        y_norm, _ = model(x_t)
    y_norm = y_norm.cpu().numpy().astype(np.float32).ravel()
    y_rel = y_norm * std_y + mean_y
    y_abs = anchor * (1.0 + y_rel)
    return y_abs.astype(np.float32)


def predict_lstm_steps(model: LSTMForecaster, scaler: Dict[str, float], x_abs: np.ndarray, steps: int) -> np.ndarray:
    if steps <= 0:
        return np.asarray([], dtype=np.float32)

    x_window = np.asarray(x_abs, dtype=np.float32).ravel()
    window_len = int(len(x_window))
    if window_len == 0:
        return np.asarray([], dtype=np.float32)

    preds: List[float] = []
    while len(preds) < steps:
        y_chunk = predict_lstm(model, scaler, x_window)
        if y_chunk.size == 0:
            break
        need = steps - len(preds)
        preds.extend([float(v) for v in y_chunk[:need]])
        if len(preds) >= steps:
            break
        x_window = np.concatenate([x_window, y_chunk.astype(np.float32)])[-window_len:]

    return np.asarray(preds, dtype=np.float32)


@st.cache_data(show_spinner=False)
def read_csv_bytes(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data))


def _safe_widget_key(prefix: str, label: str) -> str:
    safe = re.sub(r"[^0-9a-zA-Z]+", "_", str(label)).strip("_").lower()
    return f"{prefix}_{safe}"


def render_model_toggles(
    *,
    key_prefix: str,
    options: List[str],
    default_on: Optional[List[str]] = None,
    disabled: Optional[Dict[str, str]] = None,
    descriptions: Optional[Dict[str, str]] = None,
) -> List[str]:
    selected: List[str] = []
    default_set = set(default_on or options)
    disabled = disabled or {}
    descriptions = descriptions or {}

    for model in options:
        reason = disabled.get(model)
        desc = descriptions.get(model)
        help_text = reason or desc
        on = st.checkbox(
            model,
            value=(model in default_set and reason is None),
            key=_safe_widget_key(key_prefix, model),
            disabled=reason is not None,
            help=help_text,
        )
        if desc:
            st.caption(desc)
        if reason:
            st.caption(f"Unavailable: {reason}")
        if on and reason is None:
            selected.append(model)

    return selected


def render_top_nav(*, options: List[str], default: str, key: str) -> str:
    if not options:
        return default
    if default not in options:
        default = options[0]

    segmented = getattr(st, "segmented_control", None)
    if callable(segmented):
        value = st.segmented_control(
            "Page",
            options,
            default=default,
            key=key,
            label_visibility="collapsed",
        )
        return value or default

    index = options.index(default) if default in options else 0
    return st.radio("Page", options, index=index, key=key, horizontal=True)


def fetch_fred_graph_csv(series_id: str) -> pd.DataFrame:
    series_id = (series_id or "").strip()
    if not series_id:
        raise ValueError("series_id is empty")
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    return pd.read_csv(url)


@st.cache_data(show_spinner="Đang tải dữ liệu từ FRED...", ttl=3600)
def load_fred_data(series_id: str, start: date, end: date, do_fill: bool) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw = fetch_fred_graph_csv(series_id)
    if raw.shape[1] < 2:
        raise ValueError("FRED response must have at least 2 columns")

    date_col = str(raw.columns[0])
    value_col = str(raw.columns[1])
    raw = raw.rename(columns={date_col: "observation_date", value_col: series_id})
    raw = normalize_two_col_timeseries(raw, date_col="observation_date", value_col=series_id)
    raw = raw[(raw["observation_date"] >= pd.to_datetime(start)) & (raw["observation_date"] <= pd.to_datetime(end))]

    filled = fill_missing_business_days(raw, date_col="observation_date", value_col=series_id) if do_fill else raw.copy()
    return raw, filled


def normalize_two_col_timeseries(df: pd.DataFrame, *, date_col: str, value_col: str) -> pd.DataFrame:
    df = df[[date_col, value_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    df = df.drop_duplicates(subset=[date_col], keep="last")
    return df


def fill_missing_business_days(df: pd.DataFrame, *, date_col: str, value_col: str) -> pd.DataFrame:
    df = normalize_two_col_timeseries(df, date_col=date_col, value_col=value_col)
    if df.empty:
        return df

    df = df.set_index(date_col)
    full_idx = pd.date_range(start=df.index.min(), end=df.index.max(), freq="B")
    df = df.reindex(full_idx)
    df[value_col] = df[value_col].interpolate(method="linear")
    df = df.reset_index().rename(columns={"index": date_col})
    return df


def build_actual_pred_export_df(
    actual_df: pd.DataFrame,
    *,
    date_col: str,
    value_col: str,
    future_dates: List[str],
    preds: Dict[str, np.ndarray],
) -> pd.DataFrame:
    actual_part = actual_df[[date_col, value_col]].copy()
    actual_part = actual_part.rename(columns={date_col: "date", value_col: "actual"})
    actual_part["date"] = pd.to_datetime(actual_part["date"], errors="coerce")
    actual_part["actual"] = pd.to_numeric(actual_part["actual"], errors="coerce")
    actual_part = actual_part.dropna(subset=["date"]).sort_values("date")

    future_part = pd.DataFrame({"date": pd.to_datetime(list(future_dates), errors="coerce")})
    future_part["actual"] = np.nan

    for model in MODEL_OPTIONS:
        if model not in preds:
            continue
        y_pred = np.asarray(preds[model], dtype=np.float32).ravel()
        col = f"pred_{model}"
        if int(len(y_pred)) == int(len(future_dates)):
            future_part[col] = y_pred
        else:
            future_part[col] = np.nan

    df_out = pd.concat([actual_part, future_part], ignore_index=True).sort_values("date")
    pred_cols = [f"pred_{m}" for m in MODEL_OPTIONS if m in preds]
    return df_out.reindex(columns=["date", "actual"] + pred_cols)


def get_predictions(models: List[str], x_abs: np.ndarray, cfg: HorizonConfig, horizon_steps: Optional[int] = None) -> Dict[str, np.ndarray]:
    horizon_steps = int(cfg.horizon) if horizon_steps is None else int(horizon_steps)
    preds: Dict[str, np.ndarray] = {}
    if "Linear Basic" in models:
        preds["Linear Basic"] = LinearForecaster.predict_trend(x_abs, horizon_steps)

    if "Linear Regression + Autoregressive Smoothing" in models:
        alpha = 0.0
        preds["Linear Regression + Autoregressive Smoothing"] = LinearForecaster.predict_trend_autoregressive(
            x_abs, horizon_steps, alpha=alpha
        )

    if "NGBM" in models:
        try:
            preds["NGBM"] = forecast_ngbm(
                x_abs,
                horizon_steps,
                p=0.5,
                optimize_n=True,
                n_grid=None,
                apply_fourier=False,
                fourier_Z=3,
            )
        except Exception as e:
            st.warning(f"NGBM failed: {e}")

    if "NGBM+Fourier" in models:
        try:
            preds["NGBM+Fourier"] = forecast_ngbm(
                x_abs,
                horizon_steps,
                p=0.5,
                optimize_n=True,
                n_grid=None,
                apply_fourier=True,
                fourier_Z=3,
            )
        except Exception as e:
            st.warning(f"NGBM+Fourier failed: {e}")

    if "LSTM" in models:
        ckpt_path = os.path.join(DEFAULT_LSTM_DIR, f"lstm_{cfg.name}.pt")
        if not os.path.exists(ckpt_path):
            st.warning(f"Missing LSTM checkpoint: {ckpt_path}. Train with `python train_lstm.py`.")
        else:
            lstm_model, lstm_scaler, _ = load_lstm_ckpt(ckpt_path)
            preds["LSTM"] = predict_lstm_steps(lstm_model, lstm_scaler, x_abs, horizon_steps)

    return preds


def _default_horizon_names(configs: List[HorizonConfig]) -> List[str]:
    if configs:
        return [c.name for c in configs]
    return list(HORIZON_PRESETS.keys())


def _horizon_cfg_from_name(name: str, cfg_map: Optional[Dict[str, HorizonConfig]]) -> HorizonConfig:
    if cfg_map and name in cfg_map:
        return cfg_map[name]
    preset = HORIZON_PRESETS.get(name)
    if not preset:
        raise KeyError(f"Unknown horizon: {name}")
    return HorizonConfig(name=name, data_dir="", window=int(preset["window"]), horizon=int(preset["horizon"]), counts={})


def render_dataset_tab(*, data_root: str):
    st.subheader("Dataset demo")

    if not Path(data_root).exists():
        st.error(f"Data root not found: {data_root}. Run `python prepare_overlap_split.py` first.")
        return

    configs = load_configs(data_root)
    if not configs:
        st.error("No horizon metadata found.")
        return
    cfg_map = {c.name: c for c in configs}

    col1, col2, col3 = st.columns(3)
    with col1:
        horizon_name = st.selectbox("Horizon", [c.name for c in configs])
    cfg = cfg_map[horizon_name]

    available_splits = ["train", "val", "test"]
    data_by_split = {}
    for sp in available_splits:
        try:
            data_by_split[sp] = load_split(data_root, cfg, sp)
        except FileNotFoundError:
            pass
    if not data_by_split:
        st.error("No split data found.")
        st.stop()

    with col2:
        split = st.selectbox("Split", list(data_by_split.keys()))
    split_data = data_by_split[split]

    with col3:
        max_idx = len(split_data["X"]) - 1
        sample_idx = st.number_input("Sample index", min_value=0, max_value=max_idx, value=0, step=1)

    with st.container(border=True):
        st.markdown("#### Models")
        models = render_model_toggles(
            key_prefix="dataset_models",
            options=MODEL_OPTIONS,
            default_on=MODEL_OPTIONS,
            descriptions=MODEL_DESCRIPTIONS,
        )
    if not models:
        st.warning("Select at least one model.")
        st.stop()

    X = split_data["X"][sample_idx]
    y_true = split_data["y"][sample_idx]
    x_dates = split_data["x_dates"][sample_idx]
    y_dates = split_data["y_dates"][sample_idx]

    preds = get_predictions(models, X, cfg)

    if not preds:
        return

    rows = []
    for name, y_pred in preds.items():
        met = compute_metrics(y_true, y_pred)
        rows.append({"model": name, **met})
    st.subheader("Metrics")
    st.dataframe(pd.DataFrame(rows).set_index("model"))

    st.subheader("Actual vs Prediction")
    make_chart(x_dates, X, y_dates, y_true, preds, f"{horizon_name} | {split} | idx={sample_idx}")

    st.subheader("Details")
    df_detail = pd.DataFrame({"date": pd.to_datetime(y_dates), "actual": y_true})
    for name, y_pred in preds.items():
        df_detail[f"pred_{name}"] = y_pred
    st.dataframe(df_detail, use_container_width=True)


def render_upload_tab(*, cfg_map: Optional[Dict[str, HorizonConfig]]):
    st.subheader("Predict from an uploaded file")
    st.caption("CSV upload cần đúng 2 cột: [ngày, giá trị]. Ví dụ: observation_date,DCOILBRENTEU")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is None:
        return

    data_bytes = uploaded.getvalue()
    try:
        df = read_csv_bytes(data_bytes)
    except Exception as e:
        st.error(f"Cannot read CSV: {e}")
        return

    st.write("Preview", df.head(20))

    df = df.copy()
    unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    if int(df.shape[1]) != 2:
        st.error("File upload phải có đúng 2 cột: [ngày, giá trị].")
        st.write("Các cột đang có:", list(df.columns))
        return

    col_a, col_b = list(df.columns)
    swap_cols = st.checkbox("Đảo thứ tự 2 cột (nếu bị ngược)", value=False)
    date_col, value_col = (col_b, col_a) if swap_cols else (col_a, col_b)

    timeframe_label = st.selectbox("Chọn mốc thời gian", list(UPLOAD_TIMEFRAMES.keys()), index=0)
    timeframe = UPLOAD_TIMEFRAMES[timeframe_label]
    lookback = int(timeframe["lookback"])
    future_steps = int(timeframe["future"])
    cfg = _horizon_cfg_from_name(str(timeframe["cfg"]), cfg_map)

    freq = "B"

    df_ts = df[[date_col, value_col]].copy()
    df_ts[date_col] = pd.to_datetime(df_ts[date_col], errors="coerce")
    df_ts[value_col] = pd.to_numeric(df_ts[value_col], errors="coerce")
    df_ts = df_ts.dropna(subset=[date_col]).sort_values(date_col)
    df_ts = df_ts.drop_duplicates(subset=[date_col], keep="last")
    df_ts = df_ts.dropna(subset=[value_col])

    if len(df_ts) < lookback:
        st.error(f"Không đủ dữ liệu: cần ít nhất {lookback} dòng, hiện có {len(df_ts)} dòng sau khi làm sạch.")
        return

    x_tail = df_ts.tail(lookback)
    x_abs = x_tail[value_col].to_numpy(dtype=np.float32)
    x_dates = x_tail[date_col].dt.strftime("%Y-%m-%d").tolist()

    last_dt = x_tail[date_col].iloc[-1]
    future_dates = (
        pd.date_range(start=last_dt, periods=future_steps + 1, freq=freq)[1:].strftime("%Y-%m-%d").tolist()
    )

    file_hash = hashlib.md5(data_bytes).hexdigest()
    signature = (file_hash, str(date_col), str(value_col), str(timeframe_label), int(lookback), int(future_steps))

    disabled_models: Dict[str, str] = {}
    ckpt_path = os.path.join(DEFAULT_LSTM_DIR, f"lstm_{cfg.name}.pt")
    if not os.path.exists(ckpt_path):
        disabled_models["LSTM"] = "Thiếu checkpoint LSTM (chưa train)."

    state_key = "upload_forecast_state"
    forecast_state = st.session_state.get(state_key)
    if not isinstance(forecast_state, dict) or forecast_state.get("signature") != signature:
        models_to_compute = [m for m in MODEL_OPTIONS if m not in disabled_models]
        with st.spinner("Đang tạo dự đoán..."):
            preds_all = get_predictions(models_to_compute, x_abs, cfg, horizon_steps=future_steps)
        st.session_state[state_key] = {
            "signature": signature,
            "timeframe_label": timeframe_label,
            "cfg_name": cfg.name,
            "history_dates": x_dates,
            "history_vals": x_abs,
            "future_dates": future_dates,
            "preds_all": preds_all,
        }
        forecast_state = st.session_state[state_key]

    preds_all = dict((forecast_state or {}).get("preds_all") or {})
    disabled_display = dict(disabled_models)
    for model in MODEL_OPTIONS:
        if model not in preds_all and model not in disabled_display:
            disabled_display[model] = "Không có dự đoán."

    with st.container(border=True):
        st.markdown("#### Models (bật/tắt đường)")
        models_visible = render_model_toggles(
            key_prefix="upload_visible_models",
            options=MODEL_OPTIONS,
            default_on=[m for m in MODEL_OPTIONS if m in preds_all],
            disabled=disabled_display,
            descriptions=MODEL_DESCRIPTIONS,
        )

    preds_visible = {m: preds_all[m] for m in models_visible if m in preds_all}

    st.subheader("Forecast")
    make_forecast_chart(x_dates, x_abs, future_dates, preds_visible, f"{timeframe_label} | dự đoán {future_steps} bước")

    df_pred = pd.DataFrame({"date": pd.to_datetime(future_dates)})
    for name, y_pred in preds_visible.items():
        if int(len(y_pred)) != int(len(df_pred)):
            st.warning(f"Skip {name}: expected {len(df_pred)} preds, got {len(y_pred)}.")
            continue
        df_pred[f"pred_{name}"] = y_pred

    st.subheader("Predictions")
    st.dataframe(df_pred, use_container_width=True)

    st.subheader("Xuất CSV")
    df_export = build_actual_pred_export_df(
        df_ts,
        date_col=date_col,
        value_col=value_col,
        future_dates=future_dates,
        preds=preds_all,
    )
    st.download_button(
        "Tải CSV (dữ liệu thực + dự đoán)",
        data=df_export.to_csv(index=False).encode("utf-8"),
        file_name=f"forecast_upload_{cfg.name}_{future_steps}.csv",
        mime="text/csv",
    )


def render_fred_tab():
    st.markdown(
        """
        <style>
        .fred-hero {
          padding: 1.25rem 1.25rem 1rem 1.25rem;
          border-radius: 14px;
          border: 1px solid rgba(120, 120, 120, 0.25);
          background: linear-gradient(135deg, rgba(37, 99, 235, 0.10), rgba(16, 185, 129, 0.08));
        }
        .fred-hero-title { font-size: 1.6rem; font-weight: 700; margin: 0; }
        .fred-hero-sub { color: rgba(0, 0, 0, 0.65); margin-top: 0.35rem; }
        .fred-muted { color: rgba(0, 0, 0, 0.60); font-size: 0.92rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="fred-hero">
          <div class="fred-hero-title">FRED Live Forecast</div>
          <div class="fred-hero-sub">Tải dữ liệu trực tiếp từ FRED, fill ngày thiếu theo business day (B) + nội suy tuyến tính, và dự đoán tương lai.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="fred-muted">Mốc dự đoán: 7 ngày → 1 ngày | 1 tháng → 1 tuần | 4 tháng → 1 tháng | 1 năm → 1 quý.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.subheader("Nguồn dữ liệu")
        series_id = st.text_input("FRED series id", value="DCOILBRENTEU", key="fred_series_id_input").strip()
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            start = st.date_input("Start date", value=date(2000, 1, 1), key="fred_start_date")
        with c2:
            end = st.date_input("End date", value=date.today(), key="fred_end_date")
        with c3:
            do_fill = st.checkbox("Fill ngày thiếu", value=True, key="fred_do_fill")

    if not series_id:
        st.error("Series id không được rỗng.")
        return
    if start > end:
        st.error("Start date phải <= End date.")
        return

    data_signature = (series_id, str(start), str(end), bool(do_fill))
    try:
        raw_df, filled_df = load_fred_data(series_id, start, end, do_fill)
    except Exception as e:
        st.error(f"Không tải được dữ liệu từ FRED: {e}")
        return

    if st.session_state.get("fred_data_signature") != data_signature:
        st.session_state["fred_data_signature"] = data_signature
        st.session_state.pop("fred_forecast_state", None)

    series_id_state = series_id

    value_col = str(series_id_state)
    raw_df = raw_df.copy()
    filled_df = filled_df.copy()
    raw_df["observation_date"] = pd.to_datetime(raw_df["observation_date"], errors="coerce")
    filled_df["observation_date"] = pd.to_datetime(filled_df["observation_date"], errors="coerce")

    raw_clean = raw_df.dropna(subset=[value_col]).sort_values("observation_date")
    filled_clean = filled_df.dropna(subset=[value_col]).sort_values("observation_date")

    latest_value = float(filled_clean[value_col].iloc[-1]) if not filled_clean.empty else float("nan")
    latest_date = filled_clean["observation_date"].iloc[-1] if not filled_clean.empty else None
    delta_value = None
    if len(filled_clean) >= 2:
        delta_value = float(latest_value - float(filled_clean[value_col].iloc[-2]))

    view_options = ["Tổng quan", "Dự đoán", "Dữ liệu"]
    view_key = f"fred_view_{series_id_state}"
    view = st.segmented_control("View", view_options, default="Tổng quan", key=view_key, label_visibility="collapsed")
    if view is None:
        view = "Tổng quan"

    if view == "Tổng quan":
        k1, k2, k3, k4 = st.columns(4)
        latest_text = f"{latest_value:,.4f}" if np.isfinite(latest_value) else "—"
        delta_text = f"{delta_value:+,.4f}" if delta_value is not None and np.isfinite(delta_value) else None
        with k1:
            st.metric("Giá trị mới nhất", latest_text, delta=delta_text)
        with k2:
            st.metric("Ngày mới nhất", latest_date.strftime("%Y-%m-%d") if latest_date is not None else "—")
        with k3:
            st.metric("Số dòng (raw)", f"{len(raw_df):,}")
        with k4:
            st.metric("Số dòng (filled)", f"{len(filled_df):,}")

        st.caption(
            f"Raw missing: {int(pd.isna(raw_df[value_col]).sum()):,} | Filled missing: {int(pd.isna(filled_df[value_col]).sum()):,}"
        )
        make_raw_filled_chart(
            raw_df,
            filled_df,
            date_col="observation_date",
            value_col=value_col,
            title=f"{series_id_state} — Raw vs Filled",
        )

    elif view == "Dự đoán":
        if series_id_state != "DCOILBRENTEU":
            st.info("LSTM hiện chỉ được train cho DCOILBRENTEU nên sẽ bị khóa khi bạn chọn series khác.")

        timeframe_label = st.selectbox(
            "Mốc thời gian",
            list(UPLOAD_TIMEFRAMES.keys()),
            index=0,
            key=f"fred_forecast_timeframe_{series_id_state}",
        )
        timeframe = UPLOAD_TIMEFRAMES[timeframe_label]
        lookback = int(timeframe["lookback"])
        future_steps = int(timeframe["future"])
        cfg = _horizon_cfg_from_name(str(timeframe["cfg"]), cfg_map=None)

        disabled_models: Dict[str, str] = {}
        if series_id_state != "DCOILBRENTEU":
            disabled_models["LSTM"] = "Chỉ khả dụng cho DCOILBRENTEU."
        else:
            ckpt_path = os.path.join(DEFAULT_LSTM_DIR, f"lstm_{cfg.name}.pt")
            if not os.path.exists(ckpt_path):
                disabled_models["LSTM"] = "Thiếu checkpoint LSTM (chưa train)."

        submitted_forecast = st.button("Tạo / cập nhật dự đoán", type="primary", key=f"fred_run_{series_id_state}")

        forecast_state = st.session_state.get("fred_forecast_state")
        if submitted_forecast:
            if len(filled_clean) < lookback:
                st.error(f"Không đủ dữ liệu: cần {lookback} điểm gần nhất, hiện có {len(filled_clean)}.")
            else:
                x_tail = filled_clean.tail(lookback)
                x_abs = x_tail[value_col].to_numpy(dtype=np.float32)
                x_dates = x_tail["observation_date"].dt.strftime("%Y-%m-%d").tolist()
                last_dt = x_tail["observation_date"].iloc[-1]
                future_dates = (
                    pd.date_range(start=last_dt, periods=future_steps + 1, freq="B")[1:]
                    .strftime("%Y-%m-%d")
                    .tolist()
                )

                models_to_compute = [m for m in MODEL_OPTIONS if m not in disabled_models]
                with st.spinner("Đang dự đoán..."):
                    preds_all = get_predictions(models_to_compute, x_abs, cfg, horizon_steps=future_steps)

                df_pred = pd.DataFrame({"date": pd.to_datetime(future_dates)})
                for name, y_pred in preds_all.items():
                    if int(len(y_pred)) != int(len(df_pred)):
                        continue
                    df_pred[f"pred_{name}"] = y_pred

                st.session_state["fred_forecast_state"] = {
                    "series_id": series_id_state,
                    "timeframe_label": timeframe_label,
                    "cfg_name": cfg.name,
                    "history_dates": x_dates,
                    "history_vals": x_abs,
                    "future_dates": future_dates,
                    "preds_all": preds_all,
                    "df_pred": df_pred,
                }
                forecast_state = st.session_state["fred_forecast_state"]

        if forecast_state and forecast_state.get("series_id") == series_id_state:
            preds_all = dict(forecast_state.get("preds_all") or forecast_state.get("preds") or {})

            if forecast_state.get("timeframe_label") != timeframe_label:
                st.caption(
                    f"Đang hiển thị dự đoán cho mốc: {forecast_state.get('timeframe_label')}. "
                    f"Bấm 'Tạo / cập nhật dự đoán' để tạo lại theo mốc: {timeframe_label}."
                )

            disabled_display = dict(disabled_models)
            for model in MODEL_OPTIONS:
                if model not in preds_all and model not in disabled_display:
                    disabled_display[model] = "Chưa có dự đoán."

            with st.container(border=True):
                st.markdown("#### Models (bật/tắt đường)")
                models_visible = render_model_toggles(
                    key_prefix=f"fred_visible_models_{series_id_state}",
                    options=MODEL_OPTIONS,
                    default_on=[m for m in MODEL_OPTIONS if m in preds_all],
                    disabled=disabled_display,
                    descriptions=MODEL_DESCRIPTIONS,
                )

            preds_visible = {m: preds_all[m] for m in models_visible if m in preds_all}
            make_forecast_chart(
                forecast_state["history_dates"],
                forecast_state["history_vals"],
                forecast_state["future_dates"],
                preds_visible,
                f"{series_id_state} | {forecast_state['timeframe_label']}",
            )

            df_pred_view = forecast_state["df_pred"]
            keep_cols = ["date"] + [f"pred_{m}" for m in models_visible if f"pred_{m}" in df_pred_view.columns]
            st.dataframe(df_pred_view[keep_cols], use_container_width=True)

            st.subheader("Xuất CSV")
            df_export = build_actual_pred_export_df(
                filled_clean,
                date_col="observation_date",
                value_col=value_col,
                future_dates=forecast_state["future_dates"],
                preds=preds_all,
            )
            st.download_button(
                "Tải CSV (dữ liệu thực + dự đoán)",
                data=df_export.to_csv(index=False).encode("utf-8"),
                file_name=f"forecast_fred_{series_id_state}_{forecast_state.get('cfg_name','pred')}.csv",
                mime="text/csv",
            )
        else:
            st.info("Chọn mốc thời gian rồi bấm 'Tạo / cập nhật dự đoán'.")

    elif view == "Dữ liệu":
        data_view = st.segmented_control(
            "Data view",
            ["Filled", "Raw"],
            default="Filled",
            key=f"fred_data_view_{series_id_state}",
            label_visibility="collapsed",
        )
        df_view = raw_df if data_view == "Raw" else filled_df
        file_name = f"{series_id_state}.csv" if data_view == "Raw" else f"{series_id_state}_filled.csv"
        st.download_button(
            "Tải CSV",
            data=df_view.to_csv(index=False).encode("utf-8"),
            file_name=file_name,
            mime="text/csv",
        )
        st.dataframe(df_view, use_container_width=True)


def main():
    st.set_page_config(page_title="Oil Price Forecast", layout="wide")
    st.title("Oil Price Forecast")

    data_root = DEFAULT_ROOT
    configs = load_configs(data_root) if Path(data_root).exists() else []
    cfg_map = {c.name: c for c in configs} if configs else None

    page = render_top_nav(options=["FRED", "Upload file", "Dataset"], default="FRED", key="main_page")
    if page == "Dataset":
        render_dataset_tab(data_root=data_root)
    elif page == "Upload file":
        render_upload_tab(cfg_map=cfg_map)
    else:
        render_fred_tab()


if __name__ == "__main__":
    main()
