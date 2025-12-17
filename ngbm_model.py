from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


def compute_ago(x0: np.ndarray) -> np.ndarray:
    return np.cumsum(x0)


def background_value(x1: np.ndarray, p: float = 0.5) -> np.ndarray:
    return p * x1[1:] + (1.0 - p) * x1[:-1]


def estimate_params(x0: np.ndarray, n: float = 0.0, p: float = 0.5) -> Tuple[float, float]:
    m = len(x0)
    if m < 4:
        return 0.0, 0.0
    x1 = compute_ago(x0)
    z = background_value(x1, p=p)
    y = x0[1:].reshape(-1, 1)
    B = np.hstack([-z.reshape(-1, 1), (z ** n).reshape(-1, 1)])
    theta, *_ = np.linalg.lstsq(B, y, rcond=None)
    a = float(theta[0, 0])
    b = float(theta[1, 0])
    return a, b


def ngbm_predict_series(x0: np.ndarray, a: float, b: float, n: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return fitted x1_hat (AGO) and x0_hat (original scale) for the given window."""
    m = len(x0)
    eps = 1e-12
    denom = 1.0 - n
    x1_hat = np.zeros(m, dtype=float)
    x0_1 = float(x0[0])

    if abs(denom) < eps:
        for k in range(1, m + 1):
            x1_hat[k - 1] = ((x0_1 - b / a) * math.exp(-a * (k - 1)) + b / a)
    else:
        const = (x0_1 ** denom - b / a) if abs(a) > eps else (x0_1 ** denom)
        for k in range(1, m + 1):
            term = const * math.exp(-a * denom * (k - 1)) + b / a if abs(a) > eps else const + b * (k - 1)
            if term <= 0:
                term = max(term, 1e-12)
            x1_hat[k - 1] = term ** (1.0 / denom)

    x0_hat = np.zeros(m, dtype=float)
    x0_hat[0] = x0[0]
    for k in range(1, m):
        x0_hat[k] = x1_hat[k] - x1_hat[k - 1]
    return x1_hat, x0_hat


# Fourier helpers
def train_fourier_ols(residuals: np.ndarray, Z: int = 3) -> Tuple[np.ndarray, int]:
    m = len(residuals)
    T = m - 1 if m > 1 else 1
    k_vals = np.arange(1, m + 1)
    rows = []
    for k in k_vals:
        row = [0.5]
        for i in range(1, Z + 1):
            omega = 2.0 * math.pi * i / T
            row.append(math.cos(omega * k))
            row.append(math.sin(omega * k))
        rows.append(row)
    P = np.array(rows)
    Y = residuals.reshape(-1, 1)
    C, *_ = np.linalg.lstsq(P, Y, rcond=None)
    return C.flatten(), T


def predict_fourier_ols(C: np.ndarray, Z: int, T: int, k_values: np.ndarray) -> np.ndarray:
    preds = []
    for k in k_values:
        val = 0.5 * C[0]
        for i in range(1, Z + 1):
            idx_a = 1 + (i - 1) * 2
            idx_b = 2 + (i - 1) * 2
            ai = C[idx_a]
            bi = C[idx_b]
            omega = 2.0 * math.pi * i / T
            val += ai * math.cos(omega * k) + bi * math.sin(omega * k)
        preds.append(val)
    return np.array(preds, dtype=float)


def fit_ngbm(
    x_window: np.ndarray,
    *,
    p: float = 0.5,
    optimize_n: bool = True,
    n_grid: np.ndarray | None = None,
) -> Dict[str, float]:
    x0 = np.asarray(x_window, dtype=float)
    if len(x0) < 5:
        raise ValueError("Window size must be >= 5 for NGBM.")

    if n_grid is None:
        n_grid = np.linspace(-2.0, 2.0, 41)

    best_n = 0.0
    best_mape = float("inf")
    best_a = 0.0
    best_b = 0.0

    if optimize_n:
        for n in n_grid:
            try:
                a, b = estimate_params(x0, n=n, p=p)
                _, x0_hat = ngbm_predict_series(x0, a, b, n=n)
                err = np.abs(x0 - x0_hat)
                denom = np.maximum(np.abs(x0), 1e-8)
                mape_val = float(np.mean(err / denom) * 100.0)
                if mape_val < best_mape:
                    best_mape = mape_val
                    best_n = float(n)
                    best_a = float(a)
                    best_b = float(b)
            except Exception:
                continue
    else:
        best_n = float(n_grid[0]) if len(n_grid) else 0.0
        best_a, best_b = estimate_params(x0, n=best_n, p=p)

    return {"n": best_n, "a": best_a, "b": best_b, "p": p}


def forecast_ngbm(
    x_window: np.ndarray,
    horizon: int,
    *,
    p: float = 0.5,
    optimize_n: bool = True,
    n_grid: np.ndarray | None = None,
    apply_fourier: bool = False,
    fourier_Z: int = 3,
) -> np.ndarray:
    x0 = np.asarray(x_window, dtype=float)
    params = fit_ngbm(x0, p=p, optimize_n=optimize_n, n_grid=n_grid)
    n_opt, a_opt, b_opt = params["n"], params["a"], params["b"]
    m = len(x0)

    x1_hat, x0_hat = ngbm_predict_series(x0, a_opt, b_opt, n=n_opt)
    residuals = x0 - x0_hat

    # Fourier fit on residuals (history)
    fourier_coeffs = None
    period_T = max(1, m - 1)
    Z_use = max(1, min(fourier_Z, int((m - 1) / 2) - 1)) if apply_fourier else 0

    x0_hat_corrected = x0_hat.copy()
    if apply_fourier:
        fourier_coeffs, period_T = train_fourier_ols(residuals, Z=Z_use)
        k_past = np.arange(1, m + 1)
        residuals_fit = predict_fourier_ols(fourier_coeffs, Z_use, period_T, k_past)
        x0_hat_corrected = x0_hat + residuals_fit

    # Forecast NGBM trend
    total_len = m + horizon
    x1_fore = np.zeros(total_len, dtype=float)
    denom = 1.0 - n_opt
    eps = 1e-12
    if abs(denom) < eps:
        for k in range(1, total_len + 1):
            if k <= m:
                x1_fore[k - 1] = x1_hat[k - 1]
            else:
                x1_fore[k - 1] = x1_fore[k - 2] + x0_hat_corrected[-1]
    else:
        const = (x0[0] ** denom - b_opt / a_opt) if abs(a_opt) > eps else (x0[0] ** denom)
        for k in range(1, total_len + 1):
            term = const * math.exp(-a_opt * denom * (k - 1)) + b_opt / a_opt if abs(a_opt) > eps else const + b_opt * (
                k - 1
            )
            if term <= 0:
                term = max(term, 1e-12)
            x1_fore[k - 1] = term ** (1.0 / denom)

    x0_fore = np.zeros(total_len, dtype=float)
    x0_fore[0] = x0[0]
    for k in range(1, total_len):
        x0_fore[k] = x1_fore[k] - x1_fore[k - 1]

    x0_fore_final = x0_fore.copy()
    if apply_fourier and fourier_coeffs is not None:
        k_future = np.arange(m + 1, m + horizon + 1)
        residuals_future = predict_fourier_ols(fourier_coeffs, Z_use, period_T, k_future)
        x0_fore_final[:m] = x0_hat_corrected
        x0_fore_final[m:] += residuals_future

    return x0_fore_final[-horizon:].astype(np.float32)
