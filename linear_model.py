from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import LinearRegression


@dataclass
class LinearForecaster:
    """
    Lightweight linear forecaster.
    - ``fit`` and ``predict`` wrap sklearn LinearRegression for batch training if needed.
    - ``predict_trend_autoregressive`` fits a straight-line trend on the given window
      and rolls it forward, blending each new prediction with the last observed value.
    """

    model: LinearRegression | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model = LinearRegression(n_jobs=-1)
        self.model.fit(X, y)

    def predict(self, x_window: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        x_window = np.asarray(x_window, dtype=np.float32).reshape(1, -1)
        return self.model.predict(x_window).astype(np.float32).ravel()

    @staticmethod
    def predict_trend(x_window: np.ndarray, horizon: int) -> np.ndarray:
        """
        Fit a straight-line trend on the history and project it forward without smoothing.
        """
        x_window = np.asarray(x_window, dtype=np.float32).ravel()
        n = len(x_window)
        if n < 2:
            return np.full((horizon,), x_window[-1] if n else 0.0, dtype=np.float32)

        t = np.arange(n, dtype=np.float32)
        A = np.vstack([t, np.ones_like(t)]).T
        coef, _, _, _ = np.linalg.lstsq(A, x_window, rcond=None)
        a, b = coef
        preds = [a * float(n + i) + b for i in range(1, horizon + 1)]
        return np.asarray(preds, dtype=np.float32)

    @staticmethod
    def predict_trend_autoregressive(x_window: np.ndarray, horizon: int, alpha: float = 0.7) -> np.ndarray:
        """
        Fit a straight-line trend on the history and roll it forward.
        Each step blends the fresh prediction with the previous last value
        using weight ``alpha`` (autoregressive smoothing).
        """
        x_window = np.asarray(x_window, dtype=np.float32).ravel()
        n = len(x_window)
        if n < 2:
            return np.full((horizon,), x_window[-1] if n else 0.0, dtype=np.float32)

        window = x_window.copy()
        preds = []
        for _ in range(horizon):
            t = np.arange(len(window), dtype=np.float32)
            A = np.vstack([t, np.ones_like(t)]).T
            coef, _, _, _ = np.linalg.lstsq(A, window, rcond=None)
            a, b = coef
            y_pred = a * float(len(window)) + b
            preds.append(float(y_pred))
            new_val = alpha * y_pred + (1.0 - alpha) * window[-1]
            window = np.concatenate([window[1:], [new_val]])

        return np.asarray(preds, dtype=np.float32)
