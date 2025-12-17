from __future__ import annotations

import torch
from torch import nn


class AdditiveAttention(nn.Module):
    """Additive attention over the time dimension."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.W = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, H)
        scores = self.v(torch.tanh(self.W(x)))  # (B, T, 1)
        weights = torch.softmax(scores, dim=1)  # (B, T, 1)
        context = torch.sum(weights * x, dim=1)  # (B, H)
        return context, weights.squeeze(-1)  # (B,H), (B,T)


class LSTMForecaster(nn.Module):
    """
    Nonlinear LSTM forecaster for multi-step regression.

    Architecture:
      Input (B,T,1) -> LSTM(hidden1) -> LSTM(hidden2) -> Attention -> MLP -> (B,horizon)
    """

    def __init__(
        self,
        *,
        input_size: int = 1,
        hidden1: int = 64,
        hidden2: int = 32,
        horizon: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size=input_size, hidden_size=hidden1, batch_first=True)
        self.lstm2 = nn.LSTM(input_size=hidden1, hidden_size=hidden2, batch_first=True)
        self.attn = AdditiveAttention(hidden2)
        self.head = nn.Sequential(
            nn.Linear(hidden2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, horizon),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, 1)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        ctx, weights = self.attn(x)
        y = self.head(ctx)
        return y, weights
