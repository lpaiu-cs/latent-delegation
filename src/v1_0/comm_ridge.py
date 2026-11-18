"""Closed-form ridge regression (with intercept) from streamed float64 sufficient statistics."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RidgeAccumulator:
    """Streaming sums n, Σx, Σy, Σ|y|², XᵀX, XᵀY over token rows, in float64 on CPU."""

    n: int
    sx: torch.Tensor
    sy: torch.Tensor
    syy: float
    sxx: torch.Tensor
    sxy: torch.Tensor

    @classmethod
    def zeros(cls, x_dim: int, y_dim: int) -> "RidgeAccumulator":
        """Empty accumulator for x in R^x_dim and y in R^y_dim."""

        f64 = torch.float64
        return cls(
            n=0,
            sx=torch.zeros(x_dim, dtype=f64),
            sy=torch.zeros(y_dim, dtype=f64),
            syy=0.0,
            sxx=torch.zeros(x_dim, x_dim, dtype=f64),
            sxy=torch.zeros(x_dim, y_dim, dtype=f64),
        )

    def add(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Add rows x [N, x_dim] and y [N, y_dim] (any dtype/device; summed in float64 on CPU)."""

        x = x.detach().to("cpu", torch.float64)
        y = y.detach().to("cpu", torch.float64)
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"Row mismatch: x {tuple(x.shape)} vs y {tuple(y.shape)}")
        self.n += x.shape[0]
        self.sx += x.sum(0)
        self.sy += y.sum(0)
        self.syy += float((y * y).sum())
        self.sxx += x.T @ x
        self.sxy += x.T @ y

    def solve(self, lam: float) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Centered ridge with intercept; λ is relative to the mean feature variance.

        W = (Sxx_c + λ·trace(Sxx_c)/d·I)⁻¹ Sxy_c,  b = ȳ − x̄·W.
        Returns (W [x_dim, y_dim], b [y_dim], train fraction of Y variance explained), all float64.
        """

        x_mean = self.sx / self.n
        y_mean = self.sy / self.n
        sxx_c = self.sxx - self.n * torch.outer(x_mean, x_mean)
        sxy_c = self.sxy - self.n * torch.outer(x_mean, y_mean)
        d = sxx_c.shape[0]
        reg = lam * float(torch.trace(sxx_c)) / d
        weight = torch.linalg.solve(sxx_c + reg * torch.eye(d, dtype=sxx_c.dtype), sxy_c)
        bias = y_mean - x_mean @ weight
        sst = self.syy - self.n * float(y_mean @ y_mean)
        sse = sst - 2.0 * float((weight * sxy_c).sum()) + float((weight * (sxx_c @ weight)).sum())
        return weight, bias, 1.0 - sse / sst if sst > 0 else float("nan")
