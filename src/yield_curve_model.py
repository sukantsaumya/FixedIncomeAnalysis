"""
Nelson-Siegel and Nelson-Siegel-Svensson yield curve models, and their calibration.

Yields are in percent and maturities in years throughout.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import differential_evolution, minimize


def _loadings(tau: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Slope and curvature loadings, with their tau -> 0 limits (1 and 0)."""
    z = tau / lam
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(z < 1e-10, 1.0, -np.expm1(-z) / z)
    curvature = slope - np.exp(-z)
    return slope, curvature


def nelson_siegel(tau, beta0, beta1, beta2, lambda_):
    """Nelson-Siegel yield (%) at maturity `tau` (years)."""
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    slope, curv = _loadings(tau, lambda_)
    return beta0 + beta1 * slope + beta2 * curv


def nelson_siegel_svensson(tau, beta0, beta1, beta2, beta3, lambda1, lambda2):
    """Nelson-Siegel-Svensson yield (%): NS plus a second curvature term."""
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    _, curv2 = _loadings(tau, lambda2)
    return nelson_siegel(tau, beta0, beta1, beta2, lambda1) + beta3 * curv2


@dataclass(frozen=True)
class Fit:
    name: str
    func: Callable[..., np.ndarray]
    params: np.ndarray
    rmse_bps: float

    def __call__(self, tau):
        return self.func(tau, *self.params)

    def shifted(self, bps: float) -> Fit:
        """The same curve moved in parallel by `bps` (beta0 is the level factor)."""
        params = self.params.copy()
        params[0] += bps / 100.0
        return Fit(self.name, self.func, params, self.rmse_bps)


NS_BOUNDS = [(0, 15), (-15, 15), (-20, 20), (0.05, 10)]
NSS_BOUNDS = [(0, 15), (-15, 15), (-20, 20), (-20, 20), (0.05, 10), (0.05, 30)]


def _calibrate(name, func, bounds, maturities, market_yields, seed) -> Fit:
    maturities = np.asarray(maturities, dtype=float)
    market_yields = np.asarray(market_yields, dtype=float)

    def sse(params):
        return float(np.sum((market_yields - func(maturities, *params)) ** 2))

    # Global search first (the objective has many local minima in lambda), then polish.
    coarse = differential_evolution(sse, bounds, seed=seed, polish=False, maxiter=1000, tol=1e-10)
    fine = minimize(sse, coarse.x, method="L-BFGS-B", bounds=bounds)
    params = fine.x if fine.fun <= coarse.fun else coarse.x

    errors_bps = (market_yields - func(maturities, *params)) * 100
    return Fit(name, func, params, float(np.sqrt(np.mean(errors_bps**2))))


def calibrate_ns(maturities, market_yields, seed: int = 0) -> Fit:
    return _calibrate("Nelson-Siegel", nelson_siegel, NS_BOUNDS, maturities, market_yields, seed)


def calibrate_nss(maturities, market_yields, seed: int = 0) -> Fit:
    return _calibrate(
        "Nelson-Siegel-Svensson",
        nelson_siegel_svensson,
        NSS_BOUNDS,
        maturities,
        market_yields,
        seed,
    )
