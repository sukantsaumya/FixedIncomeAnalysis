import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src import analysis, forecasting
from src.data import MATURITIES
from src.yield_curve_model import (
    calibrate_ns,
    calibrate_nss,
    nelson_siegel,
    nelson_siegel_svensson,
)


def flat(rate):
    return lambda tau: np.full_like(np.asarray(tau, dtype=float), rate)


# ---------------------------------------------------------------- curves


def test_ns_limits():
    # short end -> beta0 + beta1, long end -> beta0
    assert nelson_siegel(0.0, 4, -1, 2, 1.5)[0] == pytest.approx(3.0)
    assert nelson_siegel(1e4, 4, -1, 2, 1.5)[0] == pytest.approx(4.0, abs=1e-3)


def test_nss_reduces_to_ns_when_beta3_is_zero():
    tau = np.linspace(0, 30, 50)
    np.testing.assert_allclose(
        nelson_siegel_svensson(tau, 4, -1, 2, 0, 1.5, 7), nelson_siegel(tau, 4, -1, 2, 1.5)
    )


def test_calibration_recovers_known_curve():
    true = (4.5, -1.2, 2.0, 1.8)
    fit = calibrate_ns(MATURITIES, nelson_siegel(MATURITIES, *true))
    assert fit.rmse_bps < 0.5
    np.testing.assert_allclose(fit(MATURITIES), nelson_siegel(MATURITIES, *true), atol=1e-3)


def test_calibration_is_deterministic_and_nss_fits_at_least_as_well():
    yields = np.array([4.29, 4.39, 4.58, 4.67, 4.67, 4.66, 4.84, 5.24])
    assert calibrate_ns(MATURITIES, yields).rmse_bps == calibrate_ns(MATURITIES, yields).rmse_bps
    assert calibrate_nss(MATURITIES, yields).rmse_bps <= calibrate_ns(MATURITIES, yields).rmse_bps


def test_parallel_shift_moves_every_maturity():
    fit = calibrate_ns(MATURITIES, np.array([4.3, 4.4, 4.6, 4.7, 4.7, 4.7, 4.8, 5.2]))
    np.testing.assert_allclose(fit.shifted(50)(MATURITIES) - fit(MATURITIES), 0.5)


# ---------------------------------------------------------------- pricing


def test_ticker_parsing():
    b = analysis.parse_ticker("T 4.50 05/15/38")
    assert (b.coupon, b.maturity) == (4.5, dt.date(2038, 5, 15))
    with pytest.raises(ValueError):
        analysis.parse_ticker("not a bond")


def test_cash_flow_schedule_counts_back_from_maturity():
    times, amounts, accrued = analysis.cash_flows(4.0, 1.87)
    np.testing.assert_allclose(times, [0.37, 0.87, 1.37, 1.87])
    assert amounts[-1] == pytest.approx(102.0)
    assert accrued == pytest.approx(2.0 * 0.13 / 0.5)


@pytest.mark.parametrize("years", [0.5, 2.0, 10.0, 30.0])
def test_bond_at_par_on_coupon_date_when_coupon_equals_flat_rate(years):
    assert analysis.price(5.0, years, flat(5.0)) == pytest.approx(100.0)


def test_clean_price_is_continuous_across_coupon_dates():
    just_before = analysis.price(5.0, 2.0 + 1e-6, flat(4.0))
    just_after = analysis.price(5.0, 2.0 - 1e-6, flat(4.0))
    assert just_before == pytest.approx(just_after, abs=1e-3)


def test_duration_matches_macaulay_formula_on_flat_curve():
    y, c, n = 0.05, 5.0, 20  # 10-year par bond
    t = np.arange(1, n + 1) / 2
    cf = np.full(n, c / 2)
    cf[-1] += 100
    pv = cf / (1 + y / 2) ** (2 * t)
    modified = (pv @ t / pv.sum()) / (1 + y / 2)
    dur, conv = analysis.duration_convexity(c, 10.0, flat(5.0))
    assert dur == pytest.approx(modified, rel=1e-4)
    assert conv > 0


def test_key_rate_durations_sum_to_effective_duration():
    curve = lambda tau: nelson_siegel(tau, 4.5, -1.0, 1.5, 2.0)  # noqa: E731
    for years in (1.3, 4.7, 9.9, 25.0):
        krd = analysis.key_rate_durations(3.0, years, curve)
        dur, _ = analysis.duration_convexity(3.0, years, curve)
        assert krd.sum() == pytest.approx(dur, rel=1e-6)


def test_convexity_improves_the_duration_estimate():
    pf = pd.DataFrame({"Bond": ["T 4.50 05/15/38", "T 1.75 11/15/29"], "Market Price": [97, 92]})
    rv = analysis.relative_value(pf, flat(4.5), dt.date(2026, 12, 15))
    s = analysis.parallel_shift(rv, flat(4.5), 200)
    assert abs(s.duration_convexity_estimate - s.repriced) < abs(s.duration_estimate - s.repriced)
    assert s.repriced < s.base_value


# ---------------------------------------------------------------- forecasting


def _random_walk(n=1500, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    return pd.Series(4 + np.cumsum(rng.normal(0, 0.06, n)), index=idx)


def test_ar_on_a_random_walk_does_not_beat_it_meaningfully():
    ar = forecasting.ar_forecast(_random_walk())
    assert abs(ar.phi) < 0.1
    assert ar.rmse_model_bps == pytest.approx(ar.rmse_random_walk_bps, rel=0.02)


def test_garch_outputs():
    series = _random_walk()
    g = forecasting.garch(series, horizon=10)
    assert len(g.forecast_vol) == 10
    assert g.forecast_vol.index[0] > series.index[-1]
    assert all(d.weekday() < 5 for d in g.forecast_vol.index)
    assert 0 <= g.persistence < 1
    assert g.conditional_vol.mean() == pytest.approx(6.0, rel=0.2)  # 0.06% = 6bp per day


def test_garch_needs_enough_data():
    with pytest.raises(ValueError):
        forecasting.garch(_random_walk(n=100))
