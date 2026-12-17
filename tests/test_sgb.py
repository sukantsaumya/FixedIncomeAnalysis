import datetime as dt

import pytest

from src import sgb

ISSUE = dt.date(2018, 12, 31)


def holding(**kw):
    defaults = dict(issue_date=ISSUE, issue_price=3119.0, grams=10.0)
    return sgb.Holding(**(defaults | kw))


def test_schedule():
    h = holding()
    assert h.maturity == dt.date(2026, 12, 31)
    assert len(h.interest_dates()) == 16
    exits = h.exit_dates()
    assert exits[0] == dt.date(2023, 12, 31)  # from the end of year 5
    assert exits[-1] == h.maturity
    assert len(exits) == 7


def test_flat_gold_no_tax_returns_the_coupon():
    h = holding()
    r = sgb.evaluate(h, h.maturity, redemption_price=3119.0, slab=0.0)
    assert r.interest_gross == pytest.approx(3119 * 10 * 0.025 * 8)
    assert r.capital_gain == 0
    # 2.5% a year paid half-yearly is slightly more than 2.5% annualised.
    assert r.xirr == pytest.approx((1 + 0.0125) ** 2 - 1, abs=1e-4)


def test_original_subscriber_at_maturity_is_exempt():
    h = holding()
    r = sgb.evaluate(h, h.maturity, redemption_price=12500.0, slab=0.3)
    assert r.gain_tax == 0
    assert not r.contested
    assert r.interest_tax == pytest.approx(r.interest_gross * 0.3 * 1.04)


def test_early_redemption_after_rule_change_is_taxed_and_flagged():
    h = holding()
    when = dt.date(2026, 6, 30)
    r = sgb.evaluate(h, when, redemption_price=15000.0, slab=0.3)
    assert r.contested
    assert r.gain_tax == pytest.approx(r.capital_gain * 0.125 * 1.04)


def test_early_redemption_before_rule_change_was_exempt():
    h = holding()
    r = sgb.evaluate(h, dt.date(2025, 12, 31), redemption_price=13000.0, slab=0.3)
    assert r.gain_tax == 0
    assert "old rule" in r.gain_tax_rule


def test_exchange_buyer_is_taxed_even_at_maturity():
    h = holding(bought_at_issue=False, purchase_date=dt.date(2025, 6, 30), purchase_price=9000.0)
    r = sgb.evaluate(h, h.maturity, redemption_price=12500.0, slab=0.3)
    assert r.invested == 90000.0
    assert r.capital_gain == pytest.approx(35000.0)
    assert r.gain_tax == pytest.approx(35000 * 0.125 * 1.04)
    # Only interest dates after the purchase count.
    assert r.interest_gross == pytest.approx(3119 * 10 * 0.0125 * 3)


def test_short_holding_on_exchange_taxed_at_slab():
    h = holding(bought_at_issue=False, purchase_date=dt.date(2026, 3, 1), purchase_price=11000.0)
    r = sgb.evaluate(h, h.maturity, redemption_price=12500.0, slab=0.2)
    assert "short-term" in r.gain_tax_rule
    assert r.gain_tax == pytest.approx(15000 * 0.2 * 1.04)


def test_loss_is_not_taxed():
    h = holding(bought_at_issue=False, purchase_date=dt.date(2025, 6, 30), purchase_price=15000.0)
    r = sgb.evaluate(h, h.maturity, redemption_price=12500.0, slab=0.3)
    assert r.capital_gain < 0 and r.gain_tax == 0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        sgb.evaluate(holding(), dt.date(2021, 12, 31), 5000.0, 0.3)  # before year 5
    with pytest.raises(ValueError):
        sgb.evaluate(holding(bought_at_issue=False), ISSUE.replace(year=2026), 5000.0, 0.3)
    with pytest.raises(ValueError):
        holding(grams=0).validate()


def test_projection():
    p = sgb.project_price(10000.0, dt.date(2026, 12, 16), dt.date(2028, 12, 16), 0.08)
    assert p == pytest.approx(10000 * 1.08**2, rel=1e-3)
    assert sgb.project_price(10000.0, dt.date(2026, 12, 16), dt.date(2020, 1, 1), 0.08) == 10000.0
