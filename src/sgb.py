"""
Sovereign Gold Bond returns: interest, redemption value, tax and annualised return.

Scheme terms (RBI): 8-year tenure; early redemption allowed from year 5 on
interest dates; 2.5% a year on the issue price, paid half-yearly; redeemed at the
average IBJA 999 price of the three business days before redemption.

Tax (Budget 2026, from 1 April 2026; Income-tax Act 2025):
- Interest: taxable every year at the holder's slab rate.
- Redemption with RBI by an original subscriber at maturity: gain exempt.
- Original subscriber redeeming early with RBI: NISM reads the amended rule as
  taxable; this is contested, so the app flags it.
- Bought on the exchange: gain taxable even at maturity, 12.5% after 12 months,
  slab rate before.
- Redemptions before 1 April 2026: exempt under the old rule.
A 4% health and education cess applies on top of every rate. Surcharge is ignored.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
from dateutil.relativedelta import relativedelta
from scipy.optimize import brentq

COUPON = 0.025
TENURE_YEARS = 8
EARLY_EXIT_AFTER_YEARS = 5
LTCG_RATE = 0.125
CESS = 0.04
RULE_CHANGE = dt.date(2026, 4, 1)


@dataclass(frozen=True)
class Holding:
    issue_date: dt.date
    issue_price: float  # rupees per gram
    grams: float
    bought_at_issue: bool = True
    purchase_date: dt.date | None = None  # exchange purchases only
    purchase_price: float | None = None  # rupees per gram, exchange purchases only

    @property
    def maturity(self) -> dt.date:
        return self.issue_date + relativedelta(years=TENURE_YEARS)

    @property
    def cost_date(self) -> dt.date:
        return self.issue_date if self.bought_at_issue else self.purchase_date

    @property
    def cost_per_gram(self) -> float:
        return self.issue_price if self.bought_at_issue else self.purchase_price

    def interest_dates(self) -> list[dt.date]:
        return [
            self.issue_date + relativedelta(months=6 * k) for k in range(1, 2 * TENURE_YEARS + 1)
        ]

    def exit_dates(self) -> list[dt.date]:
        """Dates the RBI accepts redemption: interest dates from year 5, then maturity."""
        first = self.issue_date + relativedelta(years=EARLY_EXIT_AFTER_YEARS)
        return [d for d in self.interest_dates() if d >= first]

    def validate(self) -> None:
        if self.grams <= 0 or self.issue_price <= 0:
            raise ValueError("Grams and issue price must be positive")
        if not self.bought_at_issue:
            if self.purchase_date is None or self.purchase_price is None:
                raise ValueError("Exchange purchases need a purchase date and price")
            if not self.issue_date <= self.purchase_date < self.maturity:
                raise ValueError("Purchase date must fall between issue and maturity")


@dataclass(frozen=True)
class Result:
    redemption_date: dt.date
    redemption_price: float
    invested: float
    interest_gross: float
    interest_tax: float
    redemption_value: float
    capital_gain: float
    gain_tax: float
    gain_tax_rule: str
    contested: bool
    net_received: float
    xirr: float
    cash_flows: list[tuple[dt.date, float]] = field(repr=False)

    @property
    def total_tax(self) -> float:
        return self.interest_tax + self.gain_tax

    @property
    def net_profit(self) -> float:
        return self.net_received - self.invested


def gain_tax_rule(h: Holding, redemption: dt.date, slab: float) -> tuple[float, str, bool]:
    """(tax rate on the redemption gain incl. cess, explanation, contested?)"""
    if redemption < RULE_CHANGE:
        return 0.0, "Exempt: redeemed with RBI before 1 Apr 2026 (old rule)", False
    at_maturity = redemption >= h.maturity
    if h.bought_at_issue and at_maturity:
        return 0.0, "Exempt: original subscriber holding to maturity", False
    held_days = (redemption - h.cost_date).days
    long_term = held_days > 365
    rate = (LTCG_RATE if long_term else slab) * (1 + CESS)
    term = "12.5% long-term" if long_term else "slab-rate short-term"
    if h.bought_at_issue:
        return rate, f"Taxable ({term}): early redemption, per NISM's reading of Budget 2026", True
    return (
        rate,
        f"Taxable ({term}): bought on the exchange, so no exemption even at maturity",
        False,
    )


def xirr(flows: list[tuple[dt.date, float]]) -> float:
    t0 = flows[0][0]
    times = np.array([(d - t0).days / 365.25 for d, _ in flows])
    amounts = np.array([a for _, a in flows])

    def npv(r):
        return float(np.sum(amounts / (1 + r) ** times))

    return brentq(npv, -0.99, 10.0)


def evaluate(h: Holding, redemption: dt.date, redemption_price: float, slab: float) -> Result:
    """Cash flows and after-tax return for holding `h` until `redemption`."""
    h.validate()
    if redemption not in h.exit_dates():
        raise ValueError("Redemption must be on an RBI exit date (from year 5) or at maturity")
    if redemption <= h.cost_date:
        raise ValueError("Redemption must come after the purchase")

    invested = h.cost_per_gram * h.grams
    coupon = h.issue_price * h.grams * COUPON / 2
    interest_tax_rate = slab * (1 + CESS)

    flows: list[tuple[dt.date, float]] = [(h.cost_date, -invested)]
    interest_gross = 0.0
    for d in h.interest_dates():
        if h.cost_date < d <= redemption:
            interest_gross += coupon
            flows.append((d, coupon * (1 - interest_tax_rate)))

    value = redemption_price * h.grams
    gain = value - invested
    rate, rule, contested = gain_tax_rule(h, redemption, slab)
    gain_tax = max(gain, 0.0) * rate
    flows[-1] = (flows[-1][0], flows[-1][1] + value - gain_tax)

    interest_tax = interest_gross * interest_tax_rate
    return Result(
        redemption_date=redemption,
        redemption_price=redemption_price,
        invested=invested,
        interest_gross=interest_gross,
        interest_tax=interest_tax,
        redemption_value=value,
        capital_gain=gain,
        gain_tax=gain_tax,
        gain_tax_rule=rule,
        contested=contested,
        net_received=interest_gross - interest_tax + value - gain_tax,
        xirr=xirr(flows),
        cash_flows=flows,
    )


def project_price(today_price: float, today: dt.date, when: dt.date, growth: float) -> float:
    """Gold price at `when`, growing at `growth` a year from today's price."""
    years = max((when - today).days, 0) / 365.25
    return today_price * (1 + growth) ** years
