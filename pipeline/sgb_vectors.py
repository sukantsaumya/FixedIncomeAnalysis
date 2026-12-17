"""
Write SGB test cases computed by the Python model, for the website's parity test.

    python -m pipeline.sgb_vectors

The TypeScript port (site/src/lib/sgb.ts) must reproduce every number here.
"""

import datetime as dt
import json
from pathlib import Path

from src import sgb

OUT = Path("site/src/lib/sgb-cases.json")

CASES = [
    # (label, holding kwargs, redemption, price, slab)
    ("subscriber at maturity", dict(), "2026-12-31", 12500.0, 0.30),
    ("subscriber, flat gold, no tax", dict(), "2026-12-31", 3119.0, 0.0),
    ("subscriber early, after rule change", dict(), "2026-06-30", 15000.0, 0.30),
    ("subscriber early, before rule change", dict(), "2025-12-31", 13000.0, 0.20),
    (
        "exchange buyer at maturity",
        dict(bought_at_issue=False, purchase_date="2025-06-30", purchase_price=9000.0),
        "2026-12-31",
        12500.0,
        0.30,
    ),
    (
        "exchange buyer short-term",
        dict(bought_at_issue=False, purchase_date="2026-03-01", purchase_price=11000.0),
        "2026-12-31",
        12500.0,
        0.20,
    ),
    (
        "exchange buyer with a loss",
        dict(bought_at_issue=False, purchase_date="2025-06-30", purchase_price=15000.0),
        "2026-12-31",
        12500.0,
        0.30,
    ),
    (
        "leap-day issue",
        dict(issue_date="2016-02-29", issue_price=2600.0, grams=3.0),
        "2024-02-29",
        6300.0,
        0.10,
    ),
    (
        "month-end issue",
        dict(issue_date="2017-08-31", issue_price=2830.0),
        "2025-02-28",
        8500.0,
        0.05,
    ),
]


def main() -> None:
    out = []
    for label, kw, redemption, price, slab in CASES:
        kw = {"issue_date": "2018-12-31", "issue_price": 3119.0, "grams": 10.0} | kw
        for k in ("issue_date", "purchase_date"):
            if k in kw:
                kw[k] = dt.date.fromisoformat(kw[k])
        h = sgb.Holding(**kw)
        when = dt.date.fromisoformat(redemption)
        if when not in h.exit_dates():
            when = (
                h.exit_dates()[-1]
                if when > h.exit_dates()[-1]
                else min((d for d in h.exit_dates() if d >= when), default=h.maturity)
            )
        r = sgb.evaluate(h, when, price, slab)
        out.append(
            {
                "label": label,
                "holding": {
                    "issueDate": h.issue_date.isoformat(),
                    "issuePrice": h.issue_price,
                    "grams": h.grams,
                    "boughtAtIssue": h.bought_at_issue,
                    "purchaseDate": h.purchase_date.isoformat() if h.purchase_date else None,
                    "purchasePrice": h.purchase_price,
                },
                "redemption": when.isoformat(),
                "price": price,
                "slab": slab,
                "exitDates": [d.isoformat() for d in h.exit_dates()],
                "expected": {
                    "invested": r.invested,
                    "interestGross": r.interest_gross,
                    "interestTax": r.interest_tax,
                    "capitalGain": r.capital_gain,
                    "gainTax": r.gain_tax,
                    "netReceived": r.net_received,
                    "xirr": r.xirr,
                    "contested": r.contested,
                },
            }
        )
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {len(out)} cases to {OUT}")


if __name__ == "__main__":
    main()
