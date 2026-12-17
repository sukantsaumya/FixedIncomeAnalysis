# Fixed Income Analysis

Fits the US Treasury yield curve with Nelson-Siegel and Nelson-Siegel-Svensson models, prices bonds off it to find rich and cheap issues, measures interest rate risk (duration, convexity, key rate durations), and models the volatility of the 10-year yield with GARCH(1,1). Runs on live FRED data, as a Streamlit dashboard or from the command line.

**[Live dashboard](https://fixedincomeanalysis.streamlit.app/)**

## What it does

**Yield curve.** Daily constant-maturity yields at eight maturities (1M to 30Y) are fitted with Nelson-Siegel (4 parameters) and Svensson (6 parameters). Calibration is a seeded differential-evolution global search followed by L-BFGS-B, so results are reproducible. Pick any date since 2010 to fit that day's curve.

**Relative value.** Each bond's cash flows are scheduled back from its maturity date in half-year steps, discounted on the fitted curve, and quoted clean (accrued interest removed). The gap between model and market price shows which bonds look rich or cheap. The portfolio is editable in the dashboard: add any Treasury as `T <coupon> <MM/DD/YY>`.

**Rate risk.** Effective duration and convexity come from repricing on a curve bumped ±1bp. A parallel-shift scenario compares three answers: duration alone, duration plus convexity, and full repricing. Key rate durations at 2, 5, 10 and 30 years use triangular bumps that sum to a parallel shift, so they add up to the effective duration (a test checks this).

**Volatility.** GARCH(1,1) with Student-t errors on daily changes in the 10-year yield, in basis points: current and long-run daily volatility, persistence, the half-life of a volatility shock, and a 30-business-day forecast. An AR(1) model on daily changes is scored out of sample against a random walk, which it doesn't meaningfully beat: the direction of daily moves is close to unpredictable, but their size isn't.

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py      # dashboard at http://localhost:8501
python main.py            # the same analysis in the terminal
python main.py --shock -50
```

No API key is needed: the data comes from FRED's public CSV endpoint. The first run downloads history from 2010 (about 10 seconds) into `data/treasury_data.db`; after that only new days are fetched, at most every six hours. If FRED is unreachable, the cached data is used.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

The tests check the models against known results: a bond prices at par when its coupon equals a flat curve, duration matches the closed-form Macaulay formula, key rate durations sum to effective duration, convexity improves on the duration estimate, calibration recovers a known curve, and the data cache upserts overlapping days and falls back to the cache when FRED is down.

## Layout

```
app.py                  Streamlit dashboard
main.py                 command-line report
src/data.py             FRED download and SQLite cache
src/yield_curve_model.py NS / NSS curves and calibration
src/analysis.py         bond pricing, duration, convexity, key rates, scenarios
src/forecasting.py      AR(1) and GARCH(1,1)
src/portfolio.py        example portfolio
tests/
```

## Simplifications

- Fitted constant-maturity (par) yields are used directly as zero rates. Bootstrapping a proper zero curve would change prices slightly, mostly at the long end.
- Year fractions are actual/365.25 and accrued interest assumes equal half-year periods, not actual/actual.
- The example portfolio's market prices are illustrative, not live quotes.

## License

MIT
