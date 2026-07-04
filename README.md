# Crack-Spread Trading Lab

A systematic mean-reversion strategy on the **3-2-1 crack spread** — the gross
refining margin of turning 3 barrels of crude oil into 2 barrels of gasoline and
1 barrel of distillate. The project pulls real energy-futures data, tests whether
the spread is statistically mean-reverting, builds a z-score signal, and backtests
it with transaction costs and proper (no look-ahead) accounting.

**Why this project:** the crack spread sits exactly on the boundary between
chemical engineering (refinery yield economics) and commodities trading (the
"C" in FICC). It lets a process-engineering background become a genuine trading
edge rather than a footnote.

---

## What it does

1. **Data** (`src/data.py`) — loads WTI crude (`CL=F`), RBOB gasoline (`RB=F`),
   and heating oil / ULSD (`HO=F`) from Yahoo Finance. Ships with a synthetic
   generator so the whole pipeline runs and is testable offline.
2. **Crack spread** (`src/crack.py`) — builds the 3-2-1 spread, handling the
   $/barrel ↔ $/gallon unit conversion (42 gal/bbl) that the refining math turns on.
3. **Analytics** (`src/analytics.py`) — Augmented Dickey-Fuller stationarity test
   and Ornstein-Uhlenbeck **half-life** of mean reversion.
4. **Strategy + backtest** (`src/backtest.py`) — rolling z-score signal, a
   backtest engine with transaction costs, and desk-standard metrics
   (Sharpe, Sortino, max drawdown, hit rate).

5. **Validation** (`src/validation.py`) — out-of-sample split and robust
   parameter selection. This is the part that proves the edge is real rather
   than fitted (see below).

## Run it

```bash
pip install -r requirements.txt
python run_demo.py         # single backtest on synthetic data -> results.png
python run_validation.py   # out-of-sample test + parameter heatmap -> validation.png
```

To use real market data, open either script and swap `load_synthetic()` for
`load_yfinance(start="2018-01-01")`.

## Out-of-sample validation (the part that matters)

`run_validation.py` does what a desk would actually demand:

- **Splits** the history 70/30. Parameters are chosen on the first 70% only.
- **Sweeps** the z-score window and entry threshold on the in-sample period and
  builds a Sharpe **heatmap**. A clean gradient/plateau = real structure; a lone
  hot cell = probably noise.
- **Selects robustly** — it picks the parameters whose 3x3 neighbourhood average
  is best, not the single highest cell, so it doesn't chase a lucky spike. On the
  synthetic data the single-best cell and the robust cell differ, which is exactly
  the trap this guards against.
- **Runs once** on the untouched out-of-sample 30% and reports **IS vs OOS Sharpe
  side by side** plus the Sharpe decay. A modest decay (say < ~40%) with a still-
  positive OOS Sharpe is the credible outcome. A strategy that only shines
  in-sample is overfit, and this makes that impossible to hide.

---

## The finance, in plain terms

A refinery is long the crack spread by nature: it buys crude and sells products,
so its margin *is* the spread. That margin mean-reverts because of real economics —
when it blows out, refiners max their run rates and flood the market with product,
pushing it back down; when it collapses, they cut runs and it recovers. That
structural force is what makes the spread *stationary*, which is the entire basis
for a mean-reversion trade.

The signal: compute a rolling z-score of the spread. When the spread is unusually
cheap (`z ≤ −1`) go long the crack; when it's unusually rich (`z ≥ +1`) go short;
flatten when it reverts (`|z| ≤ 0.25`). Hold-through hysteresis reduces churn.

## Things to know cold (interviewers will probe these)

- **No look-ahead.** The position is `shift(1)`-ed before it meets the next day's
  price move, so you never trade on information you didn't have yet. This is the
  single most common way student backtests lie.
- **Costs matter.** Every position change pays a per-barrel cost. A strategy that
  only works at zero cost isn't a strategy.
- **Known simplification.** PnL is modelled on the crack *level*; in reality you'd
  trade three futures legs (long 2 RB + 1 HO, short 3 CL) with their own
  roll/margin mechanics. Stating where your model ends is a strength.
- **Overfitting.** The z-score window and entry/exit thresholds are parameters.
  Report results across a range of them, not just the best one, and keep an
  out-of-sample period you never touched while building.

## Honest extensions (each makes it more *yours*)

- Split into in-sample / out-of-sample; show the strategy survives out of sample.
- Add a seasonal overlay (gasoline cracks are seasonally strong pre-summer).
- Parameter-sensitivity heatmap over window × entry threshold.
- Trade the three real futures legs instead of the spread level.
- Wrap it in a Streamlit dashboard (you already know Streamlit) with a live
  spread monitor and adjustable thresholds.
