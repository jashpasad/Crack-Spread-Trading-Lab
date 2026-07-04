"""
Validation: the machinery that separates a real strategy from an overfit one.

Two disciplines live here:

1. OUT-OF-SAMPLE SPLIT. Parameters are chosen using ONLY the in-sample period.
   The out-of-sample period is then run once, untouched. Its Sharpe is the only
   number that means anything, because it's the only one you didn't optimise for.

   Note on the rolling z-score across the boundary: we compute the signal on the
   full series and *slice the results* into IS/OOS afterwards. The rolling window
   only ever looks backward, so at the OOS boundary it uses late-IS history —
   exactly what would happen in live trading. No look-ahead is introduced.

2. PARAMETER ROBUSTNESS. Instead of picking the single best (window, entry) cell,
   we smooth the in-sample Sharpe surface over each cell's neighbourhood and pick
   the most robust *region*. A lone peak surrounded by bad cells is usually luck;
   a broad plateau is usually a real effect.
"""

import numpy as np
import pandas as pd

from .backtest import generate_signal, backtest, TRADING_DAYS


def split_date(index, frac=0.70):
    """Return the timestamp that splits the series frac / (1-frac) by count."""
    return index[int(len(index) * frac)]


def sharpe_on_slice(bt, start=None, end=None):
    pnl = bt["net_pnl"].loc[start:end].dropna()
    if len(pnl) < 2 or pnl.std() == 0:
        return np.nan
    return float(np.sqrt(TRADING_DAYS) * pnl.mean() / pnl.std())


def parameter_grid(spread, is_end, windows, entries,
                   exit=0.25, cost=0.05, capital_bbl=100.0):
    """In-sample Sharpe for every (window, entry) combo. Rows=window, cols=entry.
    Evaluated ONLY on data up to is_end so nothing peeks at the test set."""
    grid = pd.DataFrame(index=windows, columns=entries, dtype=float)
    for w in windows:
        for e in entries:
            pos, _ = generate_signal(spread, window=w, entry=e, exit=exit)
            bt = backtest(spread, pos, cost_per_turn=cost, capital_bbl=capital_bbl)
            grid.loc[w, e] = sharpe_on_slice(bt, end=is_end)
    return grid


def robust_choice(grid):
    """Pick the (window, entry) whose 3x3 neighbourhood-average Sharpe is highest.
    Rewards a stable plateau over a single lucky spike."""
    a = grid.values.astype(float)
    a = np.nan_to_num(a, nan=-1e9)
    padded = np.pad(a, 1, mode="edge")
    smoothed = np.zeros_like(a)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            smoothed[i, j] = padded[i:i + 3, j:j + 3].mean()
    i, j = np.unravel_index(np.argmax(smoothed), smoothed.shape)
    return grid.index[i], grid.columns[j], float(grid.values[i, j])
