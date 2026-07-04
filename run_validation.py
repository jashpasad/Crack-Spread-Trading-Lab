"""
Out-of-sample validation run.

Pipeline:
  1. Build the crack spread.
  2. Split into in-sample (first 70%) and out-of-sample (last 30%).
  3. Sweep (window, entry) on IN-SAMPLE ONLY -> Sharpe heatmap.
  4. Pick the most ROBUST parameters (neighbourhood-smoothed, not lone peak).
  5. Apply those params ONCE to the untouched out-of-sample period.
  6. Report IS vs OOS side by side. OOS is the honest number.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import load_synthetic  # , load_yfinance
from src.crack import crack_321
from src.backtest import generate_signal, backtest, metrics
from src.validation import split_date, sharpe_on_slice, parameter_grid, robust_choice


def main():
    # 1-2. DATA + SPLIT -------------------------------------------------------
    df = load_synthetic()
    spread = crack_321(df)
    boundary = split_date(spread.index, frac=0.70)
    print(f"In-sample:  {spread.index[0].date()} -> {boundary.date()}")
    print(f"Out-sample: {boundary.date()} -> {spread.index[-1].date()}\n")

    # 3. PARAMETER SWEEP (in-sample only) -------------------------------------
    windows = [15, 20, 30, 45, 60]
    entries = [0.5, 1.0, 1.5, 2.0, 2.5]
    grid = parameter_grid(spread, is_end=boundary, windows=windows, entries=entries)

    # 4. ROBUST CHOICE --------------------------------------------------------
    w, e, is_sharpe_cell = robust_choice(grid)
    best_cell = grid.stack().idxmax()
    print("In-sample Sharpe grid (rows=window, cols=entry threshold):")
    print(grid.round(2), "\n")
    print(f"Single best IS cell : window={best_cell[0]}, entry={best_cell[1]} "
          f"(Sharpe {grid.loc[best_cell]:.2f})  <- tempting but possibly lucky")
    print(f"Robust choice       : window={w}, entry={e} "
          f"(Sharpe {is_sharpe_cell:.2f})  <- used for OOS\n")

    # 5-6. APPLY ONCE, EVALUATE IS vs OOS -------------------------------------
    pos, _ = generate_signal(spread, window=w, entry=e, exit=0.25)
    bt = backtest(spread, pos, cost_per_turn=0.05, capital_bbl=100.0)

    is_sharpe = sharpe_on_slice(bt, end=boundary)
    oos_sharpe = sharpe_on_slice(bt, start=boundary)
    oos_metrics = metrics(bt.loc[boundary:])

    print("=" * 46)
    print(f"  IN-SAMPLE  Sharpe : {is_sharpe:6.2f}")
    print(f"  OUT-SAMPLE Sharpe : {oos_sharpe:6.2f}   <- the honest number")
    print("=" * 46)
    decay = (is_sharpe - oos_sharpe) / is_sharpe * 100 if is_sharpe else float("nan")
    print(f"  Sharpe decay IS->OOS: {decay:.0f}%")
    verdict = ("survives out of sample" if oos_sharpe > 0.5
               else "weak / likely overfit" if oos_sharpe > 0
               else "fails out of sample")
    print(f"  Verdict: {verdict}\n")
    print("Out-of-sample metrics:")
    for k, v in oos_metrics.items():
        print(f"  {k:>20}: {v:,.2f}" if isinstance(v, float) else f"  {k:>20}: {v}")

    # PLOTS -------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))

    g = grid.values.astype(float)
    im = ax[0].imshow(g, cmap="RdYlGn", aspect="auto", origin="lower")
    ax[0].set_xticks(range(len(entries)), entries)
    ax[0].set_yticks(range(len(windows)), windows)
    ax[0].set_xlabel("entry threshold (|z|)")
    ax[0].set_ylabel("z-score window (days)")
    ax[0].set_title("In-sample Sharpe surface")
    for i in range(len(windows)):
        for j in range(len(entries)):
            ax[0].text(j, i, f"{g[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ci, cj = windows.index(w), entries.index(e)
    ax[0].add_patch(plt.Rectangle((cj - 0.5, ci - 0.5), 1, 1,
                                  fill=False, edgecolor="black", lw=3))
    fig.colorbar(im, ax=ax[0], label="Sharpe")

    ax[1].plot(bt.index, bt["equity"].values, lw=1.2, color="#196f3d")
    ax[1].axvline(boundary, ls="--", color="black", lw=1)
    ax[1].axvspan(boundary, bt.index[-1], alpha=0.10, color="orange")
    ax[1].set_title(f"Equity curve  |  IS Sharpe {is_sharpe:.2f}  ->  "
                    f"OOS Sharpe {oos_sharpe:.2f}")
    ax[1].text(boundary, ax[1].get_ylim()[0], "  out-of-sample",
               va="bottom", fontsize=10, color="#a04000")

    plt.tight_layout()
    plt.savefig("validation.png", dpi=130)
    print("\nSaved -> validation.png")


if __name__ == "__main__":
    main()
