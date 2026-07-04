"""
End-to-end run: data -> crack spread -> mean-reversion tests -> signal ->
backtest -> metrics -> plots.

Default uses the synthetic generator so it runs anywhere with no network.
To go live, swap load_synthetic() for load_yfinance() (needs internet + yfinance).
"""

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

from src.data import load_synthetic  # , load_yfinance
from src.crack import crack_321
from src.analytics import adf_test, half_life
from src.backtest import generate_signal, backtest, metrics


def main():
    # 1. DATA -----------------------------------------------------------------
    df = load_synthetic()
    # df = load_yfinance(start="2018-01-01")   # <- flip this on locally

    # 2. CRACK SPREAD ---------------------------------------------------------
    spread = crack_321(df)
    print(f"Crack spread: mean=${spread.mean():.2f}/bbl  "
          f"std=${spread.std():.2f}  n={len(spread)}")

    # 3. IS IT MEAN-REVERTING? ------------------------------------------------
    adf = adf_test(spread)
    hl = half_life(spread)
    print(f"ADF p-value = {adf['p_value']:.4f}  "
          f"({'stationary' if adf['p_value'] < 0.05 else 'NOT stationary'})")
    print(f"Half-life of mean reversion = {hl:.1f} trading days")

    # 4. SIGNAL + BACKTEST ----------------------------------------------------
    position, z = generate_signal(spread, window=30, entry=1.0, exit=0.25)
    bt = backtest(spread, position, cost_per_turn=0.05, capital_bbl=100.0)
    stats = metrics(bt)

    print("\n--- Performance ---")
    for k, v in stats.items():
        print(f"  {k:>16}: {v:,.2f}" if isinstance(v, float) else f"  {k:>16}: {v}")

    # 5. PLOTS ----------------------------------------------------------------
    fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True)

    ax[0].plot(spread.index, spread.values, lw=0.9, color="#1f4e5f")
    ax[0].set_title("3-2-1 Crack Spread ($/bbl)")
    ax[0].axhline(spread.mean(), ls="--", lw=0.8, color="grey")

    ax[1].plot(z.index, z.values, lw=0.8, color="#c0392b")
    for lvl in (-1, 1):
        ax[1].axhline(lvl, ls="--", lw=0.7, color="grey")
    ax[1].axhline(0, lw=0.6, color="black")
    ax[1].set_title("Rolling Z-score (entry at |z| = 1)")

    ax[2].plot(bt.index, bt["equity"].values, lw=1.1, color="#196f3d")
    ax[2].set_title(f"Strategy Equity Curve  (Sharpe = {stats['sharpe']:.2f})")
    ax[2].fill_between(bt.index, bt["equity"].values, 0, alpha=0.12, color="#196f3d")

    plt.tight_layout()
    plt.savefig("results.png", dpi=130)
    print("\nSaved chart -> results.png")


if __name__ == "__main__":
    main()
