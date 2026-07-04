"""
Strategy + backtest engine + performance metrics.

Design choices that a trader will ask you about, so know them cold:

1. NO LOOK-AHEAD. The signal at day t is built from data up to and including t,
   then the position is HELD OVER t -> t+1 and PnL is booked on t+1's spread
   move. Concretely: position is shift(1)-ed before multiplying by returns.

2. PnL MODEL. We treat the position as long/short the 3-2-1 crack *level* and
   book PnL as (change in spread $/bbl) * position. In reality you trade three
   futures legs (long 2 RB + 1 HO, short 3 CL); modelling the spread level is a
   deliberate simplification. Flagging simplifications like this is a feature,
   not a weakness — it shows you know where the model ends.

3. COSTS. Every change in position pays transaction cost on the turnover. Set it
   realistically; a strategy that only works at zero cost is not a strategy.
"""

import numpy as np
import pandas as pd

from .analytics import zscore

TRADING_DAYS = 252


def generate_signal(spread, window=30, entry=1.0, exit=0.25):
    """Threshold mean-reversion signal from the rolling z-score.

    z below -entry  -> spread is cheap  -> go LONG the crack  (+1)
    z above +entry  -> spread is rich   -> go SHORT the crack (-1)
    |z| below exit  -> revert to flat   ( 0)
    In between       -> hold whatever we had (hysteresis, cuts churn).
    """
    z = zscore(spread, window)
    pos = pd.Series(0.0, index=spread.index)
    current = 0.0
    for t in range(len(z)):
        zt = z.iloc[t]
        if np.isnan(zt):
            pos.iloc[t] = 0.0
            continue
        if current == 0.0:
            if zt <= -entry:
                current = 1.0
            elif zt >= entry:
                current = -1.0
        else:
            if abs(zt) <= exit:
                current = 0.0
        pos.iloc[t] = current
    pos.name = "position"
    return pos, z


def backtest(spread, position, cost_per_turn=0.05, capital_bbl=100.0):
    """Run the backtest.

    cost_per_turn : $/bbl paid on each unit of |position change| (round-trip cost
                    is roughly 2x this). 0.05 = 5 cents/bbl, a plausible retail-ish
                    all-in cost for a liquid energy spread.
    capital_bbl   : notional barrels traded per unit of position, for scaling PnL.
    """
    spread = spread.copy()
    # Hold today's position over the NEXT day's move -> shift to kill look-ahead.
    held = position.shift(1).fillna(0.0)

    spread_change = spread.diff()
    gross_pnl = held * spread_change * capital_bbl

    turnover = position.diff().abs().fillna(0.0)
    costs = turnover * cost_per_turn * capital_bbl

    net_pnl = (gross_pnl - costs).fillna(0.0)
    equity = net_pnl.cumsum()

    out = pd.DataFrame(
        {
            "spread": spread,
            "position": position,
            "held": held,
            "gross_pnl": gross_pnl,
            "costs": costs,
            "net_pnl": net_pnl,
            "equity": equity,
        }
    )
    return out


def metrics(bt):
    """Standard performance stats a desk actually looks at.

    Sharpe/Sortino are computed on the daily PnL series and are scale-invariant,
    so they don't depend on how many barrels you trade. PnL and drawdown are
    reported in dollars on whatever notional the backtest used. We deliberately
    do NOT report a percentage 'return on capital' because a crack-spread trade
    has no single clean capital base (it's a margined spread, not a cash outlay)
    — quoting a made-up denominator would be worse than quoting none.
    """
    pnl = bt["net_pnl"].dropna()

    sharpe = np.sqrt(TRADING_DAYS) * pnl.mean() / pnl.std() if pnl.std() > 0 else np.nan
    downside = pnl[pnl < 0].std()
    sortino = np.sqrt(TRADING_DAYS) * pnl.mean() / downside if downside and downside > 0 else np.nan

    equity = bt["equity"]
    drawdown = equity - equity.cummax()
    max_dd = drawdown.min()

    trades = int((bt["position"].diff().abs() > 0).sum())
    active = bt["net_pnl"][bt["held"] != 0]
    hit_rate = (active > 0).mean() if len(active) else np.nan

    total_pnl = float(bt["net_pnl"].sum())
    calmar = total_pnl / abs(max_dd) if max_dd < 0 else np.nan  # return/pain ratio

    return {
        "total_pnl_$": total_pnl,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "calmar_(pnl/maxdd)": float(calmar),
        "max_drawdown_$": float(max_dd),
        "avg_daily_pnl_$": float(pnl.mean()),
        "num_trades": trades,
        "hit_rate_%": float(hit_rate * 100) if hit_rate == hit_rate else np.nan,
        "total_costs_$": float(bt["costs"].sum()),
    }
