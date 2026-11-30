"""
Week 4: inventory simulation. What does a better forecast buy in stock and service?

Policy (one per item x store, the same for every model so only the forecast differs):
- Daily review, lead time L days: an order placed at the end of day t is on the shelf
  at the start of day t + L + 1, so it must cover demand on days t+1 ... t+L+1
  (the protection period, P = L + 1 days).
- Order-up-to level S_t = tau-quantile of demand over the protection period, from the
  model's point forecast and the conformal calibration of week 3 applied to P-day sums.
  Changing tau traces the stock vs service curve of the model.
- Unmet demand is lost (grocery shoppers rarely wait for an item).

Honest limits
- "Demand" is the observed sales, which are themselves censored by real stockouts, so
  the simulation can only reward forecasting sales, not true demand. That is why a
  model trained without stockout days (closer to true demand) can look worse here.
- Forecasts are made once per origin and used for 28 days; production would refresh
  them daily, so the simulated stock is a pessimistic bound for days 15-28.
- Prices are M5 shelf prices in US dollars; no cost price is available, so stock is
  valued at the shelf price.
"""
import numpy as np
import polars as pl

from src import config

LEAD_TIME = 2  # days from order to shelf (store replenishment from a regional warehouse)
PROTECTION = LEAD_TIME + 1


def window_sums(df: pl.DataFrame, origin: int, cols=("yhat", "y")) -> pl.DataFrame:
    """
    Sums over the protection period for every order day t = origin ... origin + 28 - P:
    days t+1 ... t+P. Rows: series_idx, t, horizon of the first day, the sums.
    Input df: series_idx, d, and the columns to sum, for days origin+1 ... origin+28.
    """
    out = []
    for t in range(origin, origin + config.HORIZON - PROTECTION + 1):
        part = df.filter(pl.col("d").is_between(t + 1, t + PROTECTION)).group_by("series_idx") \
            .agg(*[pl.col(c).sum() for c in cols])
        out.append(part.with_columns(t=pl.lit(t, dtype=pl.Int16), h=pl.lit(t - origin + 1, dtype=pl.Int16)))
    return pl.concat(out)


def simulate(demand: np.ndarray, levels: np.ndarray, price: np.ndarray) -> dict:
    """
    demand: (n_series, n_days) actual units for days origin+1 ... origin+28
    levels: (n_series, n_order_days) order-up-to level S_t for order days t = origin ...
    price:  (n_series,) unit value
    Start: on hand = S at the origin and nothing in transit. The first L days are
    warm-up and are excluded from the metrics.
    """
    n, days = demand.shape
    on_hand = levels[:, 0].astype(np.float64)
    arrivals = np.zeros((n, days + LEAD_TIME + 2))
    sold_total = demand_total = stock_value = lost_value = 0.0
    measured = 0
    for k in range(days):  # day origin + 1 + k
        on_hand += arrivals[:, k]
        sold = np.minimum(on_hand, demand[:, k])
        on_hand -= sold
        if k >= LEAD_TIME:  # after warm-up
            sold_total += sold.sum()
            demand_total += demand[:, k].sum()
            stock_value += (on_hand * price).sum()
            lost_value += ((demand[:, k] - sold) * price).sum()
            measured += 1
        # Order at the end of day origin + 1 + k (order day index k + 1) while a level exists
        j = k + 1
        if j < levels.shape[1]:
            position = on_hand + arrivals[:, k + 1:].sum(axis=1)
            order = np.maximum(levels[:, j] - position, 0)
            arrivals[:, k + 1 + LEAD_TIME] += order
    return {
        "fill_rate": sold_total / demand_total,
        "avg_stock_value": stock_value / measured,  # end-of-day stock, $ at shelf price
        "lost_sales_value_per_day": lost_value / measured,
        "days": measured,
    }
