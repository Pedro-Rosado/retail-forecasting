"""
Week 3: quantile forecasts at item x store x day from any point forecast, calibrated
on past out-of-sample errors (split conformal, Mondrian by group).

Method
- Calibration set: the forecasts of earlier origins and their actual sales, so every
  calibration error is a real out-of-sample error of the same model. For origin k only
  origins whose 28-day window ended by k are used (no look-ahead).
- Groups ("Mondrian" conformal): horizon block x demand class x bin of the point
  forecast. Errors are not exchangeable across these groups: a lumpy item forecast at
  0.3/day has a very different error distribution from a smooth one at 30/day.
- Within a group the tau-quantile is the empirical tau-quantile of the actual sales
  (method "higher", so the quantile is an observed integer and the calibration
  coverage is at least tau). Quantiles are monotone in tau by construction.

The same function works for sums over several days (e.g. the lead-time demand of the
week 4 inventory policy): pass the window sums as yhat and y.

Why not a quantile LightGBM per tau? It would multiply the training cost by the number
of quantiles (9 here, x 3 blocks x partitions) and still need calibration on intermittent
data. Conformal on top of the point model costs one group-by.
"""
import numpy as np
import polars as pl

from src import config
from src.diagnostics import active_days, intermittency

TAUS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99]
N_BINS = 20  # forecast bins per block x class (quantile edges from the calibration data)


def block_of(horizon: pl.Expr) -> pl.Expr:
    """Horizon day (1-28) -> block label, using config.BLOCKS."""
    expr = pl.lit(None, dtype=pl.Utf8)
    for first, last in reversed(config.BLOCKS):
        expr = pl.when(horizon.is_between(first, last)).then(pl.lit(f"{first}-{last}")).otherwise(expr)
    return expr


def demand_classes(sales: pl.DataFrame, series: pl.DataFrame, origin: int, days: int = 365) -> pl.DataFrame:
    """
    Syntetos-Boylan class of each series from its last year of active days up to the
    origin (not the full history: a class must be known at forecast time).
    Series with no sale in that year get the class "no recent sales".
    """
    recent = sales.filter(pl.col("d").is_between(origin - days + 1, origin))
    stats = intermittency(active_days(recent, series), series)
    stats = stats.with_columns(
        demand_class=pl.when(pl.col("n_sales_days") == 0).then(pl.lit("no recent sales")).otherwise("demand_class")
    )
    return series.select("series_idx").join(stats.select("series_idx", "demand_class"), on="series_idx", how="left") \
        .with_columns(pl.col("demand_class").fill_null("no recent sales"))


def _with_bins(df: pl.DataFrame, edges: dict, group_cols: list) -> pl.DataFrame:
    """
    Bin index of yhat inside its group's edges (number of edges strictly below it).
    One vectorized searchsorted per group; there are only blocks x classes groups.
    """
    parts = []
    for key, part in df.group_by(group_cols, maintain_order=True):
        e = edges.get(tuple(key), np.array([]))
        bins = np.searchsorted(e, part["yhat"].to_numpy(), side="left")
        parts.append(part.with_columns(bin=pl.Series(bins, dtype=pl.UInt32)))
    return pl.concat(parts)


def fit_quantiles(calib: pl.DataFrame, group_cols: list, taus=TAUS, n_bins: int = N_BINS) -> tuple:
    """
    calib: rows with group_cols, yhat and y. Returns (edges, table):
    edges  dict group key -> sorted yhat bin edges (calibration quantiles, de-duplicated:
           many forecasts are near zero, so low bins merge);
    table  per group x bin, the tau-quantiles of y (columns q_<tau>) and the row count.
    """
    probs = np.linspace(0, 1, n_bins + 1)[1:-1]
    edges = {}
    for key, part in calib.group_by(group_cols, maintain_order=True):
        edges[tuple(key)] = np.unique(np.quantile(part["yhat"].to_numpy(), probs))
    table = _with_bins(calib, edges, group_cols).group_by(*group_cols, "bin").agg(
        n=pl.len(), **{f"q_{t}": pl.col("y").quantile(t, interpolation="higher") for t in taus}
    )
    return edges, table


def predict_quantiles(df: pl.DataFrame, edges: dict, table: pl.DataFrame, group_cols: list) -> pl.DataFrame:
    """Attach q_<tau> columns to rows with group_cols and yhat (null for a group never seen in calibration)."""
    return _with_bins(df, edges, group_cols).join(table.drop("n"), on=[*group_cols, "bin"], how="left")


def poisson_quantiles(yhat: np.ndarray, taus=TAUS) -> dict:
    """Uncalibrated reference: Poisson quantiles around the point forecast."""
    from scipy.stats import poisson
    return {f"q_{t}": poisson.ppf(t, np.maximum(yhat, 1e-9)) for t in taus}


def pinball(y: pl.Expr, q: pl.Expr, tau: float) -> pl.Expr:
    """Quantile (pinball) loss."""
    return pl.max_horizontal(tau * (y - q), (tau - 1) * (y - q))
