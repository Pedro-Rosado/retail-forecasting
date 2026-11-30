"""
Simple benchmark forecasts. Each function takes the training history and the origin
and returns series_idx, d, yhat for the 28 days after the origin.
"""
import polars as pl

from src import config

H = config.HORIZON


def _future_days(origin: int) -> pl.DataFrame:
    return pl.DataFrame({"d": list(range(origin + 1, origin + H + 1))}, schema={"d": pl.Int16})


def naive(train: pl.DataFrame, origin: int) -> pl.DataFrame:
    """Last observed value, repeated."""
    last = train.filter(pl.col("d") == origin).select("series_idx", yhat=pl.col("sales").cast(pl.Float32))
    return last.join(_future_days(origin), how="cross")


def seasonal_naive(train: pl.DataFrame, origin: int) -> pl.DataFrame:
    """Same weekday last week, repeated every week."""
    last_week = train.filter(pl.col("d") > origin - 7).select(
        "series_idx", "d", yhat=pl.col("sales").cast(pl.Float32)
    )
    future = _future_days(origin).with_columns(source_d=(origin - 7 + (pl.col("d") - origin - 1) % 7 + 1).cast(pl.Int16))
    return (
        future.join(last_week.rename({"d": "source_d"}), on="source_d")
        .select("series_idx", "d", "yhat")
    )


def moving_average(train: pl.DataFrame, origin: int, window: int = 28) -> pl.DataFrame:
    """Mean of the last 28 days, flat over the horizon."""
    mean = train.filter(pl.col("d") > origin - window).group_by("series_idx").agg(
        yhat=pl.col("sales").cast(pl.Float32).mean()
    )
    return mean.join(_future_days(origin), how="cross")


def weekday_moving_average(train: pl.DataFrame, origin: int, weeks: int = 4) -> pl.DataFrame:
    """Mean of the same weekday over the last 4 weeks: keeps the weekly pattern, smooths noise."""
    recent = train.filter(pl.col("d") > origin - 7 * weeks).with_columns(dow=(pl.col("d") % 7).cast(pl.Int8))
    profile = recent.group_by("series_idx", "dow").agg(yhat=pl.col("sales").cast(pl.Float32).mean())
    future = _future_days(origin).with_columns(dow=(pl.col("d") % 7).cast(pl.Int8))
    return future.join(profile, on="dow").select("series_idx", "d", "yhat")


def croston_sba(train: pl.DataFrame, origin: int) -> pl.DataFrame:
    """
    Croston with the Syntetos-Boylan correction, the standard method for intermittent
    demand: separate smoothing of demand sizes and intervals (statsforecast).
    Fitted on the last 2 years to keep it fast.
    """
    from statsforecast import StatsForecast
    from statsforecast.models import CrostonSBA

    history = (
        train.filter(pl.col("d") > origin - 730)
        .select(unique_id="series_idx", ds="d", y=pl.col("sales").cast(pl.Float32))
        .to_pandas()
    )
    sf = StatsForecast(models=[CrostonSBA()], freq=1, n_jobs=-1)
    forecast = pl.from_pandas(sf.forecast(df=history, h=H).reset_index())
    return forecast.select(
        series_idx=pl.col("unique_id").cast(pl.UInt16),
        d=pl.col("ds").cast(pl.Int16),
        yhat=pl.col("CrostonSBA").cast(pl.Float32),
    )


BASELINES = {
    "naive": naive,
    "seasonal naive": seasonal_naive,
    "moving average 28d": moving_average,
    "weekday moving average 4w": weekday_moving_average,
    "Croston SBA": croston_sba,
}
