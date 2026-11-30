"""Demand diagnostics: intermittency and probable stockouts (censored demand)."""
import polars as pl

from src import config

# Syntetos-Boylan cut-offs for demand classification
ADI_CUTOFF = 1.32  # average inter-demand interval (days between sales)
CV2_CUTOFF = 0.49  # squared coefficient of variation of the non-zero sizes


def active_days(sales: pl.DataFrame, series: pl.DataFrame) -> pl.DataFrame:
    """
    Days on which the item could be bought: listed in the store that week and on or
    after its first sale. Zeros outside this window are not demand and are dropped.
    """
    return (
        sales.join(series.select("series_idx", "first_sale_d"), on="series_idx")
        .filter(pl.col("sell_price").is_not_null() & (pl.col("d") >= pl.col("first_sale_d")))
        .drop("first_sale_d")
        .sort("series_idx", "d")
    )


def intermittency(active: pl.DataFrame, series: pl.DataFrame) -> pl.DataFrame:
    """Per-series ADI, CV2 and Syntetos-Boylan class (smooth, erratic, intermittent, lumpy)."""
    stats = active.group_by("series_idx").agg(
        n_days=pl.len(),
        n_sales_days=(pl.col("sales") > 0).sum(),
        mean_sales=pl.col("sales").mean(),
        zero_share=(pl.col("sales") == 0).mean(),
        nonzero_mean=pl.col("sales").filter(pl.col("sales") > 0).cast(pl.Float64).mean(),
        nonzero_std=pl.col("sales").filter(pl.col("sales") > 0).cast(pl.Float64).std(),
    )
    stats = stats.with_columns(
        adi=pl.col("n_days") / pl.col("n_sales_days"),
        cv2=(pl.col("nonzero_std") / pl.col("nonzero_mean")).pow(2).fill_null(0),
    ).with_columns(
        demand_class=pl.when((pl.col("adi") < ADI_CUTOFF) & (pl.col("cv2") < CV2_CUTOFF)).then(pl.lit("smooth"))
        .when(pl.col("adi") < ADI_CUTOFF).then(pl.lit("erratic"))
        .when(pl.col("cv2") < CV2_CUTOFF).then(pl.lit("intermittent"))
        .otherwise(pl.lit("lumpy"))
    )
    return stats.join(series.select("series_idx", "cat_id", "dept_id", "store_id"), on="series_idx")


def zero_runs(active: pl.DataFrame) -> pl.DataFrame:
    """
    Consecutive runs of zero sales, each with the sales rate in the weeks before it.

    A run is flagged as a probable stockout when it is at least STOCKOUT_MIN_RUN days
    long and the chance of so many zeros in a row is below STOCKOUT_MAX_PROBABILITY,
    using the item's own recent share of zero days: P = p_zero ** length.

    The empirical zero share is used instead of a Poisson rate on purpose: demand is
    over-dispersed, so an item that sells 7 units once a week has a mean of 1/day but
    a week without sales is normal for it. A Poisson model would flag it constantly.
    """
    df = active.with_columns(
        is_zero=pl.col("sales") == 0,
        # Mean daily sales and share of zero days over the previous 56 active days
        rate=pl.col("sales").cast(pl.Float32)
        .rolling_mean(window_size=config.STOCKOUT_RATE_WINDOW, min_samples=28)
        .shift(1)
        .over("series_idx"),
        p_zero=(pl.col("sales") == 0).cast(pl.Float32)
        .rolling_mean(window_size=config.STOCKOUT_RATE_WINDOW, min_samples=28)
        .shift(1)
        .over("series_idx"),
    )
    # A new run starts whenever the zero / non-zero state changes
    df = df.with_columns(
        run_id=(pl.col("is_zero") != pl.col("is_zero").shift(1)).fill_null(True).cum_sum().over("series_idx")
    )
    runs = (
        df.filter(pl.col("is_zero"))
        .group_by("series_idx", "run_id")
        .agg(start_d=pl.col("d").min(), end_d=pl.col("d").max(), length=pl.len(),
             rate=pl.col("rate").first(), p_zero=pl.col("p_zero").first())
    )
    return runs.with_columns(
        probability=pl.col("p_zero").pow(pl.col("length")),
        expected_lost_units=pl.col("rate") * pl.col("length"),
    ).with_columns(
        probable_stockout=(pl.col("length") >= config.STOCKOUT_MIN_RUN)
        & (pl.col("probability") < config.STOCKOUT_MAX_PROBABILITY)
    )


def stockout_day_flags(runs: pl.DataFrame) -> pl.DataFrame:
    """One row per (series, day) inside a probable-stockout run."""
    flagged = runs.filter(pl.col("probable_stockout"))
    return (
        flagged.select("series_idx", pl.int_ranges("start_d", pl.col("end_d") + 1).alias("d"))
        .explode("d")
        .with_columns(pl.col("d").cast(pl.Int16))
    )


def max_detectable_zero_share() -> float:
    """Highest share of zero days at which a minimum-length zero run can still be flagged."""
    return config.STOCKOUT_MAX_PROBABILITY ** (1 / config.STOCKOUT_MIN_RUN)
