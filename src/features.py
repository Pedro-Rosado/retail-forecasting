"""
Features for the global LightGBM models (week 2), at item x store x day.

Design choices (each one must survive the move to Spark and to a 90-day horizon):

- Direct models by horizon block. For block (first, last), every sales-based feature
  is shifted by `last` days, so the row for target day t only sees sales up to
  t - last. At forecast time t <= origin + last, hence t - last <= origin: no leakage
  on any day of the block, whatever weekday the origin falls on. (Shifting by the
  block's *first* day would leak on every day after the first.) Blocks end on
  multiples of 7, so the shifted lags fall on the target's own weekday.

- Leakage is impossible by construction: sales after the origin are set to null
  before any feature is computed. Known-future inputs (the price plan, calendar,
  events, SNAP days) are used at the target day, as they would be in production.

- "Effective sales" (VN2-style, see literature_review.md): days the item could not
  be bought (inactive) and, optionally, probable-stockout days are null, so rolling
  means describe demand while the item was available instead of being dragged down
  by empty shelves. Polars rolling functions skip nulls.

- Stockout flags here are causal: a zero day is flagged once the zero run *up to that
  day* is already unlikely. The flags in stockout_flags.parquet use the full run
  length, which looks into the future for runs that straddle the origin.

- Per-series scaling (optional): trees predict leaf averages and cannot exceed the
  training range, so a growing item or a promotion spike is capped. Dividing the
  target and sales features by the series' recent in-stock mean lets the model learn
  relative patterns; the forecast is rescaled afterwards.

Every step is a per-series window function, a group-by or a narrow join on
(key, d), so it maps one-to-one onto PySpark window specs partitioned by series.
"""
import polars as pl

from src import config

# Longest look-back of any feature: 52-week price maximum plus the largest shift
LOOKBACK_DAYS = 364 + max(last for _, last in config.BLOCKS)

ROLL_WINDOWS = [7, 28, 56, 182]  # rolling means of effective sales (days)

CATEGORICAL = ["item_code", "dept_code", "store_code", "event_name", "event_type"]


def _codes(series: pl.DataFrame) -> pl.DataFrame:
    """Hierarchy identifiers as small integer codes (LightGBM categorical features)."""
    return series.select(
        "series_idx", "first_sale_d", "item_id", "store_id", "state_id", "cat_id",
        item_code=pl.col("item_id").rank("dense").cast(pl.Int32),
        dept_code=pl.col("dept_id").rank("dense").cast(pl.Int32),
        store_code=pl.col("store_id").rank("dense").cast(pl.Int32),
    )


def _calendar_features(calendar: pl.DataFrame) -> pl.DataFrame:
    """Known-future calendar inputs, one row per day."""
    return calendar.select(
        "d", "wday", "month",
        mday=pl.col("date").dt.day().cast(pl.Int8),
        event_name=pl.col("event_name_1").rank("dense").fill_null(0).cast(pl.Int32),
        event_type=pl.col("event_type_1").rank("dense").fill_null(0).cast(pl.Int32),
        snap_CA="snap_CA", snap_TX="snap_TX", snap_WI="snap_WI",
    )


def causal_stockout_flags(frame: pl.DataFrame) -> pl.Series:
    """
    Probable-stockout flag per (series, day), using only data up to that day.

    Same rule as src/diagnostics.zero_runs (P = p_zero ** run length below
    STOCKOUT_MAX_PROBABILITY, run of at least STOCKOUT_MIN_RUN days, with p_zero the
    share of zero days in the window before the run starts), but the run length is
    the length so far. The first days of a stockout stay unflagged until the run
    becomes unlikely, as they would in a daily production run.
    frame: sorted by series_idx, d, with columns y (null after the origin) and active.
    """
    is_zero = (pl.col("active") & (pl.col("y") == 0)).fill_null(False)
    flags = frame.select(
        "series_idx",
        is_zero=is_zero,
        p_zero=pl.when(pl.col("active")).then(is_zero.cast(pl.Float32))
        .rolling_mean(window_size=config.STOCKOUT_RATE_WINDOW, min_samples=28)
        .shift(1).over("series_idx"),
    ).with_columns(
        run_id=(pl.col("is_zero") != pl.col("is_zero").shift(1)).fill_null(True).cum_sum().over("series_idx")
    ).with_columns(
        run_pos=pl.int_range(1, pl.len() + 1).over("series_idx", "run_id"),
        p_start=pl.col("p_zero").first().over("series_idx", "run_id"),
    )
    return flags.select(
        (pl.col("is_zero") & (pl.col("run_pos") >= config.STOCKOUT_MIN_RUN)
         & (pl.col("p_start").pow(pl.col("run_pos")) < config.STOCKOUT_MAX_PROBABILITY)).fill_null(False)
    ).to_series()


def trend_tables(sales: pl.DataFrame, series: pl.DataFrame, origin: int) -> dict:
    """
    Recent trends of aggregate sales, as of each day (not yet shifted):
    store x category, category (all stores) and item (all stores).

    Built once per origin from observed sales up to the origin, then joined into
    every partition. In Spark this is one small aggregation step plus a broadcast
    join, so partitions stay independent even when a feature spans several of them.
    """
    base = (
        sales.lazy().filter(pl.col("d") <= origin)
        .join(series.lazy().select("series_idx", "store_id", "cat_id", "item_id"), on="series_idx")
    )
    tables = {}
    for name, keys in {"sc": ["store_id", "cat_id"], "cat": ["cat_id"], "item": ["item_id"]}.items():
        daily = base.group_by(*keys, "d").agg(total=pl.col("sales").cast(pl.Float32).sum()).sort(*keys, "d")
        r = {w: pl.col("total").rolling_mean(window_size=w, min_samples=1).over(keys) for w in (7, 28, 182)}
        tables[name] = daily.select(
            *keys, "d",
            **{f"{name}_trend_7_28": r[7] / r[28], f"{name}_trend_28_182": r[28] / r[182]},
        ).collect()
    return tables


def base_frame(sales: pl.DataFrame, codes: pl.DataFrame, calendar: pl.DataFrame, origin: int,
               train_days: int, mask_stockouts: bool) -> pl.DataFrame:
    """
    One partition's rows (the series in `codes`) from the start of the training window
    minus the look-back up to origin + horizon, with the unshifted per-day statistics
    that every horizon block reuses.
    """
    start, end = origin - train_days - LOOKBACK_DAYS, origin + config.HORIZON
    frame = (
        sales.lazy()
        .filter(pl.col("d").is_between(start, end))
        .join(codes.lazy(), on="series_idx")  # inner join keeps only this partition's series
        .sort("series_idx", "d")
        .with_columns(
            y=pl.when(pl.col("d") <= origin).then(pl.col("sales").cast(pl.Float32)),  # no sales after the origin
            # Could the item be bought that day? (listed and launched; launch is only known up to the origin)
            active=pl.col("sell_price").is_not_null() & (pl.col("d") >= pl.col("first_sale_d"))
            & (pl.col("first_sale_d") <= origin),
        )
        .drop("sales")
        .collect()
    )
    stockout = causal_stockout_flags(frame)
    frame = frame.with_columns(stockout=stockout)
    keep = pl.col("active") & ~pl.col("stockout") if mask_stockouts else pl.col("active")
    eff = pl.when(keep).then(pl.col("y"))  # effective sales: demand while the item was available

    price = pl.col("sell_price")
    frame = frame.with_columns(
        eff=eff,
        last_sale_d=pl.when(pl.col("y") > 0).then(pl.col("d")).forward_fill().over("series_idx"),
        # Price plan at the target day, relative to the item's own recent prices
        price_rel_max52w=(price / price.rolling_max(window_size=364, min_samples=1).over("series_idx")),
        price_change_1w=(price / price.shift(7).over("series_idx") - 1),
    ).with_columns(
        *[pl.col("eff").rolling_mean(window_size=w, min_samples=1).over("series_idx").alias(f"rmean_{w}")
          for w in ROLL_WINDOWS],
        rstd_28=pl.col("eff").rolling_std(window_size=28, min_samples=2).over("series_idx"),
        zero_share_28=(pl.col("eff") == 0).cast(pl.Float32).rolling_mean(window_size=28, min_samples=1)
        .over("series_idx"),
    )
    return frame.join(_calendar_features(calendar), on="d", how="left")


def block_features(frame: pl.DataFrame, trends: dict, last: int, scale: bool) -> tuple[pl.DataFrame, list]:
    """
    Shift every sales-based statistic by `last` days (the block's last horizon day) and
    add the trend, price and calendar features. Returns the frame and the feature names.
    """
    s = last
    shifted = {
        **{f"lag_{s + 7 * k}": pl.col("eff").shift(s + 7 * k) for k in range(4)},  # same weekday, last 4 weeks
        **{f"rmean_{w}": pl.col(f"rmean_{w}").shift(s) for w in ROLL_WINDOWS},
        "rstd_28": pl.col("rstd_28").shift(s),
        "zero_share_28": pl.col("zero_share_28").shift(s),
    }
    out = frame.with_columns(
        **{name: expr.over("series_idx") for name, expr in shifted.items()},
        days_since_sale=(pl.col("d") - pl.col("last_sale_d").shift(s).over("series_idx")).cast(pl.Float32),
    ).with_columns(
        wday_mean_4w=pl.mean_horizontal([f"lag_{s + 7 * k}" for k in range(4)]),
        snap=pl.when(pl.col("state_id") == "CA").then("snap_CA")
        .when(pl.col("state_id") == "TX").then("snap_TX").otherwise("snap_WI"),
    )
    # Weekday profile: how this weekday compares with the series' average day
    out = out.with_columns(wday_ratio=pl.col("wday_mean_4w") / pl.col("rmean_28"))

    # Trends, shifted by the same s: the value known on day t - s
    for name, table in trends.items():
        keys = [c for c in table.columns if c.endswith("_id")]
        cols = [c for c in table.columns if c.startswith(f"{name}_trend")]
        shifted_table = table.with_columns(pl.col("d") + s).with_columns(pl.col("d").cast(pl.Int16))
        out = out.join(shifted_table.select(*keys, "d", *cols), on=[*keys, "d"], how="left")

    sales_cols = [*[f"lag_{s + 7 * k}" for k in range(4)], *[f"rmean_{w}" for w in ROLL_WINDOWS], "rstd_28",
                  "wday_mean_4w"]
    if scale:
        # Recent in-stock mean as the series' level; floor avoids huge ratios for near-dead items
        out = out.with_columns(
            scale=pl.coalesce("rmean_56", "rmean_182").fill_null(config.SCALE_FLOOR).clip(lower_bound=config.SCALE_FLOOR)
        ).with_columns([(pl.col(c) / pl.col("scale")).alias(c) for c in sales_cols])
    else:
        out = out.with_columns(scale=pl.lit(1.0, dtype=pl.Float32))

    features = [
        *sales_cols, "zero_share_28", "days_since_sale", "wday_ratio",
        "sell_price", "price_rel_max52w", "price_change_1w",
        "wday", "month", "mday", "event_name", "event_type", "snap",
        *[c for t in trends.values() for c in t.columns if c.endswith(("_7_28", "_28_182"))],
        *CATEGORICAL[:3],
    ]
    if scale:
        features.append("scale")  # the level itself, so the model still knows big from small items
    return out, features
