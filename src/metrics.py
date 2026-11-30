"""
WRMSSE: the official M5 accuracy metric, computed over the 12 levels of the
product x location hierarchy, plus simple bias and horizon diagnostics.

For each aggregated series at each level:
  RMSSE = sqrt( mean over the horizon of (actual - forecast)^2 / scale )
  scale = mean squared one-day change of that series in the training history
          (from its first non-zero sale), i.e. the error of a naive forecast
  weight = its share of dollar sales in the last 28 training days
WRMSSE = mean over the 12 levels of the weighted sum of RMSSE.
"""
import polars as pl

LEVELS = {
    1: [],  # total
    2: ["state_id"],
    3: ["store_id"],
    4: ["cat_id"],
    5: ["dept_id"],
    6: ["state_id", "cat_id"],
    7: ["state_id", "dept_id"],
    8: ["store_id", "cat_id"],
    9: ["store_id", "dept_id"],
    10: ["item_id"],
    11: ["item_id", "state_id"],
    12: ["item_id", "store_id"],  # one series per item x store
}


def level_mapping(series: pl.DataFrame) -> pl.DataFrame:
    """series_idx -> integer group id at each level (columns g1 ... g12)."""
    mapping = series.select("series_idx")
    for level, keys in LEVELS.items():
        if not keys:
            mapping = mapping.with_columns(pl.lit(0, dtype=pl.UInt32).alias(f"g{level}"))
        else:
            codes = series.select(pl.struct(keys).rank("dense").cast(pl.UInt32).alias(f"g{level}"))
            mapping = mapping.with_columns(codes)
    return mapping


class WRMSSEEvaluator:
    """
    Precomputes scales and weights for one forecast origin, then scores any number
    of forecasts for the 28 days after it.
    """

    def __init__(self, train: pl.DataFrame, series: pl.DataFrame, weight_days: int = 28):
        self.mapping = level_mapping(series)
        cutoff = train["d"].max()
        base = train.lazy().select(
            "series_idx", "d",
            y=pl.col("sales").cast(pl.Float32),
            dollars=pl.col("sales").cast(pl.Float32) * pl.col("sell_price").fill_null(0),
        )

        self.scales, self.weights = {}, {}
        for level in LEVELS:
            g = f"g{level}"
            # Aggregate one level at a time (lazy) so memory stays flat at 16M+ series
            agg = (
                base.join(self.mapping.lazy().select("series_idx", g), on="series_idx")
                .group_by(g, "d").agg(pl.col("y").sum(), pl.col("dollars").sum())
                .sort(g, "d")
                .collect()
            )

            # Scale: mean squared day-to-day change from the first non-zero day
            first_sale = agg.filter(pl.col("y") > 0).group_by(g).agg(pl.col("d").min().alias("first_d"))
            diffs = (
                agg.join(first_sale, on=g).filter(pl.col("d") >= pl.col("first_d"))
                .with_columns(diff=pl.col("y").cast(pl.Float64).diff().over(g))
            )
            self.scales[level] = diffs.group_by(g).agg(scale=(pl.col("diff") ** 2).mean())

            # Weight: share of dollar sales in the last 28 training days
            recent = agg.filter(pl.col("d") > cutoff - weight_days).group_by(g).agg(pl.col("dollars").sum())
            self.weights[level] = recent.with_columns(weight=pl.col("dollars") / pl.col("dollars").sum()).drop("dollars")

    def level_rmsse(self, forecast: pl.DataFrame, actual: pl.DataFrame, days=None) -> pl.DataFrame:
        """Weighted RMSSE per level. forecast: series_idx, d, yhat; actual: series_idx, d, sales."""
        joined = actual.select("series_idx", "d", pl.col("sales").cast(pl.Float64)).join(
            forecast.select("series_idx", "d", pl.col("yhat").cast(pl.Float64)), on=["series_idx", "d"], how="left"
        ).with_columns(pl.col("yhat").fill_null(0))
        if days is not None:
            joined = joined.filter(pl.col("d").is_in(days))
        joined = joined.join(self.mapping, on="series_idx")

        rows = []
        for level in LEVELS:
            g = f"g{level}"
            agg = joined.group_by(g, "d").agg(pl.col("sales").sum(), pl.col("yhat").sum())
            mse = agg.group_by(g).agg(mse=((pl.col("sales") - pl.col("yhat")) ** 2).mean())
            scored = mse.join(self.scales[level], on=g).join(self.weights[level], on=g, how="left")
            scored = scored.with_columns(pl.col("weight").fill_null(0)).filter(pl.col("scale") > 0)
            value = scored.select((pl.col("weight") * (pl.col("mse") / pl.col("scale")).sqrt()).sum()).item()
            rows.append({"level": level, "wrmsse": value})
        return pl.DataFrame(rows)

    def score(self, forecast: pl.DataFrame, actual: pl.DataFrame, days=None) -> float:
        """WRMSSE: mean of the 12 level scores."""
        return self.level_rmsse(forecast, actual, days)["wrmsse"].mean()


def total_bias(forecast: pl.DataFrame, actual: pl.DataFrame) -> float:
    """Total forecast over total actual minus 1 (positive = over-forecasting)."""
    return forecast["yhat"].sum() / actual["sales"].cast(pl.Float64).sum() - 1


# ---------------------------------------------------------------
# Business metrics: easy to explain, at the levels where decisions are made
# ---------------------------------------------------------------
# M5 has no warehouses; item x state x week stands in for item x warehouse x week.
BUSINESS_LEVELS = {
    "item x store x day": ["series_idx", "d"],
    "store x day": ["store_id", "d"],
    "item x state x week": ["item_id", "state_id", "week"],
    "store x week": ["store_id", "week"],
}


def _joined(forecast: pl.DataFrame, actual: pl.DataFrame, series: pl.DataFrame, origin: int) -> pl.DataFrame:
    """Actual and forecast side by side, with hierarchy columns and the horizon week (1-4)."""
    return (
        actual.select("series_idx", "d", y=pl.col("sales").cast(pl.Float64))
        .join(forecast.select("series_idx", "d", yhat=pl.col("yhat").cast(pl.Float64)),
              on=["series_idx", "d"], how="left")
        .with_columns(pl.col("yhat").fill_null(0), week=((pl.col("d") - origin - 1) // 7 + 1).cast(pl.Int8))
        .join(series.select("series_idx", "item_id", "store_id", "state_id", "cat_id"), on="series_idx")
    )


def wape_by_level(forecast: pl.DataFrame, actual: pl.DataFrame, series: pl.DataFrame, origin: int) -> pl.DataFrame:
    """
    WAPE = sum |actual - forecast| / sum actual, after aggregating to each business level.
    "WAPE 0.35 at store x day" reads as: the daily store totals are off by 35% of the units sold.
    """
    joined = _joined(forecast, actual, series, origin)
    rows = []
    for name, keys in BUSINESS_LEVELS.items():
        agg = joined.group_by(keys).agg(pl.col("y").sum(), pl.col("yhat").sum())
        wape = agg.select((pl.col("y") - pl.col("yhat")).abs().sum() / pl.col("y").sum()).item()
        rows.append({"level": name, "wape": wape})
    return pl.DataFrame(rows)


def bias_breakdown(forecast: pl.DataFrame, actual: pl.DataFrame, series: pl.DataFrame, origin: int) -> pl.DataFrame:
    """
    Bias = sum forecast / sum actual - 1 (positive = over-forecasting), overall, by
    category and by horizon week. The total is the same at every aggregation level,
    so bias is broken down by segment instead: errors that cancel out in the total
    can still mean too much stock in one category and stockouts in another.
    """
    joined = _joined(forecast, actual, series, origin)
    overall = joined.select(pl.lit("total").alias("segment"), (pl.col("yhat").sum() / pl.col("y").sum() - 1).alias("bias"))
    by_cat = joined.group_by("cat_id").agg((pl.col("yhat").sum() / pl.col("y").sum() - 1).alias("bias")) \
        .select(pl.concat_str(pl.lit("category: "), "cat_id").alias("segment"), "bias")
    by_week = joined.group_by("week").agg((pl.col("yhat").sum() / pl.col("y").sum() - 1).alias("bias")) \
        .select(pl.concat_str(pl.lit("horizon week "), pl.col("week").cast(pl.Utf8)).alias("segment"), "bias")
    return pl.concat([overall, by_cat.sort("segment"), by_week.sort("segment")])
