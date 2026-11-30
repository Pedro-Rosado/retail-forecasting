"""Load the M5 files and reshape them into compact long-format tables."""
import hashlib
import io
import urllib.request
import zipfile

import polars as pl

from src import config

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


# ---------------------------------------------------------------
# Download
# ---------------------------------------------------------------
def download_m5() -> None:
    """Download the M5 files from the public mirror, check the checksum and unzip them."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading M5 (48 MB)...")
    payload = urllib.request.urlopen(config.M5_URL, timeout=300).read()
    checksum = hashlib.md5(payload).hexdigest()
    if checksum != config.M5_MD5:
        raise ValueError(f"Checksum mismatch: got {checksum}, expected {config.M5_MD5}")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(config.RAW_DIR)
    print(f"Extracted to {config.RAW_DIR}")


# ---------------------------------------------------------------
# Reshape
# ---------------------------------------------------------------
def build_series_table(sales_wide: pl.DataFrame) -> pl.DataFrame:
    """One row per item x store, with its hierarchy and a compact integer key."""
    return (
        sales_wide.select(ID_COLS)
        .with_row_index("series_idx")
        .with_columns(pl.col("series_idx").cast(pl.UInt16))
    )


def build_calendar(calendar_raw: pl.DataFrame) -> pl.DataFrame:
    """Calendar keyed by the integer day number d (1 = 2011-01-29)."""
    return calendar_raw.with_columns(
        pl.col("d").str.slice(2).cast(pl.Int16),
        pl.col("date").str.to_date(),
        pl.col("wday").cast(pl.Int8),  # 1 = Saturday ... 7 = Friday (M5 convention)
        pl.col("month").cast(pl.Int8),
        pl.col("year").cast(pl.Int16),
        pl.col("snap_CA", "snap_TX", "snap_WI").cast(pl.Int8),
    ).drop("weekday")


def build_sales_long(sales_wide: pl.DataFrame, series: pl.DataFrame, calendar: pl.DataFrame,
                     prices_raw: pl.DataFrame) -> pl.DataFrame:
    """
    One row per series x day with units sold and the week's shelf price.

    sell_price is null when the item was not on sale in that store that week
    (not yet launched or delisted). Those days are not "zero demand" and are
    excluded from training and diagnostics.
    """
    long = (
        sales_wide.drop(ID_COLS[1:])
        .unpivot(index="id", variable_name="d", value_name="sales")
        .with_columns(pl.col("d").str.slice(2).cast(pl.Int16), pl.col("sales").cast(pl.Int16))
        .join(series.select("id", "series_idx"), on="id")
        .drop("id")
    )

    # Weekly prices -> daily, keyed by series_idx
    prices = (
        prices_raw.join(series.select("series_idx", "item_id", "store_id"), on=["item_id", "store_id"])
        .select("series_idx", pl.col("wm_yr_wk").cast(pl.Int32), pl.col("sell_price").cast(pl.Float32))
    )
    long = (
        long.join(calendar.select("d", pl.col("wm_yr_wk").cast(pl.Int32)), on="d")
        .join(prices, on=["series_idx", "wm_yr_wk"], how="left")
        .drop("wm_yr_wk")
        .sort("series_idx", "d")
    )
    return long.select("series_idx", "d", "sales", "sell_price")


def add_launch_day(series: pl.DataFrame, sales_long: pl.DataFrame) -> pl.DataFrame:
    """First day with a sale; days before it are pre-launch, not zero demand."""
    first_sale = (
        sales_long.filter(pl.col("sales") > 0)
        .group_by("series_idx")
        .agg(pl.col("d").min().alias("first_sale_d"))
    )
    return series.join(first_sale, on="series_idx", how="left")


def prepare_all() -> None:
    """Build and save series.parquet, calendar.parquet and sales_long.parquet."""
    raw, out = config.RAW_DIR, config.PROCESSED_DIR
    out.mkdir(parents=True, exist_ok=True)

    sales_wide = pl.read_csv(raw / "sales_train_evaluation.csv")
    calendar = build_calendar(pl.read_csv(raw / "calendar.csv"))
    prices_raw = pl.read_csv(raw / "sell_prices.csv")

    series = build_series_table(sales_wide)
    sales_long = build_sales_long(sales_wide, series, calendar, prices_raw)
    series = add_launch_day(series, sales_long)

    series.write_parquet(out / "series.parquet")
    calendar.write_parquet(out / "calendar.parquet")
    sales_long.write_parquet(out / "sales_long.parquet")
    print(f"series: {series.height:,} | days: {calendar.height:,} | sales rows: {sales_long.height:,}")


# ---------------------------------------------------------------
# Loading helpers used by every script
# ---------------------------------------------------------------
def load_series() -> pl.DataFrame:
    return pl.read_parquet(config.PROCESSED_DIR / "series.parquet")


def load_calendar() -> pl.DataFrame:
    return pl.read_parquet(config.PROCESSED_DIR / "calendar.parquet")


def load_sales(max_day: int | None = None) -> pl.DataFrame:
    """Sales in long format, optionally only up to a given day (inclusive)."""
    sales = pl.scan_parquet(config.PROCESSED_DIR / "sales_long.parquet")
    if max_day is not None:
        sales = sales.filter(pl.col("d") <= max_day)
    return sales.collect()
