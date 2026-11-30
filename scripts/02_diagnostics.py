"""
Week 1 diagnostics: how intermittent is demand, and how much of it is hidden by
probable stockouts? Both answers shape the model choices that follow:
  - intermittent series need a loss suited to many zeros (Tweedie, not squared error)
  - zeros caused by stockouts are censored demand, not "no demand"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
import matplotlib.dates
import matplotlib.pyplot as plt
import polars as pl

from src import config
from src.data import load_calendar, load_sales, load_series
from src.diagnostics import active_days, intermittency, max_detectable_zero_share, stockout_day_flags, zero_runs
from src.plotting import SERIES_COLORS, TEXT, TEXT_MUTED, save_figure

CLASS_ORDER = ["smooth", "erratic", "intermittent", "lumpy"]


def print_table(df: pl.DataFrame, name: str) -> None:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.write_csv(config.OUTPUT_DIR / f"{name}.csv")
    with pl.Config(tbl_rows=50, tbl_cols=20, tbl_width_chars=200, float_precision=3):
        print(df)


def plot_demand_classes(classes: pl.DataFrame) -> None:
    """Share of series in each Syntetos-Boylan class, by category (100% stacked bars)."""
    shares = (
        classes.group_by("cat_id", "demand_class").agg(n=pl.len())
        .with_columns(share=pl.col("n") / pl.col("n").sum().over("cat_id"))
        .pivot(on="demand_class", index="cat_id", values="share")
        .fill_null(0)
        .sort("cat_id", descending=True)
    )
    fig, ax = plt.subplots(figsize=(8, 2.8))
    left = [0.0] * shares.height
    for cls, color in zip(CLASS_ORDER, SERIES_COLORS):
        values = shares[cls].to_list() if cls in shares.columns else [0.0] * shares.height
        ax.barh(shares["cat_id"], values, left=left, color=color, edgecolor="white", linewidth=2, label=cls)
        for y, (start, width) in enumerate(zip(left, values)):
            if width >= 0.06:  # label segments wide enough to hold text
                ax.text(start + width / 2, y, f"{width:.0%}", ha="center", va="center", color=TEXT, fontsize=9)
        left = [l + v for l, v in zip(left, values)]
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    ax.set_title("Most item x store series are intermittent or lumpy", pad=26)
    save_figure(fig, "demand_classes_by_category")


def plot_stockout_example(active: pl.DataFrame, runs: pl.DataFrame, calendar: pl.DataFrame,
                          series: pl.DataFrame) -> None:
    """A fast-moving series with a probable-stockout run after which sales come back."""
    candidates = runs.filter(
        pl.col("probable_stockout") & pl.col("length").is_between(10, 30) & (pl.col("rate") > 3)
    )
    # Keep runs followed by a recovery: mean sales in the 14 days after the run at
    # least half the rate before it (a clean "sold out, then restocked" story)
    after = (
        candidates.select("series_idx", "end_d", "rate")
        .join(active.select("series_idx", "d", "sales"), on="series_idx")
        .filter(pl.col("d").is_between(pl.col("end_d") + 1, pl.col("end_d") + 14))
        .group_by("series_idx", "end_d").agg(after_rate=pl.col("sales").cast(pl.Float32).mean(), rate=pl.col("rate").first())
        .filter(pl.col("after_rate") >= 0.5 * pl.col("rate"))
    )
    example = candidates.join(after.select("series_idx", "end_d"), on=["series_idx", "end_d"]).sort("rate", descending=True).head(1)
    if example.is_empty():
        return
    idx, start, end = example["series_idx"][0], example["start_d"][0], example["end_d"][0]
    window = (
        active.filter((pl.col("series_idx") == idx) & pl.col("d").is_between(start - 63, end + 35))
        .join(calendar.select("d", "date"), on="d")
    )
    name = series.filter(pl.col("series_idx") == idx)["id"][0].replace("_evaluation", "")

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(window["date"], window["sales"], color=SERIES_COLORS[0], linewidth=1.5)
    # Shade every probable-stockout run in the window; label the one that was selected
    in_window = runs.filter((pl.col("series_idx") == idx) & pl.col("probable_stockout")
                            & (pl.col("end_d") >= window["d"].min()) & (pl.col("start_d") <= window["d"].max()))
    for run_start, run_end in zip(in_window["start_d"], in_window["end_d"]):
        dates = window.filter(pl.col("d").is_between(run_start, run_end))["date"]
        if len(dates):
            ax.axvspan(dates.min(), dates.max(), color=SERIES_COLORS[1], alpha=0.18, linewidth=0)
    run_dates = window.filter(pl.col("d").is_between(start, end))["date"]
    ax.annotate(f"{example['length'][0]} days at zero\nafter ~{example['rate'][0]:.0f} units/day",
                (run_dates.max(), window["sales"].max() * 0.95), xytext=(6, 0), textcoords="offset points",
                color=TEXT, fontsize=9, va="top")
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
    ax.set_ylabel("Units sold per day")
    ax.set_title(f"A probable stockout: {name}")
    save_figure(fig, "stockout_example")


def main() -> None:
    series = load_series()
    calendar = load_calendar()
    active = active_days(load_sales(), series)
    print(f"Active series-days (listed and launched): {active.height:,}")

    # --- Intermittency -----------------------------------------------------
    print("\nDemand classes (Syntetos-Boylan) by category, share of series")
    classes = intermittency(active, series)
    print_table(
        classes.group_by("cat_id").agg(
            n_series=pl.len(),
            zero_share_median=pl.col("zero_share").median(),
            mean_daily_sales_median=pl.col("mean_sales").median(),
            *[(pl.col("demand_class") == c).mean().alias(c) for c in CLASS_ORDER],
        ).sort("cat_id"),
        "diag_demand_classes",
    )
    plot_demand_classes(classes)

    # --- Probable stockouts -------------------------------------------------
    runs = zero_runs(active)
    flags = stockout_day_flags(runs)
    flags.write_parquet(config.PROCESSED_DIR / "stockout_flags.parquet")

    # Short runs look like operational stockouts; runs longer than 4 weeks look more
    # like the item being off the shelf while still priced, so they are kept apart
    # and their "lost units" are an upper bound.
    flagged = (
        runs.filter(pl.col("probable_stockout"))
        .join(series.select("series_idx", "cat_id"), on="series_idx")
        .with_columns(run_type=pl.when(pl.col("length") <= 28).then(pl.lit("7-28 days")).otherwise(pl.lit("> 28 days")))
    )
    totals = active.join(series.select("series_idx", "cat_id"), on="series_idx").group_by("cat_id").agg(
        active_days=pl.len(), units_sold=pl.col("sales").cast(pl.Int64).sum()
    )
    summary = (
        flagged.group_by("cat_id", "run_type").agg(
            n_runs=pl.len(),
            series_affected=pl.col("series_idx").n_unique(),
            flagged_days=pl.col("length").sum(),
            median_run_days=pl.col("length").median(),
            expected_lost_units=pl.col("expected_lost_units").sum(),
        )
        .join(totals, on="cat_id")
        .join(series.group_by("cat_id").agg(n_series=pl.len()), on="cat_id")
        .with_columns(
            share_series_affected=pl.col("series_affected") / pl.col("n_series"),
            share_of_active_days=pl.col("flagged_days") / pl.col("active_days"),
            lost_units_vs_sold=pl.col("expected_lost_units") / pl.col("units_sold"),
        )
        .select("cat_id", "run_type", "n_runs", "share_series_affected", "median_run_days",
                "share_of_active_days", "lost_units_vs_sold")
        .sort("cat_id", "run_type", descending=[False, True])
    )
    print(f"\nProbable stockouts (zero runs >= {config.STOCKOUT_MIN_RUN} days with P < "
          f"{config.STOCKOUT_MAX_PROBABILITY}; detectable only for items with zero sales on < "
          f"{max_detectable_zero_share():.0%} of recent days)")
    print_table(summary, "diag_probable_stockouts")
    plot_stockout_example(active, runs, calendar, series)


if __name__ == "__main__":
    main()
