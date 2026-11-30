"""
Week 1 baselines: how good is "simple"? Every later model has to beat these on
the same rolling-origin backtest (4 origins x 28 days, WRMSSE over 12 levels).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import polars as pl

from src import config
from src.backtest import run_backtest
from src.baselines import BASELINES
from src.data import load_sales, load_series
from src.plotting import SERIES_COLORS, TEXT, TEXT_MUTED, save_figure


def print_table(df: pl.DataFrame, name: str) -> None:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.write_csv(config.OUTPUT_DIR / f"{name}.csv")
    with pl.Config(tbl_rows=60, tbl_cols=20, tbl_width_chars=200, float_precision=3):
        print(df)


def plot_model_comparison(summary: pl.DataFrame) -> None:
    """Mean WRMSSE per model with the range across the 4 origins."""
    stats = summary.group_by("model").agg(
        mean=pl.col("wrmsse").mean(), low=pl.col("wrmsse").min(), high=pl.col("wrmsse").max()
    ).sort("mean", descending=True)
    fig, ax = plt.subplots(figsize=(7, 3))
    y = range(stats.height)
    ax.hlines(y, stats["low"], stats["high"], color=SERIES_COLORS[0], linewidth=2)
    ax.scatter(stats["mean"], y, color=SERIES_COLORS[0], s=60, zorder=3, edgecolor="white", linewidth=1.5)
    for yi, mean in zip(y, stats["mean"]):
        ax.annotate(f"{mean:.3f}", (mean, yi), xytext=(0, 8), textcoords="offset points", ha="center",
                    color=TEXT, fontsize=9)
    ax.set_yticks(list(y), stats["model"].to_list())
    ax.set_ylim(-0.6, stats.height - 0.3)
    ax.set_xlabel("WRMSSE (lower is better) - mean and range over 4 origins")
    ax.grid(axis="y", visible=False)
    ax.set_title("Baselines: a weekly pattern matters more than the method", pad=12)
    save_figure(fig, "baselines_wrmsse")


def plot_horizon(by_week: pl.DataFrame) -> None:
    """How error grows with the horizon week, per model."""
    stats = by_week.group_by("model", "week").agg(pl.col("wrmsse").mean()).sort("week")
    order = stats.group_by("model").agg(pl.col("wrmsse").mean()).sort("wrmsse")["model"].to_list()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for model, color in zip(order, SERIES_COLORS):
        part = stats.filter(pl.col("model") == model)
        ax.plot(part["week"], part["wrmsse"], color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=model)
    ax.set_xticks([1, 2, 3, 4], ["week 1", "week 2", "week 3", "week 4"])
    ax.set_ylabel("WRMSSE")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Error by horizon week")
    save_figure(fig, "baselines_by_horizon_week")


def main() -> None:
    sales, series = load_sales(), load_series()
    print(f"Backtest origins: {config.ORIGINS} (each followed by {config.HORIZON} days)")
    results = run_backtest(sales, series, BASELINES)
    summary, by_level, by_week = results["summary"], results["wrmsse_levels"], results["wrmsse_weeks"]

    print("\nWRMSSE by model (mean over origins)")
    print_table(
        summary.group_by("model").agg(
            wrmsse_mean=pl.col("wrmsse").mean(), wrmsse_min=pl.col("wrmsse").min(),
            wrmsse_max=pl.col("wrmsse").max(), wape_item_store_day=pl.col("wape_item_store_day").mean(),
            bias_mean=pl.col("bias").mean(), seconds=pl.col("seconds").mean(),
        ).sort("wrmsse_mean"),
        "baselines_summary",
    )
    print("\nWRMSSE by model and origin")
    print_table(summary.pivot(on="origin", index="model", values="wrmsse").sort("model"), "baselines_by_origin")
    print("\nWRMSSE by hierarchy level (mean over origins; 1 = total, 12 = item x store)")
    print_table(
        by_level.group_by("model", "level").agg(pl.col("wrmsse").mean())
        .pivot(on="model", index="level", values="wrmsse").sort("level"),
        "baselines_by_level",
    )
    print("\nWAPE at business levels (mean over origins; share of units sold)")
    print_table(
        results["wape"].group_by("model", "level").agg(pl.col("wape").mean())
        .pivot(on="level", index="model", values="wape")
        .select("model", "item x store x day", "store x day", "item x state x week", "store x week")
        .sort("item x store x day"),
        "baselines_wape",
    )
    print("\nBias (forecast / actual - 1; mean over origins)")
    print_table(
        results["bias"].group_by("model", "segment").agg(pl.col("bias").mean())
        .pivot(on="model", index="segment", values="bias").sort("segment"),
        "baselines_bias",
    )
    plot_model_comparison(summary)
    plot_horizon(by_week)


if __name__ == "__main__":
    main()
