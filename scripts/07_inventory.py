"""
Week 4: inventory simulation on the saved forecasts.

For every model, origin and target quantile tau, run the same order-up-to policy
(src/inventory.py) on all 30,490 item x store series and record the fill rate and the
average stock value. Sweeping tau traces each model's stock vs service curve; the
horizontal gap between two curves at a given fill rate is the stock a better forecast
saves, which turns forecast accuracy into money.

Outputs
- inventory_curves.csv         model x tau: fill rate, stock value (mean of 4 origins)
- inventory_at_service.csv     stock needed per model at 90/95/98% fill rate
- value of one WAPE point      stock saved per point of item x store x day WAPE
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src import config
from src.backtest import load_forecast
from src.data import load_sales, load_series
from src.inventory import LEAD_TIME, PROTECTION, simulate, window_sums
from src.plotting import SERIES_COLORS, TEXT, TEXT_MUTED, save_figure
from src.probabilistic import TAUS, block_of, demand_classes, fit_quantiles, predict_quantiles

MODELS = ["weekday moving average 4w", "LightGBM", "LightGBM masked target"]
CALIBRATION_ORIGIN = config.ORIGINS[0] - config.HORIZON
GROUPS = ["block", "demand_class"]
SWEEP = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 0.995]
SERVICE_TARGETS = [0.90, 0.95, 0.98]
HOLDING_RATE = 0.25  # yearly cost of holding stock, share of its value (capital, space, shrink): an assumption


def print_table(df: pl.DataFrame, name: str) -> None:
    df.write_csv(config.OUTPUT_DIR / f"{name}.csv")
    with pl.Config(tbl_rows=80, tbl_cols=20, tbl_width_chars=200, float_precision=3):
        print(df)


def windows(sales: pl.DataFrame, classes: pl.DataFrame, model: str, origin: int) -> pl.DataFrame:
    """P-day sums of forecast and actual for every order day, with block and demand class."""
    actual = sales.filter(pl.col("d").is_between(origin + 1, origin + config.HORIZON)) \
        .select("series_idx", "d", y=pl.col("sales").cast(pl.Float64))
    df = actual.join(load_forecast(model, origin).select("series_idx", "d", pl.col("yhat").cast(pl.Float64)),
                     on=["series_idx", "d"], how="left").with_columns(pl.col("yhat").fill_null(0))
    return window_sums(df, origin).with_columns(block=block_of(pl.col("h"))).join(classes, on="series_idx")


def main() -> None:
    sales, series = load_sales(), load_series()
    n = series.height
    origins = [CALIBRATION_ORIGIN, *config.ORIGINS]
    classes = {o: demand_classes(sales, series, o) for o in origins}
    models = [m for m in MODELS
              if all((config.OUTPUT_DIR / "forecasts" / m.replace(" ", "_") / f"{o}.parquet").exists() for o in origins)]
    print(f"Lead time {LEAD_TIME} days, protection period {PROTECTION} days. Models: {models}")

    rows = []
    for origin in config.ORIGINS:
        demand = (sales.filter(pl.col("d").is_between(origin + 1, origin + config.HORIZON))
                  .sort("series_idx", "d")["sales"].to_numpy().reshape(n, config.HORIZON).astype(np.float64))
        # Stock valued at the last known shelf price (recent mean when the item had no price that day)
        price = (sales.filter(pl.col("d").is_between(origin - 27, origin)).group_by("series_idx")
                 .agg(pl.col("sell_price").drop_nulls().last()).sort("series_idx")["sell_price"]
                 .fill_null(0).to_numpy())
        for model in models:
            win = {o: windows(sales, classes[o], model, o) for o in origins if o <= origin}
            calib = pl.concat([win[o] for o in win if o + config.HORIZON <= origin])
            edges, table = fit_quantiles(calib, GROUPS, taus=SWEEP)
            test = predict_quantiles(win[origin], edges, table, GROUPS).sort("series_idx", "t")
            for tau in SWEEP:
                levels = test[f"q_{tau}"].fill_null(0).to_numpy().reshape(n, -1)
                result = simulate(demand, levels, price)
                rows.append({"model": model, "origin": origin, "tau": tau, **result})
            print(f"  origin {origin} | {model}: done")

    curves = pl.DataFrame(rows).group_by("model", "tau").agg(
        pl.col("fill_rate").mean(), pl.col("avg_stock_value").mean(), pl.col("lost_sales_value_per_day").mean()
    ).sort("model", "tau")
    print("\nStock vs service (mean of 4 origins; stock in $ at shelf price, 10 stores)")
    print_table(curves, "inventory_curves")

    at_service = []
    for model, part in curves.group_by("model", maintain_order=True):
        part = part.sort("fill_rate")
        for target in SERVICE_TARGETS:
            stock = float(np.interp(target, part["fill_rate"].to_numpy(), part["avg_stock_value"].to_numpy(),
                                    left=np.nan, right=np.nan))
            at_service.append({"model": model[0], "fill_rate": target, "stock_value": stock})
    at_service = pl.DataFrame(at_service)
    print("\nStock needed for a given fill rate (interpolated; null = outside the simulated range)")
    print_table(at_service.pivot(on="fill_rate", index="model", values="stock_value"), "inventory_at_service")

    wape_path = config.OUTPUT_DIR / "lightgbm_summary.csv"
    if wape_path.exists() and {"weekday moving average 4w", "LightGBM"} <= set(models):
        wape = pl.read_csv(wape_path).select("model", "wape_item_store_day")
        get = lambda df, m, c: df.filter(pl.col("model") == m)[c][0]  # noqa: E731
        d_wape = 100 * (get(wape, "weekday moving average 4w", "wape_item_store_day")
                        - get(wape, "LightGBM", "wape_item_store_day"))
        value = []
        for target in SERVICE_TARGETS:
            part = at_service.filter(pl.col("fill_rate") == target)
            saved = get(part, "weekday moving average 4w", "stock_value") - get(part, "LightGBM", "stock_value")
            value.append({"fill_rate": target, "wape_points_gained": d_wape, "stock_saved": saved,
                          "stock_saved_per_wape_point": saved / d_wape,
                          "yearly_holding_cost_saved": saved * HOLDING_RATE,
                          "yearly_holding_cost_saved_per_store": saved * HOLDING_RATE / 10})
        print(f"\nValue of the forecast improvement (holding cost {HOLDING_RATE:.0%} of stock value per year)")
        print_table(pl.DataFrame(value), "inventory_value_of_accuracy")
    plot_curves(curves)


def plot_curves(curves: pl.DataFrame) -> None:
    # Same colour per model in every report figure: baseline grey, LightGBM blue, masked target orange
    styles = {"weekday moving average 4w": TEXT_MUTED, "LightGBM": SERIES_COLORS[0],
              "LightGBM masked target": SERIES_COLORS[1]}
    fig, ax = plt.subplots(figsize=(7, 4))
    for model, color in styles.items():
        part = curves.filter(pl.col("model") == model).sort("tau")
        if part.height == 0:
            continue
        ax.plot(part["avg_stock_value"] / 1000, part["fill_rate"] * 100, color=color, linewidth=2, marker="o",
                markersize=5, markeredgecolor="white", markeredgewidth=1, label=model)
    # The curves run within a point of each other at high fill rates, so direct labels collide: legend instead
    ax.legend(loc="center right", fontsize=8, labelcolor=TEXT)
    ax.set_xlabel("average stock on hand, $ thousand at shelf price (10 stores)")
    ax.set_ylabel("fill rate, % of units sold")
    ax.set_title("Stock vs service under the same order-up-to policy")
    ax.annotate("each point: one target quantile, 0.5 to 0.995", (0.98, 0.04), xycoords="axes fraction",
                color=TEXT_MUTED, fontsize=8, ha="right")
    save_figure(fig, "inventory_stock_vs_service")


if __name__ == "__main__":
    main()
