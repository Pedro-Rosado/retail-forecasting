"""
Week 3: quantile forecasts at item x store x day with conformal calibration by horizon
block and demand class, built on the saved point forecasts of 05_lightgbm.py.

For each test origin the calibration set is every earlier origin (including the extra
origin 1801, run only for calibration), so origin 1829 is calibrated on 1 window and
origin 1913 on 4. Reported for every model with saved forecasts:
  coverage  share of actual sales at or below the tau-quantile, P(y <= q), and strictly
            below it, P(y < q). For integer sales a quantile is calibrated when
            P(y < q) <= tau <= P(y <= q).
  pinball   quantile loss / mean actual sales (scale-free)
against an uncalibrated Poisson quantile around the same point forecast.

Only days with a planned price are scored: an unlisted item has a forecast of zero and
zero sales, which would inflate coverage for free.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import polars as pl

from src import config
from src.backtest import load_forecast
from src.data import load_sales, load_series
from src.plotting import SERIES_COLORS, TEXT, TEXT_MUTED, save_figure
from src.probabilistic import TAUS, block_of, demand_classes, fit_quantiles, pinball, poisson_quantiles, \
    predict_quantiles

MODELS = ["weekday moving average 4w", "LightGBM", "LightGBM masked target"]
CALIBRATION_ORIGIN = config.ORIGINS[0] - config.HORIZON  # 1801
GROUPS = ["block", "demand_class"]


def print_table(df: pl.DataFrame, name: str) -> None:
    df.write_csv(config.OUTPUT_DIR / f"{name}.csv")
    with pl.Config(tbl_rows=80, tbl_cols=20, tbl_width_chars=200, float_precision=3):
        print(df)


def scored_rows(sales: pl.DataFrame, classes: pl.DataFrame, model: str, origin: int) -> pl.DataFrame:
    """Forecast, actual, horizon block and demand class for the priced days after the origin."""
    actual = sales.filter(pl.col("d").is_between(origin + 1, origin + config.HORIZON) & pl.col("sell_price").is_not_null())
    return (
        actual.select("series_idx", "d", y=pl.col("sales").cast(pl.Float64))
        .join(load_forecast(model, origin).select("series_idx", "d", pl.col("yhat").cast(pl.Float64)),
              on=["series_idx", "d"], how="left")
        .with_columns(pl.col("yhat").fill_null(0), block=block_of(pl.col("d") - origin), origin=pl.lit(origin))
        .join(classes, on="series_idx")
    )


def evaluate(rows: pl.DataFrame, method: str) -> list:
    out = []
    mean_y = rows["y"].mean()
    for t in TAUS:
        q = pl.col(f"q_{t}")
        out.append(rows.select(
            pl.lit(method).alias("method"), pl.lit(t).alias("tau"),
            # Sales are integers with many zeros, so P(y <= q) jumps: a quantile is calibrated
            # when P(y < q) <= tau <= P(y <= q). Both sides are reported.
            coverage=(pl.col("y") <= q).mean(), coverage_strict=(pl.col("y") < q).mean(),
            pinball=pinball(pl.col("y"), q, t).mean() / mean_y,
        ))
    return out


def main() -> None:
    sales, series = load_sales(), load_series()
    origins = [CALIBRATION_ORIGIN, *config.ORIGINS]
    classes = {o: demand_classes(sales, series, o) for o in origins}
    models = [m for m in MODELS
              if all((config.OUTPUT_DIR / "forecasts" / m.replace(" ", "_") / f"{o}.parquet").exists() for o in origins)]
    print(f"Models with forecasts at all origins {origins}: {models}")

    results, by_group = [], []
    for model in models:
        rows = {o: scored_rows(sales, classes[o], model, o) for o in origins}
        for origin in config.ORIGINS:
            calib = pl.concat([rows[o] for o in origins if o + config.HORIZON <= origin])
            edges, table = fit_quantiles(calib, GROUPS)
            test = predict_quantiles(rows[origin], edges, table, GROUPS)
            poisson = rows[origin].with_columns(
                **{k: pl.Series(v) for k, v in poisson_quantiles(rows[origin]["yhat"].to_numpy()).items()})
            for frame in evaluate(test, "conformal") + evaluate(poisson, "Poisson"):
                results.append(frame.with_columns(model=pl.lit(model), origin=pl.lit(origin)))
            for method, frame in [("conformal", test), ("Poisson", poisson)]:
                by_group.append(frame.group_by(GROUPS).agg(
                    n=pl.len(), cov_90=(pl.col("y") <= pl.col("q_0.9")).mean(),
                    cov_95=(pl.col("y") <= pl.col("q_0.95")).mean(),
                ).with_columns(model=pl.lit(model), method=pl.lit(method), origin=pl.lit(origin)))
        print(f"  {model}: done")

    results = pl.concat(results)
    summary = results.group_by("model", "method", "tau").agg(pl.col("coverage").mean(), pl.col("coverage_strict").mean(), pl.col("pinball").mean()) \
        .sort("model", "method", "tau")
    print("\nCoverage and scaled pinball loss (mean over the 4 test origins)")
    print_table(summary, "quantiles_summary")
    print("\nCoverage of the 90% and 95% quantiles by horizon block and demand class")
    print_table(
        pl.concat(by_group).group_by("model", "method", *GROUPS).agg(
            pl.col("n").sum(), pl.col("cov_90").mean(), pl.col("cov_95").mean()
        ).sort("model", "method", *GROUPS),
        "quantiles_by_group",
    )
    print("\nCoverage of the 95% quantile by origin (conformal): later origins have more calibration data")
    print_table(results.filter((pl.col("method") == "conformal") & (pl.col("tau") == 0.95))
                .pivot(on="origin", index="model", values="coverage"), "quantiles_by_origin")
    plot_calibration(summary)


def plot_calibration(summary: pl.DataFrame) -> None:
    """Observed vs nominal coverage, conformal vs Poisson, for the main model."""
    model = "LightGBM" if "LightGBM" in summary["model"].to_list() else summary["model"][0]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot([0.45, 1], [0.45, 1], color=TEXT_MUTED, linewidth=1, linestyle="--")
    ax.annotate("perfect calibration", (0.62, 0.6), color=TEXT_MUTED, fontsize=8, rotation=33)
    for (method, color) in [("conformal", SERIES_COLORS[0]), ("Poisson", SERIES_COLORS[1])]:
        part = summary.filter((pl.col("model") == model) & (pl.col("method") == method)).sort("tau")
        ax.plot(part["tau"], part["coverage"], color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(method, (part["tau"][-1], part["coverage"][-1]), xytext=(6, 0), textcoords="offset points",
                    color=TEXT, fontsize=9, va="center")
    ax.set_xlabel("nominal quantile (tau)")
    ax.set_ylabel("observed coverage")
    ax.set_xlim(0.45, 1.06)
    # Integer sales: P(y <= q) sits above tau by construction, so "on target" means close to the line
    # from above; Poisson falls below it at high tau (too few units covered).
    ax.set_title(f"{model}: conformal covers at least tau, Poisson falls short at high tau")
    save_figure(fig, "quantile_calibration")


if __name__ == "__main__":
    main()
