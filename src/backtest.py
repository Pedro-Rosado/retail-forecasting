"""Rolling-origin backtest: train up to each origin, forecast the next 28 days."""
import time

import polars as pl

from src import config
from src.metrics import WRMSSEEvaluator, bias_breakdown, total_bias, wape_by_level


def split(sales: pl.DataFrame, origin: int, horizon: int = config.HORIZON) -> tuple:
    """Training history up to the origin (inclusive) and the actual sales after it."""
    train = sales.filter(pl.col("d") <= origin)
    actual = sales.filter(pl.col("d").is_between(origin + 1, origin + horizon)).select("series_idx", "d", "sales")
    return train, actual


def saving(model, name: str):
    """
    Wrap a model function so every forecast is also written to
    outputs/forecasts/<name>/<origin>.parquet. Weeks 3 and 4 (quantiles, inventory
    simulation) reuse these forecasts instead of retraining.
    """
    folder = config.OUTPUT_DIR / "forecasts" / name.replace(" ", "_").replace("+", "plus")

    def wrapped(train: pl.DataFrame, origin: int) -> pl.DataFrame:
        forecast = model(train, origin)
        folder.mkdir(parents=True, exist_ok=True)
        forecast.write_parquet(folder / f"{origin}.parquet")
        return forecast

    return wrapped


def load_forecast(name: str, origin: int) -> pl.DataFrame:
    folder = config.OUTPUT_DIR / "forecasts" / name.replace(" ", "_").replace("+", "plus")
    return pl.read_parquet(folder / f"{origin}.parquet")


def run_backtest(sales: pl.DataFrame, series: pl.DataFrame, models: dict,
                 origins: list = config.ORIGINS) -> dict:
    """
    Score every model at every origin.

    models: name -> function(train, origin) returning a DataFrame with
            series_idx, d, yhat for days origin+1 ... origin+28.
    Returns a dict of tables: summary (model x origin), wrmsse_levels, wrmsse_weeks,
    wape (business levels) and bias (overall, by category, by horizon week).
    """
    summary, by_level, by_week, wapes, biases = [], [], [], [], []
    for origin in origins:
        train, actual = split(sales, origin)
        evaluator = WRMSSEEvaluator(train, series)
        weeks = {w: list(range(origin + 7 * (w - 1) + 1, origin + 7 * w + 1)) for w in range(1, config.HORIZON // 7 + 1)}

        for name, model in models.items():
            start = time.time()
            forecast = model(train, origin)
            seconds = time.time() - start

            levels = evaluator.level_rmsse(forecast, actual)
            wape = wape_by_level(forecast, actual, series, origin)
            summary.append({"model": name, "origin": origin, "wrmsse": levels["wrmsse"].mean(),
                            "wape_item_store_day": wape["wape"][0], "bias": total_bias(forecast, actual),
                            "seconds": seconds})
            wapes.append(wape.with_columns(model=pl.lit(name), origin=pl.lit(origin)))
            biases.append(bias_breakdown(forecast, actual, series, origin).with_columns(model=pl.lit(name), origin=pl.lit(origin)))
            by_level.append(levels.with_columns(model=pl.lit(name), origin=pl.lit(origin)))
            for week, days in weeks.items():
                by_week.append({"model": name, "origin": origin, "week": week,
                                "wrmsse": evaluator.score(forecast, actual, days)})
            print(f"  origin {origin} | {name:<28} WRMSSE {summary[-1]['wrmsse']:.3f} ({seconds:.0f}s)")

    return {
        "summary": pl.DataFrame(summary),
        "wrmsse_levels": pl.concat(by_level),
        "wrmsse_weeks": pl.DataFrame(by_week),
        "wape": pl.concat(wapes),
        "bias": pl.concat(biases),
    }
