"""
Week 2: global LightGBM models at item x store x day, scored on the same 4 origins
as the baselines and compared with the best baseline (weekday moving average 4w).

Variants (each one changes a single thing against "LightGBM"):
  LightGBM                 per category, Tweedie, stockout days masked in the features
  LightGBM no masking      stockout zeros kept in the features (ablation of the masking)
  LightGBM + scaling       target and sales features divided by the recent in-stock mean
  LightGBM store x cat     one model per store x category instead of per category
  LightGBM masked target   probable-stockout days also dropped from the training rows
                           (learns demand, not sales; studied in the week 4 simulation)

Usage:
  python scripts/05_lightgbm.py                          # all variants, all origins (several hours)
  python scripts/05_lightgbm.py --models lgbm --origins 1829
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl

from src import config
from src.runtime import keep_awake
from src.backtest import run_backtest, saving
from src.baselines import weekday_moving_average
from src.data import load_calendar, load_sales, load_series
from src.lgbm import make_lgbm

VARIANTS = {
    "lgbm": ("LightGBM", {}),
    "nomask": ("LightGBM no masking", {"mask_stockouts": False}),
    "scaled": ("LightGBM + scaling", {"scale": True}),
    "storecat": ("LightGBM store x cat", {"partition": "store x category"}),
    "masktarget": ("LightGBM masked target", {"mask_target": True}),
}


def print_table(df: pl.DataFrame, name: str) -> None:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.write_csv(config.OUTPUT_DIR / f"{name}.csv")
    with pl.Config(tbl_rows=80, tbl_cols=20, tbl_width_chars=200, float_precision=3):
        print(df)


def main() -> None:
    keep_awake()
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--origins", nargs="+", type=int, default=config.ORIGINS)
    parser.add_argument("--tag", default="lightgbm", help="prefix of the output files")
    parser.add_argument("--default-params", action="store_true", help="ignore outputs/lgbm_best_params.json")
    args = parser.parse_args()

    # Tuned hyperparameters (from the tuning script, fitted before the first origin), if available
    tuned, rounds = {}, config.NUM_BOOST_ROUND
    best_path = config.OUTPUT_DIR / "lgbm_best_params.json"
    if best_path.exists() and not args.default_params:
        tuned = json.loads(best_path.read_text())
        rounds = tuned.pop("num_boost_round", rounds)
        print(f"Using tuned parameters: {tuned}, {rounds} rounds")

    sales, series, calendar = load_sales(), load_series(), load_calendar()
    log, importance = [], []
    baseline = "weekday moving average 4w"
    models = {baseline: saving(weekday_moving_average, baseline)}
    for key in args.models:
        name, options = VARIANTS[key]
        model_log, model_imp = [], []
        log.append((name, model_log))
        importance.append((name, model_imp))
        models[name] = saving(make_lgbm(sales, series, calendar, params=tuned, num_boost_round=rounds,
                                        log=model_log, importance=model_imp, **options), name)

    print(f"Backtest origins: {args.origins}")
    results = run_backtest(sales, series, models, origins=args.origins)
    summary = results["summary"]
    tag = args.tag

    print("\nSummary (mean over origins)")
    print_table(
        summary.group_by("model").agg(
            wrmsse=pl.col("wrmsse").mean(), wrmsse_min=pl.col("wrmsse").min(), wrmsse_max=pl.col("wrmsse").max(),
            wape_item_store_day=pl.col("wape_item_store_day").mean(), bias=pl.col("bias").mean(),
            minutes_per_origin=pl.col("seconds").mean() / 60,
        ).sort("wrmsse"),
        f"{tag}_summary",
    )
    print("\nWRMSSE by origin")
    print_table(summary.pivot(on="origin", index="model", values="wrmsse").sort("model"), f"{tag}_by_origin")
    print("\nWRMSSE by hierarchy level (1 = total, 12 = item x store)")
    print_table(
        results["wrmsse_levels"].group_by("model", "level").agg(pl.col("wrmsse").mean())
        .pivot(on="model", index="level", values="wrmsse").sort("level"),
        f"{tag}_by_level",
    )
    print("\nWRMSSE by horizon week")
    print_table(
        results["wrmsse_weeks"].group_by("model", "week").agg(pl.col("wrmsse").mean())
        .pivot(on="week", index="model", values="wrmsse").sort("model"),
        f"{tag}_by_week",
    )
    print("\nWAPE at business levels")
    print_table(
        results["wape"].group_by("model", "level").agg(pl.col("wape").mean())
        .pivot(on="level", index="model", values="wape")
        .select("model", "item x store x day", "store x day", "item x state x week", "store x week")
        .sort("item x store x day"),
        f"{tag}_wape",
    )
    print("\nBias (forecast / actual - 1)")
    print_table(
        results["bias"].group_by("model", "segment").agg(pl.col("bias").mean())
        .pivot(on="model", index="segment", values="bias").sort("segment"),
        f"{tag}_bias",
    )
    if log:
        print("\nTraining cost per partition x block (mean over origins; LightGBM variants in run order)")
        # log and importance hold (model name, list of row dicts) per variant: flatten with a model column
        timings = pl.DataFrame([{"model": name, **row} for name, rows in log for row in rows])
        timings.write_csv(config.OUTPUT_DIR / f"{tag}_timings.csv")
        print_table(
            timings.group_by("model", "partition", "block", maintain_order=True).agg(
                pl.col("train_rows").mean(), pl.col("feature_seconds").mean(),
                pl.col("fit_seconds").mean(), pl.col("predict_seconds").mean(),
            ),
            f"{tag}_timings_mean",
        )
        imp = pl.DataFrame([{"model": name, **row} for name, rows in importance for row in rows])
        imp.write_csv(config.OUTPUT_DIR / f"{tag}_importance.csv")
        print("\nTop features by share of gain (all fits)")
        print_table(
            imp.filter(pl.col("model") == imp["model"][0]).group_by("feature").agg(pl.col("gain").sum())
            .with_columns(share=pl.col("gain") / pl.col("gain").sum()).sort("share", descending=True)
            .head(20).drop("gain"),
            f"{tag}_importance_top",
        )


if __name__ == "__main__":
    main()
