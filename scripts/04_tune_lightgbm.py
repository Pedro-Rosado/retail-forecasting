"""
Week 2: tune the LightGBM hyperparameters with Optuna, without touching any test window.

The tuning origin is 1801 = first backtest origin (1829) - 28. Training ends at 1801
and validation covers days 1802-1829, so every row used here is part of the training
data of the first backtest origin. All 4 backtest windows stay untouched.

To keep each trial cheap (one full fit takes minutes on a laptop):
- only the middle horizon block (days 8-14) is tuned, one model per category; the best
  parameters are then used for every block;
- each trial trains on a fixed random 30% of the series, so the objective is the
  weighted RMSSE at item x store (WRMSSE level 12) on those series: the aggregate
  levels would compare sampled totals with full-data scales;
- features are built once and reused by every trial.

Usage: python scripts/04_tune_lightgbm.py --trials 25
Writes outputs/lgbm_best_params.json; 05_lightgbm.py uses it when present.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import optuna
import polars as pl

from src import config
from src.runtime import keep_awake
from src.data import load_calendar, load_sales, load_series
from src.features import CATEGORICAL, _codes, base_frame, block_features, trend_tables
from src.lgbm import _train_rows
from src.metrics import WRMSSEEvaluator

TUNING_ORIGIN = config.ORIGINS[0] - config.HORIZON  # 1801
BLOCK = (8, 14)
SAMPLE_SHARE = 0.3


def prepare(sales, series, calendar) -> tuple[list, list]:
    """Train and validation matrices per category, built once for all trials."""
    trends = trend_tables(sales, series, TUNING_ORIGIN)
    parts = []
    sample = _codes(series).sample(fraction=SAMPLE_SHARE, seed=42)
    for (cat,), part in sample.group_by(["cat_id"], maintain_order=True):
        frame = base_frame(sales, part, calendar, TUNING_ORIGIN, config.TRAIN_DAYS, mask_stockouts=True)
        data, features = block_features(frame, trends, BLOCK[1], scale=False)
        train = data.filter(_train_rows(data, TUNING_ORIGIN, config.TRAIN_DAYS, mask_target=False))
        valid = data.filter(pl.col("d").is_between(TUNING_ORIGIN + BLOCK[0], TUNING_ORIGIN + BLOCK[1])
                            & pl.col("sell_price").is_not_null())
        parts.append({
            "cat": cat,
            "X": train.select(features).to_numpy().astype(np.float32), "y": train["y"].to_numpy(),
            "X_valid": valid.select(features).to_numpy().astype(np.float32),
            "keys": valid.select("series_idx", "d"),
        })
        print(f"  {cat}: {len(parts[-1]['y']):,} training rows")
        del frame, data
    return parts, features


def main() -> None:
    keep_awake()
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=25)
    args = parser.parse_args()

    sales, series, calendar = load_sales(), load_series(), load_calendar()
    print(f"Tuning origin {TUNING_ORIGIN}, validation days {TUNING_ORIGIN + BLOCK[0]}-{TUNING_ORIGIN + BLOCK[1]}")
    parts, features = prepare(sales, series, calendar)
    train = sales.filter(pl.col("d") <= TUNING_ORIGIN)
    actual = sales.filter(pl.col("d").is_between(TUNING_ORIGIN + 1, TUNING_ORIGIN + config.HORIZON)) \
        .select("series_idx", "d", "sales") \
        .join(pl.concat([p["keys"].select("series_idx") for p in parts]).unique(), on="series_idx")
    evaluator = WRMSSEEvaluator(train, series)
    days = list(range(TUNING_ORIGIN + BLOCK[0], TUNING_ORIGIN + BLOCK[1] + 1))
    categorical = [f for f in CATEGORICAL if f in features]

    def objective(trial: optuna.Trial) -> float:
        params = {
            **config.LGBM_PARAMS,
            "tweedie_variance_power": trial.suggest_float("tweedie_variance_power", 1.05, 1.5),
            "num_leaves": trial.suggest_int("num_leaves", 31, 255, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 50, 2000, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10, log=True),
        }
        rounds = trial.suggest_int("num_boost_round", 100, 400, step=50)
        start, forecasts = time.time(), []
        for p in parts:
            dataset = lgb.Dataset(p["X"], label=p["y"], feature_name=features, categorical_feature=categorical)
            model = lgb.train(params, dataset, num_boost_round=rounds)
            forecasts.append(p["keys"].with_columns(yhat=pl.Series(model.predict(p["X_valid"]), dtype=pl.Float32)))
        levels = evaluator.level_rmsse(pl.concat(forecasts), actual, days)
        score = levels.filter(pl.col("level") == 12)["wrmsse"][0]
        trial.set_user_attr("seconds", time.time() - start)
        return score

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    # Start from the hand-set defaults so the search can only improve on them
    study.enqueue_trial({k: config.LGBM_PARAMS[k] for k in
                         ["tweedie_variance_power", "num_leaves", "min_data_in_leaf", "feature_fraction", "lambda_l2"]}
                        | {"num_boost_round": config.NUM_BOOST_ROUND})
    study.optimize(objective, n_trials=args.trials)

    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trials.to_csv(config.OUTPUT_DIR / "lgbm_tuning_trials.csv", index=False)
    print(f"\nDefault params, level-12 WRMSSE on the 30% sample (days 8-14): {study.trials[0].value:.4f}")
    print(f"Best: {study.best_value:.4f} with {study.best_params}")
    with open(config.OUTPUT_DIR / "lgbm_best_params.json", "w") as f:
        json.dump(study.best_params, f, indent=2)


if __name__ == "__main__":
    main()
