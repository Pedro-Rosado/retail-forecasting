"""
Week 5: from 30 thousand series on a laptop to millions on Databricks.

Extrapolates the measured LightGBM cost (outputs/lightgbm_timings.csv) to the production
setting in CLAUDE.md: 400 stores x 40,000 items, horizon 90 days (blocks 1-7, 8-14,
15-28 and 29-90). Every assumption is a named constant below; the output is an order
of magnitude for planning, not a quote.

Cost model
- LightGBM histogram training is roughly linear in rows x rounds for a fixed feature
  count and tree size, so cost is expressed as core-seconds per million rows per round,
  measured on M5 (all partitions and blocks pooled).
- Partitions are independent (store x category): the wall-clock time is the total
  core-seconds divided by the cluster's cores, plus the slowest partition.
- Retraining weekly is enough for a model of this kind; the daily job only builds
  features and predicts. Both are costed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl

from src import config

# Measured on this laptop
LAPTOP_CORES = 12  # Intel Core Ultra 5 135U (2 performance + 10 efficiency cores)

# Production setting (CLAUDE.md)
STORES, ITEMS = 400, 40_000
ACTIVE_SHARE = 0.79  # share of item x store x day rows that are active (M5: 79%)
ITEMS_PER_STORE_LISTED = 0.6  # assumption: a store lists ~60% of the assortment
N_BLOCKS_90 = 4  # 1-7, 8-14, 15-28, 29-90
CATEGORIES = 10  # assumption for the store x category partitioning

# Cloud assumptions (all explicit, all adjustable)
CLOUD_CORE_SPEEDUP = 1.5  # a server core vs an average core of this laptop (mostly efficiency cores)
CLUSTER_CORES = 256  # e.g. 16 workers x 16 cores
COST_PER_CORE_HOUR = 0.10  # $ per core-hour incl. Databricks DBU, order of magnitude for on-demand VMs


def main() -> None:
    # Timings of the main backtest; the calibration run (origin 1801, same models) is a fallback
    path = next(p for p in [config.OUTPUT_DIR / "lightgbm_timings.csv", config.OUTPUT_DIR / "calibration_timings.csv"]
                if p.exists())
    print(f"Timings from {path.name}")
    timings = pl.read_csv(path).filter(pl.col("model") == "LightGBM")
    rounds = config.NUM_BOOST_ROUND
    best = config.OUTPUT_DIR / "lgbm_best_params.json"
    if best.exists():
        import json
        rounds = json.loads(best.read_text()).get("num_boost_round", rounds)

    # Core-seconds per million rows per boosting round (pooled over partitions, blocks, origins)
    fit_cs = (timings["fit_seconds"].sum() * LAPTOP_CORES) / (timings["train_rows"].sum() / 1e6 * rounds)
    per_origin = timings.group_by("origin").agg(pl.col("fit_seconds").sum(), pl.col("predict_seconds").sum(),
                                                pl.col("feature_seconds").sum() / 3)  # features built once per partition
    m5 = per_origin.mean()

    series_prod = STORES * ITEMS * ITEMS_PER_STORE_LISTED
    rows_per_block = series_prod * config.TRAIN_DAYS * ACTIVE_SHARE
    scale = series_prod / 30_490
    train_core_hours = fit_cs * rows_per_block / 1e6 * rounds * N_BLOCKS_90 / CLOUD_CORE_SPEEDUP / 3600
    # Daily job: features + prediction scale with the number of series (and horizon: 90 vs 28 days)
    daily_core_hours = ((m5["feature_seconds"][0] + m5["predict_seconds"][0] * 90 / 28) * LAPTOP_CORES * scale
                        / CLOUD_CORE_SPEEDUP / 3600)
    rows = [
        ("M5 series (item x store)", 30_490),
        ("production series (listed item x store)", series_prod),
        ("scale factor vs M5", scale),
        ("measured: core-seconds per million rows per round", fit_cs),
        ("M5: fit minutes per origin on the laptop (3 blocks)", m5["fit_seconds"][0] / 60),
        ("production: training rows per block (billions)", rows_per_block / 1e9),
        ("production: partitions (store x category)", STORES * CATEGORIES),
        ("production: rows per partition and block (millions)", rows_per_block / (STORES * CATEGORIES) / 1e6),
        ("production: weekly retrain, core-hours (4 blocks)", train_core_hours),
        (f"production: weekly retrain, wall-clock hours on {CLUSTER_CORES} cores", train_core_hours / CLUSTER_CORES),
        ("production: weekly retrain, $ per run", train_core_hours * COST_PER_CORE_HOUR),
        ("production: daily features + 90-day forecast, core-hours", daily_core_hours),
        ("production: yearly compute, $ (52 retrains + 365 daily runs)",
         (52 * train_core_hours + 365 * daily_core_hours) * COST_PER_CORE_HOUR),
    ]
    table = pl.DataFrame({"quantity": [r[0] for r in rows], "value": [float(r[1]) for r in rows]})
    table.write_csv(config.OUTPUT_DIR / "scaling_estimate.csv")
    with pl.Config(tbl_rows=30, tbl_width_chars=200, float_precision=2, fmt_str_lengths=80):
        print(table)


if __name__ == "__main__":
    main()
