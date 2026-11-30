"""Project settings: paths, forecast horizon and backtest design."""
import os
from pathlib import Path

# ---------------------------------------------------------------
# Paths (override with environment variables if the data lives elsewhere)
# ---------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("M5_DATA_DIR", ROOT_DIR / "data"))
RAW_DIR = DATA_DIR / "raw"  # the original M5 CSV files
PROCESSED_DIR = DATA_DIR / "processed"  # long-format parquet files built by 01_prepare_data.py
OUTPUT_DIR = Path(os.environ.get("M5_OUTPUT_DIR", ROOT_DIR / "outputs"))
FIGURE_DIR = ROOT_DIR / "docs" / "figures"

# Public mirror of the Kaggle M5 "Forecasting - Accuracy" files (Zenodo record 12636070)
M5_URL = "https://zenodo.org/records/12636070/files/m5-forecasting-accuracy.zip?download=1"
M5_MD5 = "86f57416a314197f40a17cc6fc60cbb4"

# ---------------------------------------------------------------
# Forecasting problem
# ---------------------------------------------------------------
HORIZON = 28  # days ahead, forecast at item x store x day
LAST_DAY = 1941  # last day with sales in sales_train_evaluation.csv (2016-05-22)

# Rolling-origin backtest: each origin is the last day of training data and is
# followed by a 28-day test window. Four origins cover the last 16 weeks.
N_ORIGINS = 4
ORIGINS = [LAST_DAY - HORIZON * k for k in range(N_ORIGINS, 0, -1)]  # [1829, 1857, 1885, 1913]

# ---------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------
# A run of zero sales is flagged as a probable stockout when, given how often the item
# recently had zero-sale days, seeing that many zeros in a row by chance is very unlikely.
STOCKOUT_MIN_RUN = 7  # days
STOCKOUT_RATE_WINDOW = 56  # active days used to estimate the recent sales rate and zero share
STOCKOUT_MAX_PROBABILITY = 1e-3  # P(run of zeros | Poisson rate) below this -> flagged

# ---------------------------------------------------------------
# Global LightGBM models (week 2)
# ---------------------------------------------------------------
# Direct models by horizon block (first day, last day). Sales features are shifted by the
# last day of the block. A 29-90 block can be appended later without touching the others.
BLOCKS = [(1, 7), (8, 14), (15, 28)]
TRAIN_DAYS = 730  # days of history before the origin used as training rows (2 years)
SCALE_FLOOR = 0.1  # minimum series level (units/day) when scaling by the recent in-stock mean

LGBM_PARAMS = {
    "objective": "tweedie",  # most series are intermittent: point mass at zero plus a skewed positive part
    "tweedie_variance_power": 1.2,  # tuned later with Optuna in the 1.1-1.5 range
    "learning_rate": 0.1,
    "num_leaves": 127,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.5,  # row subsampling: halves training time, little accuracy loss on 10M+ rows
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "max_bin": 255,
    "verbose": -1,
}
NUM_BOOST_ROUND = 300
