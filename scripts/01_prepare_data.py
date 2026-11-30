"""Download (if needed) and reshape the M5 data into long-format parquet files."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import download_m5, prepare_all


def main() -> None:
    if not (config.RAW_DIR / "sales_train_evaluation.csv").exists():
        download_m5()
    start = time.time()
    prepare_all()
    print(f"Done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
