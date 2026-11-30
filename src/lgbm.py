"""
Global LightGBM models at item x store x day: one model per partition (category, or
store x category) and horizon block, trained on all series of the partition at once.

Partitions are independent: in Spark each one is a task (groupBy(partition) with
applyInPandas), with the small trend tables broadcast to every task.
"""
import time

import lightgbm as lgb
import numpy as np
import polars as pl

from src import config
from src.features import CATEGORICAL, _codes, base_frame, block_features, trend_tables

PARTITIONS = {"category": ["cat_id"], "store x category": ["store_id", "cat_id"]}


def _train_rows(frame: pl.DataFrame, origin: int, train_days: int, mask_target: bool) -> pl.Expr:
    """Training rows: active days inside the training window, optionally without probable stockouts."""
    keep = pl.col("d").is_between(origin - train_days + 1, origin) & pl.col("active") & pl.col("y").is_not_null()
    return keep & ~pl.col("stockout") if mask_target else keep


def fit_predict_block(frame: pl.DataFrame, trends: dict, origin: int, block: tuple, *, scale: bool,
                      mask_target: bool, params: dict, num_boost_round: int, train_days: int) -> tuple:
    """Train the model for one partition and horizon block; forecast the block's days."""
    first, last = block
    data, features = block_features(frame, trends, last, scale)

    train = data.filter(_train_rows(data, origin, train_days, mask_target))
    # Forecast only days with a planned price; unlisted days get no forecast (scored as 0)
    test = data.filter(pl.col("d").is_between(origin + first, origin + last) & pl.col("sell_price").is_not_null())

    start = time.time()
    dataset = lgb.Dataset(
        train.select(features).to_numpy().astype(np.float32),
        label=(train["y"] / train["scale"]).to_numpy(),
        # With scaling, weight each row by its level so the loss still favours high-volume series
        weight=train["scale"].to_numpy() if scale else None,
        feature_name=features,
        categorical_feature=[f for f in CATEGORICAL if f in features],
        free_raw_data=True,
    )
    model = lgb.train(params, dataset, num_boost_round=num_boost_round)
    fit_seconds = time.time() - start

    start = time.time()
    yhat = model.predict(test.select(features).to_numpy().astype(np.float32)) * test["scale"].to_numpy()
    forecast = test.select("series_idx", "d").with_columns(yhat=pl.Series(yhat, dtype=pl.Float32))
    return forecast, model, {"fit_seconds": fit_seconds, "predict_seconds": time.time() - start,
                             "train_rows": train.height}


def make_lgbm(sales: pl.DataFrame, series: pl.DataFrame, calendar: pl.DataFrame, *, partition: str = "category",
              mask_stockouts: bool = True, mask_target: bool = False, scale: bool = False,
              params: dict | None = None, num_boost_round: int = config.NUM_BOOST_ROUND,
              train_days: int = config.TRAIN_DAYS, log: list | None = None, importance: list | None = None):
    """
    Returns a model function for src.backtest.run_backtest: (train, origin) -> forecast.

    The backtest hands over sales up to the origin; the model also needs the price plan
    and calendar after it, so it takes the full sales table here and nulls every sale
    after the origin before building features (src.features.base_frame).
    log / importance: optional lists that collect timings and gain importance per fit.
    """
    params = {**config.LGBM_PARAMS, **(params or {})}
    codes = _codes(series)
    keys = PARTITIONS[partition]

    def model(_train: pl.DataFrame, origin: int) -> pl.DataFrame:
        trends = trend_tables(sales, series, origin)
        forecasts = []
        for part_key, part in codes.group_by(keys, maintain_order=True):
            start = time.time()
            frame = base_frame(sales, part, calendar, origin, train_days, mask_stockouts)
            feature_seconds = time.time() - start
            for block in config.BLOCKS:
                forecast, booster, stats = fit_predict_block(
                    frame, trends, origin, block, scale=scale, mask_target=mask_target,
                    params=params, num_boost_round=num_boost_round, train_days=train_days,
                )
                forecasts.append(forecast)
                if log is not None:
                    log.append({"origin": origin, "partition": "/".join(part_key), "block": f"{block[0]}-{block[1]}",
                                "feature_seconds": feature_seconds, **stats})
                if importance is not None:
                    gain = booster.feature_importance("gain")
                    importance.extend({"origin": origin, "partition": "/".join(part_key),
                                       "block": f"{block[0]}-{block[1]}", "feature": f, "gain": g}
                                      for f, g in zip(booster.feature_name(), gain))
            del frame
        return pl.concat(forecasts)

    return model
