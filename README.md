# Retail Demand Forecasting: from Forecast to Decision

Daily demand forecasting for 30,490 item x store series (Walmart M5 data), designed as a prototype of a production system that must scale to hundreds of stores and tens of thousands of products, and evaluated on the decisions it drives, not only on forecast error.

## Results in one table

| | Weekday moving average (best baseline) | LightGBM | LightGBM, stockout days dropped from the target |
|---|---|---|---|
| WRMSSE, mean of 4 origins | 0.741 | 0.691 | **0.632** |
| Origins where it beats the baseline | – | 3 of 4 | 3 of 4 |
| WAPE item x store x day | 77.5% | **73.2%** | 76.7% |
| WAPE store x day / store x week | 8.6% / **5.5%** | 8.3% / 6.6% | **7.4%** / 5.6% |
| Total bias | −2.9% | −5.3% | +3.2% |
| Stock needed for a 95% fill rate (simulation, 10 stores) | $1.09M | $0.87M (−20%) | **$0.78M (−29%)** |

The gain is real but uneven: it moves a lot between test months, the two LightGBM variants have opposite bias problems (plain under-forecasts later weeks, the masked target over-forecasts week 1), and item-day WAPE ranks the models differently from the inventory simulation. Details and caveats are in the report.

## Problem

- **Forecast:** units sold per item x store x day, 28 days ahead, refreshed daily.
- **Level:** every model forecasts at item x store x day for the whole horizon; store, category and weekly totals are sums of those forecasts (bottom-up, coherent by construction) and are used for evaluation only.
- **Data:** M5, 3,049 items in 10 stores across 3 US states, January 2011 to May 2016, with weekly prices, events and SNAP days.
- **Metrics:**
  - **WRMSSE**, the official M5 measure, to compare with the literature: scaled error averaged over 12 hierarchy levels, weighted by recent dollar sales.
  - **WAPE** (absolute error / units sold) at the levels where decisions are made: item x store x day, store x day, item x state x week (a stand-in for item x warehouse x week) and store x week.
  - **Bias** (forecast / actual − 1), overall, by category and by horizon week.
- **Backtest:** 4 rolling origins (days 1829, 1857, 1885 and 1913), each followed by a 28-day test window. Each model is trained only on data up to its origin.

## Findings

**1. Almost no series is "smooth".** By the Syntetos-Boylan classification, 60–85% of item x store series are intermittent (many days without sales) and up to 27% are lumpy (intermittent and highly variable). This rules out squared-error models on raw daily sales and points to a Tweedie loss for the global models.

![Demand classes](docs/figures/demand_classes_by_category.png)

**2. Zero sales are often not zero demand.** A run of zeros is flagged as a probable stockout when, given how often the item recently had zero-sale days, that many zeros in a row has a probability below 0.1%.
- **Short runs (7–28 days):** look like operational stockouts. They cover 2–3% of active days and hide about 3% of units sold.
- **Long runs (> 28 days):** the item is priced but apparently not on the shelf. They cover 10–14% of active days.

Training on these days as if demand were zero teaches the model to under-forecast exactly the items that sell out. Week 4 measures that effect.

![Probable stockout](docs/figures/stockout_example.png)

**3. A weekly profile beats every classic method.** Averaging the same weekday over the last 4 weeks reaches a WRMSSE of 0.741, ahead of seasonal naive (0.926), Croston SBA (1.096) and a 28-day moving average (1.086). At the item x store level the ranking flips: smoothing (moving average, Croston) wins with 0.881 against 0.932. No single simple method is best at every level of the hierarchy, which is the case for a global model.

![Baselines](docs/figures/baselines_wrmsse.png)

| Baseline | WRMSSE (mean of 4 origins) | WAPE item x store x day | WAPE store x day | WAPE item x state x week | Total bias |
|---|---|---|---|---|---|
| Weekday moving average (4 weeks) | 0.741 | 77.5% | 8.6% | 26.6% | −2.9% |
| Seasonal naive | 0.926 | 87.5% | 10.7% | 29.0% | −6.4% |
| Moving average (28 days) | 1.086 | 75.0% | 14.7% | 26.6% | −2.9% |
| Croston SBA | 1.096 | 77.8% | 15.0% | 29.5% | −3.6% |
| Naive | 1.587 | 98.5% | 24.0% | 54.4% | +16.3% |

The error depends on the level it is measured at: about 75% of units at item x store x day (intermittent series selling 0, 1 or 2 units a day), but under 9% at store x day. Every baseline under-forecasts, most in FOODS, consistent with zeros from stockouts pulling averages down.

## Global LightGBM

- **Design:** Tweedie loss (power 1.2), one direct model per horizon block (1–7, 8–14, 15–28) and category. For block (a, b) every sales feature is shifted by b days, so the newest input is the origin itself; sales after the origin are set to null before any feature is built. Prices, calendar, events and SNAP are known in advance and read at the target day.
- **Stockouts:** inactive and probable-stockout days are null in the rolling features (flags are causal: a day is flagged only once the zero run so far is unlikely). The masked-target variant also drops them from training.
- **Tuning:** Optuna at origin 1801 (no test window touched), 30% of series, block 8–14. 12 trials varied the error by under 1.6% and the hand-set defaults were best.
- **Findings:** both variants beat every baseline on WRMSSE; the masked target wins at all 12 hierarchy levels. Plain LightGBM has the best item-day WAPE but drifts to −8.7% bias in week 4. Two rolling means carry about 75% of the gain; price and events under 1% each. About 30–40 min per origin on a 12-core laptop.
- **Ablations (4 origins, against plain LightGBM at 0.691):** masking stockouts only in the features 0.694 and per-series scaling 0.691 make no difference, so the masked-target gain comes from dropping stockout days from training. One model per store x category is clearly worse (0.780, below the baseline): a slow item can no longer learn from the same item in other stores. Production models should stay global across stores, partitioned by department, not by store.

![All models](docs/figures/all_models_wrmsse.png)

## Quantiles with conformal calibration

Split-conformal quantiles by horizon block x demand class x forecast bin, calibrated on earlier origins only. With integer sales a quantile is calibrated when P(y < q) ≤ tau ≤ P(y ≤ q); the conformal quantiles meet that at every tau. The 95% quantile covers 96.4–97.2% of days at every origin, while Poisson quantiles fall short at high tau. On pinball loss, conformal wins at tau ≥ 0.975 and loses to Poisson at 0.5–0.9.

## What accuracy is worth in stock

The same daily order-up-to policy (lead time 2 days, lost sales) runs on every series with each model's conformal quantiles. For a 95% fill rate, plain LightGBM needs 20% less stock than the baseline and the masked target 29% less; dropping stockout days from training alone saves 11%. The masked target wins in stock despite a worse item-day WAPE: the simulation follows high-quantile pinball loss, not point WAPE. Stock is valued at shelf price, and demand is recorded (censored) sales.

![Stock vs service](docs/figures/inventory_stock_vs_service.png)

## Scaling

Extrapolated from measured cost (every assumption is a constant in `scripts/08_scaling.py`): 400 stores x 40,000 items, 9.6M listed series, 90-day horizon, store x category partitions (4,000 of ~1.4M rows per block). A weekly retrain takes about 5 hours on 256 cores (~$125 per run); the daily job only builds features and predicts; yearly compute is about $8k. This is an order of magnitude, not a quote. The store x category partitioning it assumes lost accuracy in the ablation; partitioning by department across stores keeps total compute about the same but needs distributed LightGBM or sampling inside each partition.

## Design decisions

- **Days the item could not be bought are excluded, not treated as zeros.** "Not yet launched" (before the first sale) and "not listed" (no price that week) cover 21% of the raw rows.
- **The evaluator is built for scale.** Scales and weights are computed once per origin, aggregating one hierarchy level at a time with lazy Polars queries, so memory does not grow with the number of levels. The same logic maps one-to-one onto PySpark group-bys.
- **Every model is scored on the same origins, levels and horizon weeks,** so later comparisons are paired and fair.


## Project structure

```
├── src/
│   ├── config.py       # paths, horizon, backtest origins, stockout thresholds
│   ├── data.py         # download, wide-to-long reshape, loading helpers
│   ├── diagnostics.py  # demand classes and probable-stockout detection
│   ├── metrics.py      # 12-level WRMSSE evaluator, bias
│   ├── backtest.py     # rolling-origin backtest runner
│   ├── baselines.py    # naive, seasonal naive, moving averages, Croston SBA
│   ├── features.py     # leak-free features per horizon block, causal stockout flags, trend tables
│   ├── lgbm.py         # global LightGBM per partition x horizon block
│   ├── probabilistic.py# demand classes, Mondrian conformal quantiles, pinball loss
│   ├── inventory.py    # order-up-to policy simulation with lost sales
│   ├── runtime.py      # keep the machine awake during long runs (Windows)
│   └── plotting.py     # shared figure style
├── scripts/
│   ├── 01_prepare_data.py ... 03_baselines.py
│   ├── 04_tune_lightgbm.py   05_lightgbm.py
│   ├── 06_quantiles.py       07_inventory.py
│   ├── 08_scaling.py         09_report.py
└── docs/
    ├── report.html     # final report (built by 09_report.py)
    ├── report_text.py  # its narrative
    └── figures/
```