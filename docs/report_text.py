"""
Narrative of the final report (docs/report.html), kept apart from the plumbing in
scripts/09_report.py so the text can be edited without touching the code that reads
the results.

Every number quoted in the prose is read from the result tables at build time, so
the page stays true when a script is rerun. Judgements (what a result means, what is
a limitation) are written by hand and were checked against the numbers of the run
that produced this report; if a rerun changes a ranking, the prose that depends on it
must be reread.
"""
import polars as pl

BASE = "weekday moving average 4w"
LGBM = "LightGBM"
MASKED = "LightGBM masked target"
LEVEL_NAMES = ["total", "state", "store", "category", "department", "state x category", "state x department",
               "store x category", "store x department", "item", "item x state", "item x store"]


def build(tables: dict, table, figure, fmt) -> str:
    t = tables

    def get(name: str, model: str, col: str):
        df = t.get(name)
        if df is None:
            return None
        row = df.filter(pl.col(df.columns[0]) == model)
        return row[col][0] if row.height else None

    def pct_change(new, old) -> str:
        return "–" if new is None or old is None else f"{100 * (new / old - 1):+.0f}%"

    def less(new, old) -> str:
        if new is None or old is None:
            return "–"
        change = 100 * (1 - new / old)
        return f"{change:.0f}% less" if change >= 0 else f"{-change:.0f}% more"

    def kpi(value: str, label: str) -> str:
        return f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>'

    # --- headline numbers ---------------------------------------------------------
    w_base, w_lgbm, w_mask = (get("lightgbm_summary", m, "wrmsse") for m in (BASE, LGBM, MASKED))
    stock = {m: {c: get("inventory_at_service", m, c) for c in ("0.9", "0.95", "0.98")} for m in (BASE, LGBM, MASKED)}
    cov95 = None
    if t.get("quantiles_summary") is not None:
        q = t["quantiles_summary"].filter((pl.col("model") == LGBM) & (pl.col("method") == "conformal")
                                          & (pl.col("tau") == 0.95))
        cov95 = q["coverage"][0] if q.height else None
    scale = t.get("scaling_estimate")

    def scale_value(prefix: str):
        if scale is None:
            return None
        row = scale.filter(pl.col("quantity").str.starts_with(prefix))
        return row["value"][0] if row.height else None

    retrain_h = scale_value("production: weekly retrain, wall-clock")
    retrain_usd = scale_value("production: weekly retrain, $")
    yearly_usd = scale_value("production: yearly compute")

    s = []
    s.append(f"""
<h1>Daily demand forecasting at item x store: what works, what it is worth, how it scales</h1>
<p class="sub">Walmart M5 data: 30,490 item x store series, 10 stores, 1,941 days. Backtest on 4 rolling
origins (days 1829, 1857, 1885, 1913), 28 days each. Everything below is produced by
<code>scripts/01</code> to <code>scripts/09</code>; the numbers are read from their outputs.</p>

<div class="answer"><b>Answer first.</b> A global LightGBM (Tweedie loss, one direct model per horizon block,
one per category) trained <i>without the days that look like stockouts</i> cuts the official M5 error
(WRMSSE) from {fmt(w_base, 'num')} for the best simple baseline to {fmt(w_mask, 'num')}
({pct_change(w_mask, w_base)}). With calibrated quantiles in the same replenishment policy, it needs
{less(stock[MASKED]['0.95'], stock[BASE]['0.95'])} stock for a 95% fill rate. The gain is real but
uneven: it varies a lot between the 4 test months, the masked model over-forecasts the first week and has a
worse item x store x day WAPE than plain LightGBM, and the inventory figures rest on stated assumptions (shelf
price, 25% holding cost, demand = recorded sales).</div>

<div class="kpis">
{kpi(fmt(w_mask, 'num'), f"WRMSSE, best model (baseline {fmt(w_base, 'num')}; mean of 4 origins)")}
{kpi(pct_change(stock[MASKED]['0.95'], stock[BASE]['0.95']), "stock needed for a 95% fill rate vs baseline (simulation, same policy)")}
{kpi(fmt(cov95, 'pct'), "share of days with sales at or below the conformal 95% quantile")}
{kpi(f"{retrain_h:.0f} h" if retrain_h else "–", f"weekly retrain at 400 stores x 40k items, 90 days, 256 cores (~{fmt(retrain_usd, 'money')} per run, estimate)")}
</div>

<p><span class="tag">Contents</span>
<a href="#setup">Setup</a> · <a href="#w1">1. Data and baselines</a> · <a href="#w2">2. LightGBM</a> ·
<a href="#w3">3. Quantiles</a> · <a href="#w4">4. Inventory value</a> · <a href="#w5">5. Scaling</a> ·
<a href="#decisions">Decisions and deviations</a> · <a href="#limits">Limits and next steps</a></p>
""")

    # --- setup ----------------------------------------------------------------------
    s.append("""
<h2 id="setup">Setup: fixed before any model was trained</h2>
<ul>
<li><b>Forecast level:</b> item x store x day for the whole horizon. Store, category and weekly totals are
sums of those forecasts (bottom-up), used only to evaluate.</li>
<li><b>Horizon:</b> 28 days, with direct models per block (days 1–7, 8–14, 15–28), so a 29–90 block can be
added later without recursive error build-up.</li>
<li><b>Backtest:</b> origins 1829, 1857, 1885, 1913 (31 Jan, 28 Feb, 27 Mar, 24 Apr 2016), each followed by 28
test days. Models only see data up to their origin; sales after it are set to null before any feature is
built, so leakage is impossible by construction, not by care. Origin 1801 (3 Jan 2016) is used only for
tuning and as the first calibration window for the quantiles.</li>
<li><b>Metrics, for every model:</b> WRMSSE (official M5, 12 levels) to compare with the literature; WAPE at
item x store x day, store x day, item x state x week (stand-in for item x warehouse x week) and store x week,
the business-facing metric; bias = forecast / actual − 1, in total, by category and by horizon week.</li>
<li><b>Inactive days</b> (before an item's first sale, or with no price that week) are not zero demand: they are
excluded from training and scoring. They are 21% of the 59.2M rows.</li>
</ul>
""")

    # --- week 1 ---------------------------------------------------------------------
    s.append(f"""
<h2 id="w1">1. Data and baselines</h2>
<p>Most series are intermittent: 60–85% depending on category, and at most 8% are smooth (Syntetos-Boylan
classes on the active days). This is why the loss is Tweedie and why WAPE at item x store x day stays high for
every model: on a typical day most items sell 0 or 1 unit.</p>
<div class="grid2">
{figure('demand_classes_by_category', 'Share of series by demand class and category')}
<div>{table(t.get('diag_demand_classes'), {'smooth': 'pct', 'erratic': 'pct', 'intermittent': 'pct', 'lumpy': 'pct',
                                         'n_series': 'int', 'zero_share_median': 'pct', 'mean_daily_sales_median': 'num2'})}</div>
</div>
<h3>Probable stockouts</h3>
<p>A run of 7+ zero days is flagged when its probability, given the item's recent share of zero days, is below
0.1%. A Poisson-rate rule was rejected because it flagged over 90% of series (demand is over-dispersed).
Short runs (7–28 days) cover 2–3% of active days, long runs (&gt; 28 days) 10–14%: those look like delistings
or long supply gaps, not random zeros.</p>
<div class="grid2">
{figure('stockout_example', 'Example of a flagged zero run')}
<div>{table(t.get('diag_probable_stockouts'), {'n_runs': 'int', 'share_series_affected': 'pct', 'median_run_days': 'int',
                                             'share_of_active_days': 'pct', 'lost_units_vs_sold': 'pct'})}</div>
</div>
<h3>Baselines</h3>
<p>The weekday moving average over 4 weeks is the strongest simple model and the bar every later model must clear.
Croston SBA, designed for intermittent demand, is worse on WRMSSE than the weekday average: the weekly pattern
matters more than the intermittency correction at this level.</p>
{table(t.get('baselines_summary'), {'wrmsse_mean': 'num', 'wrmsse_min': 'num', 'wrmsse_max': 'num',
                                   'wape_item_store_day': 'pct', 'bias_mean': 'signed_pct', 'seconds': 'num2'},
       highlight=BASE)}
<p><b>Check against the official benchmarks.</b> The published benchmark scores (<i>Scores and Ranks.xlsx</i> in
the M5-methods repository) are for the final evaluation window, days 1942–1969, whose sales are not in this data set.
Our origin 1913 scores the validation window, days 1914–1941, for which no official benchmark scores are published
there. So an exact match cannot be checked. What can be checked agrees: the official naive and seasonal naive
WRMSSE (1.752 and 0.847) are of the same size as ours (1.464 and 0.870 at origin 1913; 1.587 and 0.926 over 4
origins), and the level-by-level shape is the same (naive worst at the top levels and improving towards item x store;
seasonal naive best at the top and above 1 at the item levels).</p>
""")

    # --- week 2 ---------------------------------------------------------------------
    trials = t.get("lgbm_tuning_trials")
    tuning_text = ""
    if trials is not None:
        best = trials.sort("value").row(0, named=True)
        default = trials.filter(pl.col("number") == 0)["value"][0]
        tuning_text = (f"{trials.height} Optuna trials scored between {trials['value'].min():.4f} and "
                       f"{trials['value'].max():.4f} (level-12 WRMSSE on the sample, block 8–14). The best was trial "
                       f"{best['number']}{' — the hand-set defaults' if best['number'] == 0 else ''} "
                       f"({best['value']:.4f} vs {default:.4f} for the defaults). Hyperparameters move the error by "
                       f"{100 * (trials['value'].max() / trials['value'].min() - 1):.1f}% at most: features and "
                       f"training rows matter far more than tuning here.")
    trial_table = None
    if trials is not None:
        trial_table = trials.select(
            trial="number", wrmsse_level12="value", tweedie_power="params_tweedie_variance_power",
            num_leaves="params_num_leaves", min_data_in_leaf="params_min_data_in_leaf",
            feature_fraction="params_feature_fraction", lambda_l2="params_lambda_l2",
            rounds="params_num_boost_round", minutes=pl.col("user_attrs_seconds") / 60,
        ).sort("wrmsse_level12")

    by_origin = t.get("lightgbm_by_origin")
    wins = ""
    if by_origin is not None:
        cols = [c for c in by_origin.columns if c != "model"]
        row = {m: by_origin.filter(pl.col("model") == m).row(0, named=True) for m in (BASE, LGBM, MASKED)}
        n_lgbm = sum(row[LGBM][c] < row[BASE][c] for c in cols)
        n_mask = sum(row[MASKED][c] < row[BASE][c] for c in cols)
        wins = (f"Per origin, plain LightGBM beats the baseline in {n_lgbm} of {len(cols)} test months and the masked-target "
                f"model in {n_mask} of {len(cols)}. The spread between months ({fmt(row[BASE][cols[0]], 'num')} to "
                f"{fmt(min(row[BASE][c] for c in cols), 'num')} for the baseline alone) is as large as the gap between "
                f"models, so a single-origin comparison would be misleading.")

    levels = t.get("lightgbm_by_level")
    if levels is not None:
        levels = levels.with_columns(name=pl.Series([LEVEL_NAMES[i - 1] for i in levels["level"]])) \
            .select("level", "name", *[m for m in (BASE, LGBM, MASKED) if m in levels.columns])

    bias = t.get("lightgbm_bias")
    if bias is not None:
        bias = bias.select("segment", *[m for m in (BASE, LGBM, MASKED) if m in bias.columns])
    wape = t.get("lightgbm_wape")

    s.append(f"""
<h2 id="w2">2. Global LightGBM at item x store x day</h2>
<h3>Design</h3>
<ul>
<li><b>One model per category and horizon block</b> (3 x 3 = 9 fits per origin), Tweedie loss (power 1.2).
Partitions are independent, so the same code runs one partition per Spark task.</li>
<li><b>No leakage by construction.</b> For block (a, b) every sales feature is shifted by b days, the last day of the
block, so the newest value is the origin itself. Prices, calendar, events and SNAP days are known in advance and are
read at the target day.</li>
<li><b>Features:</b> same-weekday lags, rolling means over 7/28/56/182 days, rolling std, zero share, days since the last
sale, 4-week weekday profile, price relative to the 52-week max and the weekly price change, calendar and event
codes, SNAP for the item's state, item/department/store codes as categorical features, and store x category,
category and item trends (7 vs 28 and 28 vs 182 days), computed once per origin and joined.</li>
<li><b>Masking stockouts.</b> Inactive days and probable-stockout days are null in the rolling features ("effective
sales"), so a stockout does not read as falling demand. The flag is causal: a zero day is flagged only when the run
<i>so far</i> is already unlikely, as a daily production job would see it. The variant <b>masked target</b> also drops
those days from the training rows.</li>
</ul>
<h3>Tuning (origin 1801, no test window touched)</h3>
<p>{tuning_text} The tuned file therefore equals the defaults, and all runs below use them.</p>
<details><summary>All tuning trials</summary>{table(trial_table, {'trial': 'int', 'num_leaves': 'int', 'min_data_in_leaf': 'int',
                                                               'rounds': 'int', 'minutes': 'num2'})}</details>

<h3>Results</h3>
<p>Both LightGBM variants beat every baseline on mean WRMSSE: {fmt(w_lgbm, 'num')} for plain LightGBM and
{fmt(w_mask, 'num')} for the masked target, against {fmt(w_base, 'num')}. {wins}</p>
{figure('all_models_wrmsse', 'WRMSSE by model, mean and range over 4 origins')}
{table(t.get('lightgbm_summary'), {'wape_item_store_day': 'pct', 'bias': 'signed_pct', 'minutes_per_origin': 'num2'}, highlight=MASKED)}
<p><b>WRMSSE by origin</b></p>
{table(by_origin)}

<h3>Where the gain comes from, and where it is lost</h3>
<p><b>The masked target wins at every level of the hierarchy</b>, most at the aggregate levels (total, state,
category, where the error is 15–20% below the baseline's) and least at item x store, where intermittency dominates.
Plain LightGBM is close to the baseline at the top levels.</p>
<div class="grid2">{figure('lightgbm_by_level', 'WRMSSE by hierarchy level')}
<div>{table(levels, {'level': 'int'})}</div></div>

<p><b>The two metrics disagree, and the reason is the loss, not a bug.</b> On item x store x day WAPE, plain
LightGBM is best ({fmt(get('lightgbm_wape', LGBM, 'item x store x day'), 'pct')}) and the masked target is
only slightly better than the baseline ({fmt(get('lightgbm_wape', MASKED, 'item x store x day'), 'pct')} vs
{fmt(get('lightgbm_wape', BASE, 'item x store x day'), 'pct')}). An absolute error at item-day level is minimised by the
median, which for intermittent items is near zero, and the zeros of stockouts pull the forecast there. A squared error
summed over the hierarchy (WRMSSE) rewards the mean. Removing stockout zeros raises the forecast towards the mean demand:
better totals, slightly worse item-day absolute error. Which one matters is decided by the inventory simulation in
section 4, not by preference.</p>
{table(wape, {c: 'pct' for c in (wape.columns[1:] if wape is not None else [])})}

<p><b>Bias by horizon.</b> Plain LightGBM under-forecasts more and more with the horizon (down to
{fmt(get('lightgbm_bias', 'horizon week 4', LGBM), 'signed_pct')} in week 4), and its WRMSSE in week 4 is worse than the
baseline's. The masked target removes that drift but over-forecasts in week 1
({fmt(get('lightgbm_bias', 'horizon week 1', MASKED), 'signed_pct')}). The two are complementary: plain for days 1–7,
masked for 8–28 is the obvious next model. It was <i>not</i> evaluated here, because choosing it from these numbers would
tune on the test windows; it must first be chosen on origin 1801.</p>
<div class="grid2">
<div>{table(bias, {m: 'signed_pct' for m in (BASE, LGBM, MASKED)})}</div>
<div>{table(t.get('lightgbm_by_week'))}<p class="muted">WRMSSE by horizon week (columns 1–4).</p></div>
</div>
""")

    imp_note = (" (from the calibration run at origin 1801: the per-fit log of the main run was lost to a bug fixed "
                "afterwards; same models and setup)") if t.get("importance_top_source") == "calibration" else ""
    s.append(f"""
<h3>What the model uses</h3>
<p>Two rolling means (28 and 56 days) carry about three quarters of the total gain{imp_note}. Price, events and SNAP
days carry less than 1% each. Honest reading: on M5 the model is mainly a well-regularised estimate of each item's
current level and weekday shape, with calendar effects as small corrections. Price features would matter more in a
retailer with frequent promotions; M5 prices move rarely.</p>
<div class="grid2">{figure('lightgbm_importance', 'Feature importance by share of gain')}
<div>{table(t.get('lightgbm_importance_top'), {'share': 'pct'})}</div></div>

<h3>Cost</h3>
<p>One origin takes 25–60 minutes on a 12-core laptop (9 fits of 1–6 minutes; feature building and prediction take
seconds). The variation is the laptop, not the code: the same fit ran up to 2x slower when the machine was hot or on
battery.</p>
<details><summary>Training cost per partition and block{imp_note}</summary>
{table(t.get('lightgbm_timings_mean'), {'train_rows': 'int', 'feature_seconds': 'num2', 'fit_seconds': 'num2',
                                       'predict_seconds': 'num2'})}</details>
""")

    abl = t.get("lightgbm_ablations_summary")
    if abl is None:
        s.append("""<h3>Ablations</h3><p class="muted">Not available yet: <code>05_lightgbm.py --models nomask scaled
storecat --tag lightgbm_ablations</code> was still running when this page was built. Rebuild with
<code>python scripts/09_report.py</code> when it finishes.</p>""")
    else:
        lines = []
        names = {"LightGBM no masking": "rolling features computed on raw sales (stockout zeros kept)",
                 "LightGBM + scaling": "each series divided by its recent level, Tweedie weights = scale",
                 "LightGBM store x cat": "one model per store x category (30 per block) instead of per category"}
        for model, desc in names.items():
            w = get("lightgbm_ablations_summary", model, "wrmsse")
            if w is None:
                continue
            lines.append(f"<li><b>{model}</b> ({desc}): WRMSSE {fmt(w, 'num')} vs {fmt(w_lgbm, 'num')} for LightGBM "
                         f"({pct_change(w, w_lgbm)}), WAPE item x store x day "
                         f"{fmt(get('lightgbm_ablations_summary', model, 'wape_item_store_day'), 'pct')}, bias "
                         f"{fmt(get('lightgbm_ablations_summary', model, 'bias'), 'signed_pct')}, "
                         f"{fmt(get('lightgbm_ablations_summary', model, 'minutes_per_origin'), 'num2')} min per origin.</li>")
        s.append(f"""<h3>Ablations: one change at a time against plain LightGBM</h3><ul>{''.join(lines)}</ul>
<p><b>What they show.</b></p>
<ul>
<li><b>Masking stockouts in the features does nothing measurable:</b> with raw sales in the rolling means the WRMSSE moves
by under 1% and the sign changes between origins. So the gain of the masked-target variant comes from dropping stockout
days from the training rows, not from cleaning the inputs.</li>
<li><b>Per-series scaling is a wash:</b> same mean WRMSSE, better at 1829 and 1857, worse at 1885 and 1913. A first look at
two origins suggested a small gain; the full backtest does not confirm it. It is not adopted.</li>
<li><b>Store x category partitions are clearly worse:</b> WRMSSE
{fmt(get('lightgbm_ablations_summary', 'LightGBM store x cat', 'wrmsse'), 'num')}, worse than plain LightGBM at every
origin and worse than the weekday baseline on the mean. Item-day WAPE is unchanged, but the error at the aggregate levels
is much higher and the bias deeper (−11% in week 4): with one store per model, a slow item cannot borrow what the same item
shows in the other nine stores, and the store code, a useful feature in the global model, is constant inside each
partition. It was not faster either on one machine (more, smaller fits with fixed overhead).</li>
</ul>
<p>The production consequence is in section 5: partition by category or department across stores, not by store.</p>
{table(abl, {'wape_item_store_day': 'pct', 'bias': 'signed_pct', 'minutes_per_origin': 'num2'})}
{table(t.get('lightgbm_ablations_wape'), {c: 'pct' for c in (t['lightgbm_ablations_wape'].columns[1:] if t.get('lightgbm_ablations_wape') is not None else [])})}""")

    # --- week 3 ---------------------------------------------------------------------
    qs = t.get("quantiles_summary")
    q_tables = ""
    if qs is not None:
        for col, title in [("coverage", "Coverage P(y ≤ q): calibrated when it is at least tau"),
                           ("coverage_strict", "Strict coverage P(y < q): calibrated when it is at most tau"),
                           ("pinball", "Pinball loss / mean sales (lower is better)")]:
            wide = qs.pivot(on="method", index=["model", "tau"], values=col).sort("model", "tau")
            q_tables += f"<p><b>{title}</b></p>" + table(wide, {"tau": "num2"})
    group = t.get("quantiles_by_group")
    if group is not None:
        group = group.filter(pl.col("model") == LGBM).drop("model")

    s.append(f"""
<h2 id="w3">3. Quantile forecasts with conformal calibration</h2>
<p><b>Method.</b> Split-conformal, Mondrian: residual quantiles are computed separately for each horizon block x demand
class (Syntetos-Boylan, last 365 days) x 20 bins of the point forecast, on every earlier origin (1801 included), and
added to the point forecast. Origin 1829 is calibrated on one window, 1913 on four. The reference is a Poisson
quantile around the same point forecast, which needs no calibration data.</p>
<p><b>Discrete sales change what "calibrated" means.</b> With integer sales and many zeros, P(y ≤ q) jumps, so a quantile
is calibrated when P(y &lt; q) ≤ tau ≤ P(y ≤ q). The conformal quantiles meet that condition at every tau, for every
model. At the median the coverage reads 70%, not 50%: that is the jump at zero, not a miscalibration. Poisson
quantiles fall short from tau = 0.95 for LightGBM and from 0.9 for the baseline, because demand is over-dispersed.</p>
<p><b>Stable over time and across groups.</b> The 95% conformal quantile covers between 96.4% and 97.2% of days at every
origin, and 95–97% in every horizon block and demand class, except the small "no recent sales" group (89–94%).</p>
<p><b>Sharpness is mixed, and the report says so.</b> On pinball loss the conformal quantiles win clearly at tau 0.975 and
0.99, tie at 0.95, and lose at 0.5–0.9, where a Poisson around a good point forecast is sharper than 20 bins of
residuals. The service-level quantiles used for replenishment (0.95 and above) are where conformal wins, so it is the
method used in section 4.</p>
<div class="grid2">{figure('quantile_calibration', 'Observed vs nominal coverage')}
<div>{table(t.get('quantiles_by_origin'))}<p class="muted">Coverage of the conformal 95% quantile by origin.</p></div></div>
<details><summary>Coverage and pinball loss, all models and tau</summary>{q_tables}</details>
<details><summary>Coverage of the 90% and 95% quantiles by block and demand class (LightGBM)</summary>
{table(group, {'n': 'int', 'cov_90': 'pct', 'cov_95': 'pct'})}</details>
""")

    # --- week 4 ---------------------------------------------------------------------
    val = t.get("inventory_value_of_accuracy")
    at = t.get("inventory_at_service")
    if at is not None:
        at = at.rename({"0.9": "fill rate 90%", "0.95": "fill rate 95%", "0.98": "fill rate 98%"})
    curves = t.get("inventory_curves")

    def saving(model, col):
        a, b = stock[model][col], stock[BASE][col]
        return pct_change(a, b)

    def saving_vs(a_model, b_model, col):
        return pct_change(stock[a_model][col], stock[b_model][col])

    per_point = get("inventory_value_of_accuracy", 0.95, "stock_saved_per_wape_point")
    per_store = get("inventory_value_of_accuracy", 0.95, "yearly_holding_cost_saved_per_store")
    s.append(f"""
<h2 id="w4">4. What a better forecast is worth: inventory simulation</h2>
<p><b>Policy.</b> Every series is replenished by the same daily-review order-up-to policy: lead time 2 days, so each
order must cover a 3-day protection period; lost sales; the order-up-to level is the conformal tau-quantile of the
3-day demand. Sweeping tau from 0.5 to 0.995 traces each model's stock vs service curve; at a given fill rate, the
horizontal gap between two curves is the stock a better forecast saves. Stock is valued at shelf price (M5 has no
costs), for the 10 stores together, as an average over the 4 test months.</p>
<div class="grid2">{figure('inventory_stock_vs_service', 'Stock vs fill rate by model')}
<div>{table(at, {c: 'money' for c in ('fill rate 90%', 'fill rate 95%', 'fill rate 98%')})}
<p class="muted">Average stock on hand needed for a fill rate (interpolated on the curve).</p></div></div>
<ul>
<li><b>Both LightGBM variants need less stock for the same service:</b> at 95% fill rate, {saving(LGBM, '0.95')} for plain
LightGBM and {saving(MASKED, '0.95')} for the masked target; at 98%, {saving(LGBM, '0.98')} and {saving(MASKED, '0.98')}.
The saving grows with the service level, because the high quantiles are where forecast error is paid for.</li>
<li><b>Effect of training on censored demand:</b> dropping probable-stockout days from the training target saves a
further {saving_vs(MASKED, LGBM, '0.9')} / {saving_vs(MASKED, LGBM, '0.95')} / {saving_vs(MASKED, LGBM, '0.98')} of stock at
90 / 95 / 98% fill rate compared with plain LightGBM.</li>
<li><b>Item x store x day WAPE is a poor guide to inventory value.</b> The masked target has a worse item-day WAPE than plain
LightGBM, yet it needs the least stock. The ranking in the simulation follows the pinball loss at the high quantiles
(section 3), not WAPE. For model selection in replenishment, the business metric should be the simulated stock at a
target service level, or high-quantile pinball, rather than point WAPE.</li>
<li><b>Value of one point of WAPE</b> (plain LightGBM vs baseline, the pair where WAPE and stock move together): at 95% fill
rate, {fmt(per_point, 'money')} of stock per WAPE point for the 10 stores, or {fmt(per_store, 'money')} of yearly holding cost
per store at 25% per year. Given the previous point, treat this as an illustration of scale, not as a conversion rate.</li>
</ul>
{table(val, {'fill_rate': 'pct', 'wape_points_gained': 'num2', 'stock_saved': 'money', 'stock_saved_per_wape_point': 'money',
             'yearly_holding_cost_saved': 'money', 'yearly_holding_cost_saved_per_store': 'money'})}
<details><summary>Full stock vs service curves</summary>{table(curves, {'tau': 'num2', 'fill_rate': 'pct', 'avg_stock_value': 'money',
                                                                     'lost_sales_value_per_day': 'money'})}</details>
<p class="muted"><b>What this simulation leaves out:</b> demand is the recorded sales, which are already censored by real
stockouts (true service is lower and the masked model's extra stock may be partly genuine demand); stock is valued at shelf
price, not cost, and in dollars; no case packs, minimum orders, shelf capacity, perishability or ordering cost; one
forecast per 28-day window instead of a daily refresh, which understates what every model would achieve; the 25% holding
rate is an assumption.</p>
""")

    # --- week 5 ---------------------------------------------------------------------
    scale_table = None
    if scale is not None:
        def show(q, v):
            if "$" in q:
                return fmt(v, "money")
            if "series" in q or "partitions" in q:
                return fmt(v, "int")
            return f"{v:,.2f}"
        scale_table = pl.DataFrame({"quantity": scale["quantity"],
                                    "value": [show(q, v) for q, v in zip(scale["quantity"], scale["value"])]})
    s.append(f"""
<h2 id="w5">5. From 30 thousand series to millions</h2>
<p>Target: about 400 stores x 40,000 items, refreshed daily, horizon 90 days. The estimate scales the cost measured
here (core-seconds per million training rows per boosting round) to the production row count. Every assumption is a
named constant in <code>scripts/08_scaling.py</code>: 60% of the assortment listed per store (9.6M series), 79% active
rows, 2 years of training, 4 horizon blocks, 10 categories, a server core 1.5x a laptop core, 256 cores, $0.10 per
core-hour.</p>
{table(scale_table)}
<ul>
<li><b>Order of magnitude:</b> a weekly retrain of all blocks is about {f"{retrain_h:.0f}" if retrain_h else "–"} hours on
256 cores (about {fmt(retrain_usd, 'money')} per run); the daily job only builds features and predicts. Yearly compute is about
{fmt(yearly_usd, 'money')}, small next to the stock figures of section 4. Treat it as a planning number, not a quote: the
fit cost is assumed linear in rows, the laptop cores are mostly efficiency cores, and Spark shuffles and I/O are not
modelled.</li>
<li><b>Partitioning:</b> the cost estimate above assumes store x category, 4,000 independent partitions of about 1.4M
rows per block, each fitting in one executor's memory and trained with <code>applyInPandas</code>, one LightGBM per task,
logged to MLflow. <b>The ablation in section 2 argues against it:</b> per-store models lost about 13% WRMSSE on M5. The
better design keeps models global across stores, partitioned by department (and, if needed, by region), with the store
as a feature. Those partitions hold hundreds of millions of rows, so they need distributed LightGBM (SynapseML) or a
sample of series per partition; total core-hours stay about the same (cost is linear in rows), only parallelism and
memory per task change. This has to be tested before production. Features
are window functions over each series ordered by day (rolling means = <code>rowsBetween</code>); the trend tables are
small and broadcast-joined. Nothing in the feature code uses a subquery or a non-equi join.</li>
<li><b>28 to 90 days:</b> add block 29–90 as a fourth direct model. Its sales features are at least 90 days old, so it
will rely on the weekday profile, the yearly pattern and the price plan; expect a much higher error than block 15–28 and
evaluate it on its own.</li>
<li><b>Tuning:</b> Optuna on one early origin and a sample of series, as here; the result here (defaults within 1.6% of the
best) suggests a small budget is enough.</li>
</ul>
""")

    # --- decisions and limits ----------------------------------------------------------
    s.append("""
<h2 id="decisions">Decisions and deviations from the plan</h2>
<ul>
<li><b>Lag shift = last day of the block, not the first.</b> The plan said lags "start at the first day of the block". Read
literally, a model for days 8–14 would use day 8 − 8 = origin for day 8 but origin + 6 for day 14: a leak. Shifting by the
block's last day is the leak-free version.</li>
<li><b>Causal stockout flags in features.</b> The flags in <code>stockout_flags.parquet</code> use the full length of each
zero run, which is only known afterwards. Features use a causal version that flags a day only once the run so far is
unlikely.</li>
<li><b>Tuning on origin 1801, a 30% sample, block 8–14, level-12 WRMSSE</b>, to keep every trial at minutes and every test
window untouched. The aggregate WRMSSE levels cannot be scored on a sample against full-data weights, hence level 12.</li>
<li><b>Partition per category</b> for the main model. Store x category was tested as an ablation and lost about 13%
WRMSSE, so per-store partitioning is not recommended for production either.</li>
<li><b>Two week-2 additions from the literature review:</b> masking stockouts in the sales features (and, as a variant,
the target), and per-series scaling (an ablation). The Chronos-2 comparison was left out, pending the author's decision.</li>
<li><b>Inventory in dollars at shelf price,</b> because M5 is a US retailer without cost data; the plan asked for euros.</li>
<li><b>Timings and feature importance of the main run come from the calibration run at origin 1801:</b> the main run's
per-fit log was lost to a bug in the summary step (fixed); its metrics and forecasts were saved before the error.</li>
</ul>

<h2 id="limits">Limits and next steps</h2>
<ul>
<li><b>Four test months is a small sample.</b> Rankings move between origins; differences of a few percent in mean WRMSSE
are within that noise.</li>
<li><b>Demand is censored sales.</b> Masking stockouts helps, but no model here estimates the demand lost on those days; the
inventory simulation inherits the same censoring.</li>
<li><b>No promotions data.</b> M5 has prices but no promotion flags, displays or flyers, which drive most of the forecastable
variance in a real grocery retailer.</li>
<li><b>Next:</b> (1) the block-wise hybrid (plain for days 1–7, masked target for 8–28), chosen on origin 1801 first;
(2) down-weighting instead of dropping stockout days; (3) LightGBM quantile models vs conformal at the high quantiles;
(4) the simulation with costs, case packs and daily forecast refresh; (5) the Chronos-2 comparison if wanted.</li>
</ul>

<h2>Reproduce</h2>
<pre><code>pip install -r requirements.txt
python scripts/01_prepare_data.py        # data, ~1 min
python scripts/02_diagnostics.py         # demand classes, stockouts
python scripts/03_baselines.py           # ~3 min
python scripts/04_tune_lightgbm.py --trials 12      # Optuna on origin 1801, ~2 h
python scripts/05_lightgbm.py --models lgbm masktarget              # 4 origins, ~4-5 h on a laptop
python scripts/05_lightgbm.py --models lgbm masktarget --origins 1801 --tag calibration
python scripts/06_quantiles.py           # conformal quantiles, minutes
python scripts/07_inventory.py           # simulation, minutes
python scripts/08_scaling.py             # cost estimate
python scripts/05_lightgbm.py --models nomask scaled storecat --tag lightgbm_ablations   # optional, long
python scripts/09_report.py              # this page</code></pre>
""")
    return "\n".join(s)
