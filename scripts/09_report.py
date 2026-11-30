"""
Final report: one self-contained HTML page (docs/report.html) with the results of every
week, the decisions behind them and their limits. Figures are embedded as base64 PNG
and every chart has its numbers in a table next to it.

Reads only files written by scripts 03-08 (outputs/*.csv, docs/figures/*.png) and the
narrative in docs/report_text.py, so the page can be rebuilt in seconds.
"""
import base64
import html
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import polars as pl

from src import config
from src.plotting import SERIES_COLORS, TEXT, TEXT_MUTED, save_figure

OUT = config.OUTPUT_DIR


def read(name: str) -> pl.DataFrame | None:
    path = OUT / f"{name}.csv"
    return pl.read_csv(path) if path.exists() else None


def fmt(value, kind: str) -> str:
    if value is None:
        return "–"
    if isinstance(value, str):
        return html.escape(value)
    if kind == "pct":
        return f"{100 * value:.1f}%"
    if kind == "signed_pct":
        return f"{100 * value:+.1f}%"
    if kind == "money":
        return f"${value:,.0f}"
    if kind == "int":
        return f"{value:,.0f}"
    if kind == "num2":
        return f"{value:,.2f}"
    return f"{value:.3f}"


def table(df: pl.DataFrame | None, kinds: dict | None = None, highlight: str | None = None) -> str:
    """HTML table; kinds maps column -> format; `highlight` bolds the row whose first cell matches."""
    if df is None:
        return '<p class="muted">Not available: the script that produces this table has not been run.</p>'
    kinds = kinds or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for row in df.iter_rows():
        cls = ' class="hl"' if highlight is not None and row[0] == highlight else ""
        cells = "".join(
            f'<td class="{"txt" if isinstance(v, str) else "num"}">{fmt(v, kinds.get(c, "num"))}</td>'
            for c, v in zip(df.columns, row)
        )
        rows.append(f"<tr{cls}>{cells}</tr>")
    return f'<div class="tbl"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def figure(name: str, alt: str) -> str:
    path = config.FIGURE_DIR / f"{name}.png"
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(alt)}"></figure>'


# ---------------------------------------------------------------
# Figures for week 2 (the others are written by scripts 02, 03, 06, 07)
# ---------------------------------------------------------------
def plot_all_models(by_origin: pl.DataFrame) -> None:
    """WRMSSE mean and range over the 4 origins, every model on one scale."""
    long = by_origin.unpivot(index="model", variable_name="origin", value_name="wrmsse")
    stats = long.group_by("model").agg(mean=pl.col("wrmsse").mean(), low=pl.col("wrmsse").min(),
                                       high=pl.col("wrmsse").max()).sort("mean", descending=True)
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * stats.height + 1))
    y = list(range(stats.height))
    for yi, (model, mean, low, high) in enumerate(stats.iter_rows()):
        color = {"LightGBM": SERIES_COLORS[0], "LightGBM masked target": SERIES_COLORS[1]}.get(
            model, SERIES_COLORS[2] if model.startswith("LightGBM") else TEXT_MUTED)
        ax.hlines(yi, low, high, color=color, linewidth=2)
        ax.scatter(mean, yi, color=color, s=60, zorder=3, edgecolor="white", linewidth=1.5)
        ax.annotate(f"{mean:.3f}", (high, yi), xytext=(6, 0), textcoords="offset points", va="center",
                    color=TEXT, fontsize=8)
    ax.set_yticks(y, stats["model"].to_list())
    ax.set_xlabel("WRMSSE (lower is better): mean and range over 4 origins")
    ax.grid(axis="y", visible=False)
    ax.set_title("Global LightGBM vs the baselines", pad=10)
    save_figure(fig, "all_models_wrmsse")


def plot_levels(levels: pl.DataFrame) -> None:
    """WRMSSE by hierarchy level: where in the hierarchy does LightGBM gain?"""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    names = [("weekday moving average 4w", TEXT_MUTED), ("LightGBM", SERIES_COLORS[0]),
             ("LightGBM masked target", SERIES_COLORS[1])]
    for name, color in names:
        if name not in levels.columns:
            continue
        ax.plot(levels["level"], levels[name], color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5)
        dy = {"LightGBM": 4, "LightGBM masked target": -6}.get(name, 0)  # these two end 0.006 apart
        ax.annotate(name, (12, levels[name][-1]), xytext=(6, dy), textcoords="offset points", va="center",
                    color=TEXT, fontsize=8)
    ax.set_xticks(list(range(1, 13)), ["total", "state", "store", "cat", "dept", "state\ncat", "state\ndept",
                                       "store\ncat", "store\ndept", "item", "item\nstate", "item\nstore"], fontsize=7)
    ax.set_xlim(0.6, 15.2)
    ax.set_ylabel("WRMSSE")
    ax.set_title("Error by hierarchy level (mean of 4 origins)")
    save_figure(fig, "lightgbm_by_level")


def plot_importance(imp: pl.DataFrame) -> None:
    top = imp.head(12).reverse()
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh(top["feature"], top["share"] * 100, color=SERIES_COLORS[0], height=0.6)
    for yi, v in enumerate(top["share"]):
        ax.annotate(f"{100 * v:.1f}%", (100 * v, yi), xytext=(4, 0), textcoords="offset points", va="center",
                    color=TEXT, fontsize=8)
    ax.set_xlabel("share of total gain, %")
    ax.grid(axis="y", visible=False)
    ax.set_title("What the model uses (LightGBM, all fits)")
    save_figure(fig, "lightgbm_importance")


def main() -> None:
    spec = importlib.util.spec_from_file_location("report_text", config.ROOT_DIR / "docs" / "report_text.py")
    text = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(text)

    tables = {name: read(name) for name in [
        "baselines_summary", "lightgbm_summary", "lightgbm_by_origin", "lightgbm_by_level", "lightgbm_by_week",
        "lightgbm_wape", "lightgbm_bias", "lightgbm_timings_mean", "lightgbm_importance_top",
        "lightgbm_ablations_summary", "lightgbm_ablations_wape", "lightgbm_ablations_bias", "lightgbm_ablations_by_origin",
        "lightgbm_ablations_timings_mean", "quantiles_summary", "quantiles_by_group", "inventory_curves",
        "inventory_at_service", "inventory_value_of_accuracy", "scaling_estimate", "lgbm_tuning_trials",
        "baselines_by_origin", "baselines_wape", "calibration_summary", "calibration_importance_top",
        "calibration_timings_mean", "diag_demand_classes", "diag_probable_stockouts", "quantiles_by_origin",
    ]}
    # The main run lost its per-fit timings and importance (a bug fixed afterwards); the calibration
    # run at origin 1801 has the same models and setup, so it stands in.
    for name in ["timings_mean", "importance_top"]:
        if tables[f"lightgbm_{name}"] is None and tables[f"calibration_{name}"] is not None:
            tables[f"lightgbm_{name}"] = tables[f"calibration_{name}"]
            tables[f"{name}_source"] = "calibration"
    if tables["lightgbm_by_week"] is not None:  # pivot columns come out in arbitrary order
        tables["lightgbm_by_week"] = tables["lightgbm_by_week"].select(
            "model", *sorted(c for c in tables["lightgbm_by_week"].columns if c != "model"))
    if tables["lightgbm_by_origin"] is not None and tables["baselines_by_origin"] is not None:
        by_origin = pl.concat([
            tables["baselines_by_origin"].filter(pl.col("model") != "weekday moving average 4w")
            .with_columns(pl.col(c).cast(pl.Float64) for c in tables["baselines_by_origin"].columns[1:]),
            tables["lightgbm_by_origin"].with_columns(pl.col(c).cast(pl.Float64)
                                                      for c in tables["lightgbm_by_origin"].columns[1:]),
            *([tables["lightgbm_ablations_by_origin"].filter(pl.col("model") != "weekday moving average 4w")
               .with_columns(pl.col(c).cast(pl.Float64) for c in tables["lightgbm_ablations_by_origin"].columns[1:])]
              if tables["lightgbm_ablations_by_origin"] is not None else []),
        ], how="diagonal")
        tables["all_by_origin"] = by_origin
        plot_all_models(by_origin)
    if tables["lightgbm_by_level"] is not None:
        plot_levels(tables["lightgbm_by_level"])
    if tables["lightgbm_importance_top"] is not None:
        plot_importance(tables["lightgbm_importance_top"])

    if tables["quantiles_summary"] is not None:  # redraw with the corrected title without rerunning 06
        spec06 = importlib.util.spec_from_file_location("quantiles", config.ROOT_DIR / "scripts" / "06_quantiles.py")
        quantiles = importlib.util.module_from_spec(spec06)
        spec06.loader.exec_module(quantiles)
        quantiles.plot_calibration(tables["quantiles_summary"])

    if tables["inventory_curves"] is not None:  # redraw with the shared model colours without rerunning 07
        spec07 = importlib.util.spec_from_file_location("inventory", config.ROOT_DIR / "scripts" / "07_inventory.py")
        inventory = importlib.util.module_from_spec(spec07)
        spec07.loader.exec_module(inventory)
        inventory.plot_curves(tables["inventory_curves"])

    body = text.build(tables, table, figure, fmt)
    head = ('<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>Retail Forecasting Report</title><style>{CSS}</style>")
    out = config.ROOT_DIR / "docs" / "report.html"
    out.write_text(f'<!doctype html><html lang="en"><head>{head}</head><body><main>{body}</main></body></html>',
                   encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


CSS = """
:root { --bg:#ffffff; --surface:#f6f7f9; --text:#191919; --muted:#666666; --line:#e6e6e6; --accent:#257de0;
        --good:#008a17; --warn:#b45309; }
@media (prefers-color-scheme: dark) { :root { --bg:#16181c; --surface:#1f2228; --text:#ececec; --muted:#a0a4ab;
        --line:#30343b; --accent:#5aa2f0; --good:#4cc36a; --warn:#f0a050; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--text);
       font: 15px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width: 1000px; margin: 0 auto; padding: 32px 20px 80px; }
h1 { font-size: 28px; line-height: 1.2; margin: 0 0 6px; }
h2 { font-size: 21px; margin: 44px 0 10px; padding-top: 14px; border-top: 1px solid var(--line); }
h3 { font-size: 16px; margin: 24px 0 6px; }
p, li { max-width: 78ch; }
.muted, .sub { color: var(--muted); }
.answer { font-size: 17px; background: var(--surface); border-left: 4px solid var(--accent);
          padding: 14px 18px; border-radius: 6px; margin: 18px 0; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 18px 0; }
.kpi { background: var(--surface); border-radius: 8px; padding: 12px 14px; }
.kpi .v { font-size: 24px; font-weight: 650; font-variant-numeric: tabular-nums; }
.kpi .l { color: var(--muted); font-size: 13px; }
.tbl { overflow-x: auto; margin: 10px 0 18px; }
table { border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { padding: 5px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { text-align: left; color: var(--muted); font-weight: 600; }
td.num { text-align: right; } td.txt { text-align: left; }
tr.hl td { font-weight: 650; }
figure { margin: 14px 0; } figure img { max-width: 100%; height: auto; border-radius: 6px; background: #fff; }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 18px; align-items: start; }
.tag { display: inline-block; font-size: 12px; padding: 1px 8px; border-radius: 10px; background: var(--surface);
       color: var(--muted); margin-right: 6px; }
.ok { color: var(--good); font-weight: 600; } .no { color: var(--warn); font-weight: 600; }
details { background: var(--surface); border-radius: 6px; padding: 8px 14px; margin: 10px 0; }
summary { cursor: pointer; font-weight: 600; }
code { font-size: 13px; background: var(--surface); padding: 1px 5px; border-radius: 4px; }
"""

if __name__ == "__main__":
    main()
