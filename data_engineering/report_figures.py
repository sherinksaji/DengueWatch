"""
DengueWatch report figures, in the style of Huang et al. (WWW '26).

FIGURE  density_map(...)        Population per km² by subzone or planning area, with stepped
                                colour classes, north arrow and scale bar (Huang et al. Fig. 3).
TABLE   yearly_performance(...) Forecasting performance per year: accuracy (mean, sd over weeks),
                                precision, recall, F1 (Huang et al. Table 1), plus the base rate
                                and PR-AUC that Table 1 does not report.
        rolling_predictions(...) Out-of-sample predictions for every year: train on all earlier
                                years, predict the next one (never uses the future).

Each figure and table is recreated by one command (see the __main__ block), as the brief requires.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

import data_engineering.geo_pipeline as gp
import modelling.metrics

DENSITY_BINS = [
    0,
    10,
    100,
    1000,
    5000,
    10000,
    20000,
    30000,
    40000,
    50000,
]  # residents per km² (Huang Fig. 3)


# ================================================================ boundaries + population
def load_subzones(path) -> "gpd.GeoDataFrame":
    """URA Master Plan 2019 subzone polygons -> columns subzone, planning_area, area_km2, geometry (SVY21)."""
    import geopandas as gpd

    g = gpd.read_file(path)

    def field(name):
        if name in g.columns:
            return g[name]
        return g["Description"].str.extract(rf"{name}</th>\s*<td>([^<]+)</td>")[0]

    g = g.assign(
        subzone=field("SUBZONE_N").str.strip().str.upper(),
        planning_area=field("PLN_AREA_N").str.strip().str.upper(),
    )[["subzone", "planning_area", "geometry"]]
    g = g.to_crs(gp.SVY21).dissolve(by=["subzone", "planning_area"]).reset_index()
    g["area_km2"] = g.geometry.area / 1e6
    return g


def population_by(path, level: str, year: int | None = None) -> pd.DataFrame:
    """SingStat residents table (columns like PA, SZ, AG, Sex, Pop, Time) summed to one row per
    subzone or planning area for one year (latest year if not given)."""
    p = pd.read_csv(path, encoding="utf-8-sig")
    cols = {c.lower(): c for c in p.columns}
    pick = lambda *keys: next(
        cols[k] for k in cols if any(k == x or x in k for x in keys)
    )
    key = pick("sz", "subzone") if level == "subzone" else pick("pa", "planning area")
    pop, yr = pick("pop"), pick("time", "year")
    p[pop] = pd.to_numeric(p[pop], errors="coerce").fillna(0)
    year = year or int(p[yr].max())
    out = (
        p[p[yr] == year].groupby(p[key].astype(str).str.strip().str.upper())[pop].sum()
    )
    return out.rename("population").rename_axis(level).reset_index().assign(year=year)


# ================================================================ figure
def _north_arrow(ax, x=0.06, y=0.88):
    ax.annotate(
        "N",
        xy=(x, y + 0.07),
        xytext=(x, y),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5),
    )


def _scale_bar(ax, km_ticks=(0, 2.5, 5, 10, 15, 20)):
    """Alternating black/white bar in map units (SVY21 metres), lower right."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0 - 0.14 * (y1 - y0), y1)  # make a margin below the map for the bar
    start, base, h = (
        x1 - (km_ticks[-1] * 1000),
        y0 - 0.07 * (y1 - y0),
        0.012 * (y1 - y0),
    )
    for i, (a, b) in enumerate(zip(km_ticks[:-1], km_ticks[1:])):
        ax.add_patch(
            plt.Rectangle(
                (start + a * 1000, base),
                (b - a) * 1000,
                h,
                facecolor="black" if i % 2 == 0 else "white",
                edgecolor="black",
                lw=0.8,
            )
        )
    for k in km_ticks:
        ax.text(
            start + k * 1000,
            base - 1.8 * h,
            f"{k:g}",
            ha="center",
            va="top",
            fontsize=8,
        )
    ax.text(
        start + km_ticks[-1] * 1000,
        base + 2.2 * h,
        "Kilometers",
        ha="right",
        fontsize=8,
    )


def density_map(polygons, population: pd.DataFrame, key: str, out_png, title=None):
    """polygons: GeoDataFrame with `key` + area_km2 (SVY21). population: `key`, population.
    Areas with no residents are drawn in the lightest class."""
    data = polygons.merge(population[[key, "population"]], on=key, how="left")
    data["density"] = data["population"].fillna(0) / data["area_km2"]
    missing = data.loc[data["population"].isna(), key].tolist()
    if missing:
        print(f"{len(missing)} {key}s without population (drawn as 0):", missing[:8])

    colours = plt.cm.Blues(np.linspace(0.12, 0.95, len(DENSITY_BINS) - 1))
    cmap, norm = ListedColormap(colours), BoundaryNorm(
        DENSITY_BINS, len(DENSITY_BINS) - 1, clip=True
    )
    fig, ax = plt.subplots(figsize=(10, 6.2))
    data.plot(
        column="density",
        cmap=cmap,
        norm=norm,
        edgecolor="#5a6b7a",
        linewidth=0.35,
        ax=ax,
    )
    ax.set_axis_off()
    ax.set_aspect("equal")
    _north_arrow(ax)
    _scale_bar(ax)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(
        sm, ax=ax, ticks=DENSITY_BINS, fraction=0.03, pad=0.01, spacing="uniform"
    )
    cb.ax.set_title("population\nper km²", fontsize=9, loc="left")
    cb.ax.tick_params(labelsize=8)
    year = population["year"].iloc[0] if "year" in population else ""
    ax.set_title(
        title or f"Population density by {key.replace('_', ' ')}, {year}", fontsize=12
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved {out_png}")
    return data


# ================================================================ table
def rolling_predictions(
    t: pd.DataFrame,
    features: list,
    make_model=None,
    years=range(2014, 2021),
    subset="new_eligible",
) -> pd.DataFrame:
    """For each year Y: train on every earlier year, predict Y. Returns rows with year, y_next, prob.
    subset='new_eligible' -> new-hotspot setting; subset=None -> all area-weeks."""
    if (
        make_model is None
    ):  # default model only loads if you ask for predictions without your own model
        try:
            import ml_scratch as ms_models
        except ImportError:
            raise ImportError(
                "rolling_predictions needs a model: pass make_model=lambda: YourModel()"
            )
        make_model = lambda: ms_models.LogisticRegression()
    d = t.dropna(subset=["y_next", *features]).copy()
    if subset:
        d = d[d[subset]]
    d["year"] = d["target_week"].dt.year
    out = []
    for y in years:
        tr, te = d[d["year"] < y], d[d["year"] == y]
        if te.empty or tr["y_next"].sum() == 0:
            continue
        mu, sd = tr[features].mean(), tr[features].std(ddof=0).replace(
            0, 1
        )  # standardise on training years
        sc = type(
            "Scaler", (), {"transform": lambda self, X: ((X - mu) / sd).to_numpy(float)}
        )()
        m = make_model().fit(sc.transform(tr[features]), tr["y_next"].to_numpy())
        out.append(
            te[["planning_area", "target_week", "year", "y_next"]].assign(
                prob=m.predict_proba(sc.transform(te[features]))
            )
        )
    return pd.concat(out, ignore_index=True)


def yearly_performance(
    pred: pd.DataFrame, rule="mean+sd", threshold=0.5
) -> pd.DataFrame:
    """Per year: accuracy (mean, sd over weeks), precision, recall, F1, plus base rate and PR-AUC.
    rule='mean+sd': flag an area when its score exceeds that week's mean + 1 sd of scores
                    (Huang et al.'s indicator J); rule='threshold': flag when prob >= threshold.
    """
    p = pred.copy()
    if rule == "mean+sd":
        g = p.groupby("target_week")["prob"]
        p["flag"] = p["prob"] > g.transform("mean") + g.transform("std").fillna(0)
    else:
        p["flag"] = p["prob"] >= threshold
    rows = []
    for y, d in p.groupby("year"):
        weekly_acc = d.groupby("target_week").apply(
            lambda w: (w["flag"] == (w["y_next"] == 1)).mean(), include_groups=False
        )
        prec, rec, f1 = metrics.precision_recall_f1(d["y_next"], d["flag"])
        rows.append(
            {
                "Year": y,
                "Accuracy (mean, sd)": f"{weekly_acc.mean():.4f}, {weekly_acc.std():.4f}",
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F-1": round(f1, 4),
                "Base rate": round(d["y_next"].mean(), 4),
                "PR-AUC": round(metrics.average_precision(d["y_next"], d["prob"]), 4),
                "Weeks": d["target_week"].nunique(),
                "Positives": int(d["y_next"].sum()),
            }
        )
    return pd.DataFrame(rows)


def table_png(table: pd.DataFrame, out_png, title):
    """Render the table as an image with alternating row shading, for slides or the report."""
    fmt = lambda v: (
        f"{v:.4f}" if isinstance(v, float) else str(v)
    )  # same decimals everywhere
    cells = [[fmt(v) for v in row] for row in table.itertuples(index=False)]
    fig, ax = plt.subplots(figsize=(1.45 * len(table.columns), 0.42 * (len(table) + 2)))
    ax.axis("off")
    tb = ax.table(
        cellText=cells, colLabels=table.columns, loc="center", cellLoc="center"
    )
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.auto_set_column_width(
        list(range(len(table.columns)))
    )  # widen columns to fit headers
    tb.scale(1, 1.35)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#999999")
        if r == 0:
            cell.set_text_props(fontweight="bold")
        elif r % 2 == 1:
            cell.set_facecolor("#FBEDEF")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")
