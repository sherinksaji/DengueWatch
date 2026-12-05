"""
DengueWatch geospatial pipeline.

Steps
  1. Load URA Master Plan 2019 planning-area boundaries.
  2. Load dengue case localities (SGCharts CSVs or any table with lat/lon).
  3. Geocode localities that have no coordinates (OneMap), with a cache.
  4. Spatial join: put each locality inside its planning area (SVY21, EPSG:3414).
  5. Build the area x week table and the hotspot label.
  6. Draw maps: a static choropleth (report) and an interactive one (dashboard).

Run from the command line, e.g.
  python geo_pipeline.py --areas data/raw/planning_areas.geojson \
      --localities data/interim/localities.csv --week 2020-05-04 --out results/maps
"""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import requests

WGS84 = "EPSG:4326"  # latitude / longitude
SVY21 = "EPSG:3414"  # Singapore's metre-based grid; use it for joins and distances
HOTSPOT_THRESHOLD = 3  # c: case locations per area-week (Huang et al.)

# Planning areas with few or no residents. Check the names against boundary file.
NON_RESIDENTIAL = {
    "CENTRAL WATER CATCHMENT",
    "WESTERN WATER CATCHMENT",
    "NORTH-EASTERN ISLANDS",
    "SOUTHERN ISLANDS",
    "WESTERN ISLANDS",
    "SIMPANG",
    "LIM CHU KANG",
    "MANDAI",
    "TENGAH",
    "PAYA LEBAR",
    "TUAS",
    "PIONEER",
    "SUNGEI KADUT",
    "CHANGI BAY",
    "MARINA SOUTH",
    "MARINA EAST",
    "STRAITS VIEW",
    "BOON LAY",
    "SELETAR",
    "MUSEUM",
}


#  1. boundaries
# data.gov.sg dataset IDs (URA Master Plan 2019, "No Sea" = coastline-clipped polygons)
PLANNING_AREA_DATASET = "d_4765db0e87b9c86336792efe8a1f7a66"  # 55 planning areas
SUBZONE_DATASET = (
    "d_8594ae9ff96d0c708bc2af633048edfb"  # 332 subzones (Huang et al. scale)
)


def download_boundaries(
    dataset_id: str = PLANNING_AREA_DATASET,
    out_path: str | Path = "data/raw/planning_areas.geojson",
) -> Path:
    """Download a boundary GeoJSON from data.gov.sg (free, no key needed). Skips if already saved."""
    out_path = Path(out_path)
    if out_path.exists():
        return out_path
    api = f"https://api-open.data.gov.sg/v1/public/api/datasets/{dataset_id}/poll-download"
    meta = requests.get(api, timeout=60)
    meta.raise_for_status()
    file_url = meta.json()["data"]["url"]  # short-lived link to the actual file
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(requests.get(file_url, timeout=120).content)
    print(f"Downloaded {out_path}")
    return out_path


def load_planning_areas(path: str | Path) -> gpd.GeoDataFrame:
    """Load planning-area polygons and return columns [planning_area, geometry] in SVY21.

    The data.gov.sg GeoJSON sometimes stores the area name inside an HTML table in a
    'Description' field instead of a plain column, so both layouts are handled.
    """
    gdf = gpd.read_file(path)
    if "PLN_AREA_N" in gdf.columns:
        names = gdf["PLN_AREA_N"]
    elif "Description" in gdf.columns:
        names = gdf["Description"].str.extract(r"PLN_AREA_N</th>\s*<td>([^<]+)</td>")[0]
    else:
        raise ValueError(f"No planning-area name column found in {list(gdf.columns)}")
    gdf = gdf.assign(planning_area=names.str.strip().str.upper())[
        ["planning_area", "geometry"]
    ]
    gdf = (
        gdf.to_crs(SVY21).dissolve(by="planning_area").reset_index()
    )  # one row per area
    gdf["area_km2"] = gdf.geometry.area / 1e6  # SVY21 is in metres, so area is in m²
    return gdf


def add_density(
    areas: gpd.GeoDataFrame,
    population: pd.DataFrame,
    name_col="planning_area",
    pop_col="population",
) -> gpd.GeoDataFrame:
    """Join SingStat residents by planning area and compute residents per km²."""
    pop = population.assign(**{name_col: population[name_col].str.strip().str.upper()})
    out = areas.merge(pop[[name_col, pop_col]], on=name_col, how="left")
    out["density_per_km2"] = out[pop_col] / out["area_km2"]
    return out


def residential_only(areas: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return areas[~areas["planning_area"].isin(NON_RESIDENTIAL)].reset_index(drop=True)


# 2. localities
def load_localities(
    path: str | Path,
    date_col="Date",
    address_col="Street Address",
    lat_col="Latitude",
    lon_col="Longitude",
    date_format="%y%m%d",
) -> pd.DataFrame:
    """Load case localities. Defaults match the SGCharts CSVs (Date is YYMMDD, e.g. 140812).

    Pass other column names / date_format=None for files laid out differently.
    Output columns: snapshot_date, address, lat, lon (lat/lon may be empty).
    """
    df = pd.read_csv(path, dtype={date_col: str})
    out = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(df[date_col], format=date_format),
            "address": df[address_col]
            .astype(str)
            .str.strip()
            .str.upper()
            .str.replace(r"\s+", " ", regex=True),
            "lat": pd.to_numeric(df.get(lat_col), errors="coerce"),
            "lon": pd.to_numeric(df.get(lon_col), errors="coerce"),
        }
    )
    return out.drop_duplicates()


# 3. geocoding
ONEMAP_URL = "https://www.onemap.gov.sg/api/common/elastic/search"


def onemap_search(query: str, token: str | None = None) -> tuple[float, float] | None:
    """Return (lat, lon) for an address using OneMap, or None if not found."""
    headers = {"Authorization": token} if token else {}
    params = {
        "searchVal": query,
        "returnGeom": "Y",
        "getAddrDetails": "Y",
        "pageNum": 1,
    }
    r = requests.get(ONEMAP_URL, params=params, headers=headers, timeout=30)
    r.raise_for_status()
    results = r.json().get("results", [])
    if not results:
        return None
    return float(results[0]["LATITUDE"]), float(results[0]["LONGITUDE"])


def to_search_string(address: str) -> str:
    """'TAH CHING ROAD (BLK 330)' or 'BISHAN STREET 22 (BLOCK 232)' -> '330 TAH CHING ROAD'."""
    m = re.match(r"(.+?)\s*\(BL(?:OC)?K\s*([0-9A-Z]+)\)", address)
    return f"{m.group(2)} {m.group(1)}" if m else address


def geocode_missing(
    localities: pd.DataFrame, cache_path: str | Path, pause: float = 0.25
) -> pd.DataFrame:
    """Fill missing lat/lon with OneMap. Results are cached so each address is looked up once."""
    cache_path = Path(cache_path)
    cache = (
        pd.read_csv(cache_path)
        if cache_path.exists()
        else pd.DataFrame(columns=["address", "lat", "lon"])
    )
    known = dict(zip(cache["address"], zip(cache["lat"], cache["lon"])))
    token = os.environ.get("ONEMAP_TOKEN")

    todo = localities.loc[localities["lat"].isna(), "address"].unique()
    new_rows = []
    for addr in todo:
        if addr in known:
            continue
        hit = onemap_search(to_search_string(addr), token)
        known[addr] = hit if hit else (None, None)
        new_rows.append({"address": addr, "lat": known[addr][0], "lon": known[addr][1]})
        time.sleep(pause)  # be polite to the API
    if new_rows:
        cache = pd.concat([cache, pd.DataFrame(new_rows)], ignore_index=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache.to_csv(cache_path, index=False)

    out = localities.copy()
    missing = out["lat"].isna()
    if missing.any():  # only fill when something is missing; keep the columns numeric
        found = out.loc[missing, "address"].map(lambda a: known.get(a, (None, None)))
        out.loc[missing, "lat"] = pd.to_numeric(found.str[0], errors="coerce").astype(
            float
        )
        out.loc[missing, "lon"] = pd.to_numeric(found.str[1], errors="coerce").astype(
            float
        )
    out["geo_source"] = "sgcharts"
    out.loc[missing, "geo_source"] = "onemap"
    print(f"Geocoded {missing.sum()} rows; still missing: {out['lat'].isna().sum()}")
    return out


# 4. spatial join
def assign_planning_area(
    localities: pd.DataFrame, areas: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Put each locality inside a planning area. Rows outside every polygon are dropped and counted."""
    pts = gpd.GeoDataFrame(
        localities.dropna(subset=["lat", "lon"]),
        geometry=gpd.points_from_xy(
            localities.dropna(subset=["lat", "lon"])["lon"],
            localities.dropna(subset=["lat", "lon"])["lat"],
        ),
        crs=WGS84,
    ).to_crs(SVY21)
    joined = gpd.sjoin(
        pts, areas[["planning_area", "geometry"]], how="left", predicate="within"
    )
    unmatched = joined["planning_area"].isna().sum()
    if unmatched:
        print(f"Warning: {unmatched} localities fell outside every planning area")
    return joined.dropna(subset=["planning_area"]).drop(columns="index_right")


# 5. area x week table
def build_area_week(
    joined: gpd.GeoDataFrame,
    areas: gpd.GeoDataFrame,
    threshold: int = HOTSPOT_THRESHOLD,
) -> pd.DataFrame:
    """One row per planning area per week, with locality count and hotspot label.

    Weeks with a snapshot but no localities in an area get 0.
    Weeks with no snapshot at all are not created here; mark them missing later.
    """
    df = joined.assign(
        week_start=joined["snapshot_date"].dt.to_period("W-SUN").dt.start_time
    )
    counts = (
        df.groupby(["planning_area", "week_start"])["address"]
        .nunique()
        .rename("n_localities")
        .reset_index()
    )
    weeks = df["week_start"].drop_duplicates().sort_values()
    grid = pd.MultiIndex.from_product(
        [areas["planning_area"], weeks], names=["planning_area", "week_start"]
    ).to_frame(index=False)
    table = grid.merge(counts, how="left").fillna({"n_localities": 0})
    table["n_localities"] = table["n_localities"].astype(int)
    table["hotspot"] = (table["n_localities"] >= threshold).astype(int)
    return table


# weather stations
def nearest_station(
    areas: gpd.GeoDataFrame,
    stations: pd.DataFrame,
    lat_col="latitude",
    lon_col="longitude",
    id_col="station_id",
) -> pd.DataFrame:
    """Match each planning area (its inside point) to the nearest weather station."""
    st = gpd.GeoDataFrame(
        stations,
        geometry=gpd.points_from_xy(stations[lon_col], stations[lat_col]),
        crs=WGS84,
    ).to_crs(SVY21)
    centres = areas.copy()
    centres["geometry"] = centres.representative_point()
    m = gpd.sjoin_nearest(centres, st[[id_col, "geometry"]], distance_col="distance_m")
    return m[["planning_area", id_col, "distance_m"]]


# 6. maps
COUNT_BINS = [0, 1, 3, 10, 30, 100, np.inf]  # case-location classes for maps
COUNT_LABELS = ["0", "1–2", "3–9 (hotspot)", "10–29", "30–99", "100+"]


def _north_arrow(ax, x=0.05, y=0.86):
    ax.annotate(
        "N",
        xy=(x, y + 0.08),
        xytext=(x, y),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5),
    )


def _scale_bar(ax, km_ticks=(0, 2.5, 5, 10, 15, 20)):
    """Alternating bar in map units (SVY21 metres), in a margin below the map."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0 - 0.14 * (y1 - y0), y1)
    start, base, h = x1 - km_ticks[-1] * 1000, y0 - 0.07 * (y1 - y0), 0.012 * (y1 - y0)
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


def static_map(
    areas: gpd.GeoDataFrame,
    table: pd.DataFrame,
    week: str,
    out_png: str | Path,
    value_col="n_localities",
    base: gpd.GeoDataFrame | None = None,
    source="Data: NEA dengue clusters, archived by SGCharts; boundaries: URA Master Plan 2019",
):
    """Choropleth of one week for the report (PNG).

    areas: residential planning areas that have data (coloured by case-location class).
    base:  ALL planning areas, drawn underneath in light grey so the whole island shows.
           Defaults to loading every planning area from the downloaded boundary file.
    Hotspots (3+ locations) get a bold outline."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    if base is None:
        base = load_planning_areas(download_boundaries())
    wk = pd.Timestamp(week).to_period("W-SUN").start_time
    data = areas.merge(table[table["week_start"] == wk], on="planning_area", how="left")
    n_hot = int((data["hotspot"] == 1).sum())

    colours = ["#fff7ec", "#fee8c8", "#fdbb84", "#fc8d59", "#d7301f", "#7f0000"]
    cmap, norm = ListedColormap(colours), BoundaryNorm(
        COUNT_BINS[:-1] + [1e9], len(colours)
    )
    fig, ax = plt.subplots(figsize=(13, 7))
    base.plot(
        ax=ax, color="#e9ecef", edgecolor="#b8bec4", linewidth=0.4
    )  # whole island
    data.plot(
        column=value_col,
        cmap=cmap,
        norm=norm,
        ax=ax,
        edgecolor="#6b6b6b",
        linewidth=0.4,
        missing_kwds={"color": "#e9ecef", "edgecolor": "#b8bec4", "hatch": "//"},
    )
    data[data["hotspot"] == 1].boundary.plot(ax=ax, color="black", linewidth=1.6)
    ax.set_axis_off()
    ax.set_aspect("equal")
    _north_arrow(ax)
    _scale_bar(ax)

    handles = [
        Patch(facecolor=c, edgecolor="#6b6b6b", label=l)
        for c, l in zip(colours, COUNT_LABELS)
    ]
    handles += [
        Patch(
            facecolor="white",
            edgecolor="black",
            linewidth=1.6,
            label="hotspot (bold outline)",
        ),
        Patch(
            facecolor="#e9ecef", edgecolor="#b8bec4", label="non-residential / no data"
        ),
    ]
    ax.legend(
        handles=handles,
        title="Case locations",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        fontsize=9,
        title_fontsize=10,
        frameon=False,
    )
    ax.set_title(
        f"Dengue case locations by planning area, week of {wk:%d %b %Y}  "
        f"({n_hot} of {len(data)} residential areas are hotspots)",
        fontsize=12,
    )
    fig.text(0.01, 0.01, source, fontsize=7, color="#555555")
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved {out_png}")


def interactive_map(
    areas: gpd.GeoDataFrame,
    table: pd.DataFrame,
    week: str,
    out_html: str | Path,
    value_col="n_localities",
):
    """Interactive choropleth (HTML) for the dashboard. Hover to see each area's values."""
    import folium

    wk = pd.Timestamp(week).to_period("W-SUN").start_time
    data = areas.merge(
        table[table["week_start"] == wk], on="planning_area", how="left"
    ).to_crs(WGS84)
    data[value_col] = data[value_col].fillna(0)
    data["hotspot"] = data["hotspot"].fillna(0).astype(int)
    data["week_start"] = data["week_start"].astype(
        str
    )  # dates must be text for the web map
    m = folium.Map(location=[1.3521, 103.8198], zoom_start=11, tiles="OpenStreetMap")
    folium.Choropleth(
        geo_data=data.to_json(),
        data=data,
        columns=["planning_area", value_col],
        key_on="feature.properties.planning_area",
        fill_color="OrRd",
        fill_opacity=0.75,
        line_opacity=0.4,
        legend_name=f"Dengue case locations, week of {wk:%d %b %Y}",
    ).add_to(m)
    folium.GeoJson(
        data.to_json(),
        style_function=lambda f: {"fillOpacity": 0, "weight": 0},
        tooltip=folium.GeoJsonTooltip(
            fields=["planning_area", value_col, "hotspot"],
            aliases=["Area", "Case locations", "Hotspot"],
        ),
    ).add_to(m)
    m.save(str(out_html))
    print(f"Saved {out_html}")
    return m


# command line
def main():
    ap = argparse.ArgumentParser(description="DengueWatch geospatial pipeline")
    ap.add_argument(
        "--areas",
        default="data/raw/planning_areas.geojson",
        help="Planning-area boundary GeoJSON (downloaded from data.gov.sg if missing)",
    )
    ap.add_argument(
        "--localities",
        default="data_engineering/data/sgcharts_weekly.csv",
        help="CSV of case localities",
    )
    ap.add_argument("--week", default="2020-05-04", help="Any date in the week to map")
    ap.add_argument("--out", default="results/maps")
    ap.add_argument("--cache", default="data/interim/geocode_cache.csv")

    args, _ = ap.parse_known_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    areas = residential_only(
        load_planning_areas(download_boundaries(out_path=args.areas))
    )
    locs = geocode_missing(load_localities(args.localities), args.cache)
    joined = assign_planning_area(locs, areas)
    table = build_area_week(joined, areas)
    table.to_csv(out / "area_week.csv", index=False)
    static_map(areas, table, args.week, out / "map_week.png")
    interactive_map(areas, table, args.week, out / "map_week.html")


if __name__ == "__main__":
    main()
