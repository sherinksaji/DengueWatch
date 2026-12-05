"""
DengueWatch distance features.

Part 1  build_distance_table(areas)
        Distance between every pair of planning areas, from the URA polygons (SVY21, metres).
        edge_km   = boundary to boundary (0 when the two areas touch)
        centre_km = centre to centre

Part 2  add_distance_features(t, dist)
        For each area and week t (using only week t's hotspot status):
        nearest_hot_km = distance to the nearest OTHER area that is a hotspot this week
                         (capped at CAP_KM when no other area is a hotspot)
        hot_neighbours = number of touching areas that are hotspots this week
        Weeks with no snapshot stay missing (NaN).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

CAP_KM = 30.0       # used when no other area is a hotspot; Singapore is ~50 km wide
TOUCH_KM = 0.05     # areas closer than 50 m count as neighbours (absorbs tiny boundary gaps)


def build_distance_table(areas) -> pd.DataFrame:
    """areas: GeoDataFrame with planning_area + geometry in SVY21 (from geo_pipeline)."""
    pairs = areas[["planning_area", "geometry"]].values
    rows = []
    for (a, ga), (b, gb) in itertools.product(pairs, repeat=2):
        if a != b:
            rows.append({"from_area": a, "to_area": b,
                         "edge_km": ga.distance(gb) / 1000,
                         "centre_km": ga.centroid.distance(gb.centroid) / 1000})
    return pd.DataFrame(rows)


def add_distance_features(t: pd.DataFrame, dist: pd.DataFrame, measure: str = "edge_km",
                          cap_km: float = CAP_KM) -> pd.DataFrame:
    """t: one row per planning_area x week_start with a 'hot' column (1/0/NaN)."""
    names = sorted(set(t["planning_area"]) & set(dist["from_area"]))
    D = np.array(dist.pivot(index="from_area", columns="to_area", values=measure)
                     .reindex(index=names, columns=names), dtype=float)  # writable copy
    np.fill_diagonal(D, np.inf)                       # an area is not its own neighbour
    E = np.array(dist.pivot(index="from_area", columns="to_area", values="edge_km")
                     .reindex(index=names, columns=names), dtype=float)
    np.fill_diagonal(E, np.inf)
    touching = E <= TOUCH_KM

    H = (t.pivot(index="week_start", columns="planning_area", values="hot")
          .reindex(columns=names))                    # weeks x areas, NaN = no snapshot
    hot = H.fillna(0).to_numpy() == 1                 # missing counts as "not known hot"
    # nearest[w, a] = min over b of D[a, b] where b is hot in week w
    masked = np.where(hot[:, None, :], D[None, :, :], np.inf)
    nearest = np.minimum(masked.min(axis=2), cap_km)
    neighbours = (hot[:, None, :] & touching[None, :, :]).sum(axis=2).astype(float)
    week_missing = H.isna().all(axis=1).to_numpy()    # whole week without a snapshot
    nearest[week_missing] = np.nan
    neighbours[week_missing] = np.nan

    def long(values, name):  # weeks x areas matrix -> long table 
        wide = pd.DataFrame(values, index=H.index, columns=names).rename_axis("week_start").reset_index()
        return wide.melt(id_vars="week_start", var_name="planning_area", value_name=name)
    feats = long(nearest, "nearest_hot_km").merge(long(neighbours, "hot_neighbours"),
                                                  on=["week_start", "planning_area"])
    return t.drop(columns=["nearest_hot_km", "hot_neighbours"], errors="ignore").merge(
        feats, on=["planning_area", "week_start"], how="left")
