"""Hex grid, demand model and road travel times.

Demand is not observable from public data, so it is MODELLED from OpenStreetMap and treated as an
assumption to stress-test, not a fact. Three definitions are built; the network design is then
checked for robustness across all of them.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import h3
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from shapely.geometry import Polygon

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
H3_RES = 8                      # ~0.74 km² hexagons, ~460 m edge
METRIC_CRS = 32643              # UTM 43N (Bengaluru)

# Two-wheeler riding speeds by road class (km/h). Peak reflects Bengaluru evening traffic.
PEAK_KMH = {"motorway": 28, "trunk": 24, "primary": 20, "secondary": 18, "tertiary": 17,
            "unclassified": 15, "residential": 14, "living_street": 10, "service": 10}
OFFPEAK_FACTOR = 1.45


# --- grid ------------------------------------------------------------------------------------
def hex_grid(boundary: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    shape = h3.geo_to_h3shape(boundary.geometry.iloc[0].__geo_interface__)
    cells = sorted(h3.h3shape_to_cells(shape, H3_RES))
    polys = [Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in cells]
    g = gpd.GeoDataFrame({"h3": cells}, geometry=polys, crs=4326)
    cent = [h3.cell_to_latlng(c) for c in cells]
    g["lat"], g["lng"] = [c[0] for c in cent], [c[1] for c in cent]
    return g


# --- demand -------------------------------------------------------------------------------------
LEVEL_DEFAULT = {"apartments": 8, "residential": 3, "dormitory": 4, "house": 2, "detached": 2,
                 "terrace": 2, "yes": 2}


def _assign(points: gpd.GeoDataFrame) -> pd.Series:
    return pd.Series([h3.latlng_to_cell(p.y, p.x, H3_RES) for p in points.geometry], index=points.index)


def demand_features(grid: gpd.GeoDataFrame) -> pd.DataFrame:
    """Per-hex raw signals: residential floor area, apartments, offices, students, affluence POIs.

    Uses building footprints when data/raw/buildings.gpkg exists; otherwise falls back to residential
    LANDUSE area (x2 floors) as the housing proxy - coarser, but covers the whole city."""
    if not (RAW / "buildings.gpkg").exists():
        return _landuse_features(grid)
    b = gpd.read_file(RAW / "buildings.gpkg")
    lu = gpd.read_file(RAW / "landuse.gpkg")
    pois = gpd.read_file(RAW / "pois.gpkg")
    # residential context for untagged 'yes' buildings
    resid = lu[lu["landuse"] == "residential"].to_crs(METRIC_CRS)
    bm = b.to_crs(METRIC_CRS)
    bm["area"] = bm.geometry.area
    bm = bm[(bm["area"] > 20) & (bm["area"] < 20_000)]            # drop slivers and mega-structures
    cent = bm.copy()
    cent["geometry"] = bm.geometry.representative_point()
    in_res = gpd.sjoin(cent[["geometry"]], resid[["geometry"]], how="left", predicate="within")
    in_res = in_res[~in_res.index.duplicated()]["index_right"].notna()
    levels = pd.to_numeric(bm.get("building:levels"), errors="coerce")
    default = bm["building"].map(LEVEL_DEFAULT).fillna(2)
    lv = levels.where(levels.between(1, 40), default)
    # untagged 'yes' outside residential landuse is likely non-residential: down-weight
    weight = np.where((bm["building"] == "yes") & ~in_res.reindex(bm.index, fill_value=False), 0.35, 1.0)
    bm["res_floor"] = bm["area"] * lv * weight
    bm["h3"] = _assign(cent.to_crs(4326))
    f = pd.DataFrame(index=grid["h3"])
    f["res_floor_m2"] = bm.groupby("h3")["res_floor"].sum()
    f["n_buildings"] = bm.groupby("h3").size()
    pois["h3"] = _assign(pois)

    def count(mask):
        return pois[mask].groupby("h3").size()
    col = lambda c: pois[c] if c in pois.columns else pd.Series(pd.NA, index=pois.index)
    f["apartments"] = count(col("building") == "apartments")
    f["offices"] = count(col("office").notna() | (col("amenity") == "coworking_space"))
    f["students"] = count(col("amenity").isin(["college", "university"]) | col("tourism").isin(["hostel"]))
    f["affluence_pois"] = count(col("amenity").isin(["cafe", "restaurant", "fast_food", "bank", "pharmacy"])
                                | col("shop").isin(["supermarket", "convenience", "mall"]))
    return f.fillna(0)


def _poi_counts(grid, f):
    pois = gpd.read_file(RAW / "pois.gpkg")
    pois["h3"] = _assign(pois)

    def count(mask):
        return pois[mask].groupby("h3").size()
    col = lambda c: pois[c] if c in pois.columns else pd.Series(pd.NA, index=pois.index)
    f["apartments"] = count(col("building") == "apartments")
    f["offices"] = count(col("office").notna() | (col("amenity") == "coworking_space"))
    f["students"] = count(col("amenity").isin(["college", "university"]) | col("tourism").isin(["hostel"]))
    f["affluence_pois"] = count(col("amenity").isin(["cafe", "restaurant", "fast_food", "bank", "pharmacy"])
                                | col("shop").isin(["supermarket", "convenience", "mall"]))
    return f.fillna(0)


def _landuse_features(grid: gpd.GeoDataFrame) -> pd.DataFrame:
    """Housing proxy without building footprints: residential landuse area in each hex x 2 floors."""
    lu = gpd.read_file(RAW / "landuse.gpkg")
    res = lu[lu["landuse"] == "residential"].to_crs(METRIC_CRS)
    hexes = grid[["h3", "geometry"]].to_crs(METRIC_CRS)
    inter = gpd.overlay(hexes, res[["geometry"]], how="intersection")
    f = pd.DataFrame(index=grid["h3"])
    f["res_floor_m2"] = inter.assign(a=inter.area).groupby("h3")["a"].sum() * 2
    f["n_buildings"] = 0
    return _poi_counts(grid, f)


def _smooth(s: pd.Series) -> pd.Series:
    """Average each hex with its 6 neighbours (affluence is a neighbourhood property)."""
    vals = s.to_dict()
    return pd.Series({c: np.mean([vals.get(n, 0.0) for n in h3.grid_disk(c, 1)]) for c in s.index})


def demand_scenarios(f: pd.DataFrame, total_orders: float) -> pd.DataFrame:
    """Three ways to turn signals into orders/day, each scaled to the same city total."""
    homes = f["res_floor_m2"] + 600 * f["apartments"]               # floor-area proxy for households
    afflu = _smooth(np.log1p(f["affluence_pois"]))
    afflu = 0.5 + afflu / afflu.max()                               # 0.5x .. 1.5x adoption multiplier
    s = pd.DataFrame(index=f.index)
    s["A_residential"] = homes
    s["B_res_x_affluence"] = homes * afflu                          # base case
    s["C_res_work_study"] = homes * afflu + 4_000 * f["offices"] + 8_000 * f["students"]
    return s / s.sum() * total_orders


# --- roads & travel times ----------------------------------------------------------------------
def road_graph(peak: bool = True) -> nx.MultiDiGraph:
    G = ox.load_graphml(RAW / "roads.graphml")
    for _, _, d in G.edges(data=True):
        hw = d.get("highway", "residential")
        hw = hw[0] if isinstance(hw, list) else hw
        hw = hw.replace("_link", "")
        kmh = PEAK_KMH.get(hw, 12) * (1 if peak else OFFPEAK_FACTOR)
        d["ride_s"] = float(d["length"]) / (kmh / 3.6)
    return G


def snap(G, grid) -> np.ndarray:
    return np.asarray(ox.distance.nearest_nodes(G, grid["lng"].to_numpy(), grid["lat"].to_numpy()))


def coverage_sets(G, cell_nodes: np.ndarray, site_cells: np.ndarray, budget_s: float) -> list[np.ndarray]:
    """N_i: candidate sites that reach cell i within `budget_s` seconds of riding (store -> customer)."""
    node_to_cells: dict[int, list[int]] = {}
    for i, n in enumerate(cell_nodes):
        node_to_cells.setdefault(int(n), []).append(i)
    reach: list[list[int]] = [[] for _ in range(len(cell_nodes))]
    for j, c in enumerate(site_cells):
        dist = nx.single_source_dijkstra_path_length(G, int(cell_nodes[c]), cutoff=budget_s, weight="ride_s")
        for node in dist:
            for i in node_to_cells.get(int(node), ()):
                reach[i].append(j)
    return [np.array(sorted(set(r)), dtype=int) for r in reach]


def travel_times(G, cell_nodes: np.ndarray, site_cells: np.ndarray, max_s: float) -> dict:
    """Ride seconds from each site to every cell within max_s (for sensitivity on the budget)."""
    node_to_cells: dict[int, list[int]] = {}
    for i, n in enumerate(cell_nodes):
        node_to_cells.setdefault(int(n), []).append(i)
    out = {}
    for j, c in enumerate(site_cells):
        dist = nx.single_source_dijkstra_path_length(G, int(cell_nodes[c]), cutoff=max_s, weight="ride_s")
        for node, t in dist.items():
            for i in node_to_cells.get(int(node), ()):
                out[(i, j)] = min(t, out.get((i, j), np.inf))
    return out
