"""Step 1: download Bengaluru from OpenStreetMap (cached).

    python pipeline/fetch_osm.py

Writes data/raw/:
  boundary.gpkg   city polygon (Bruhat Bengaluru Mahanagara Palike area)
  roads.graphml   drivable road network (two-wheelers ride on it)
  landuse.gpkg    residential / commercial / industrial landuse polygons
  pois.gpkg       demand-related points of interest (apartments, offices, colleges, cafes, ...)
  buildings.gpkg  building footprints (residential types + untagged 'yes')
Data (c) OpenStreetMap contributors, ODbL.
"""
from __future__ import annotations

import time
from pathlib import Path

import geopandas as gpd
import osmnx as ox

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
PLACE = "Bengaluru, Bangalore North, Bengaluru Urban, Karnataka, India"

ox.settings.use_cache = True
ox.settings.cache_folder = str(RAW.parent / "osm_cache")
ox.settings.requests_timeout = 600
ox.settings.overpass_settings = "[out:json][timeout:{timeout}]{maxsize}"
ox.settings.max_query_area_size = 50e6      # split the city into ~50 km2 tiles: smaller, more reliable queries
MIRRORS = ["https://maps.mail.ru/osm/tools/overpass/api", "https://overpass.private.coffee/api", "https://overpass-api.de/api"]


def with_mirrors(fn, *args, **kw):
    """Try each public Overpass mirror in turn (the main server sometimes refuses connections)."""
    for k, url in enumerate(MIRRORS):
        ox.settings.overpass_url = url
        try:
            return fn(*args, **kw)
        except Exception as e:                     # noqa: BLE001 - network errors of many kinds
            if k == len(MIRRORS) - 1:
                raise
            print(f"  {url} failed ({type(e).__name__}); trying next mirror", flush=True)


def log(msg, t0):
    print(f"  [{time.time() - t0:6.0f}s] {msg}", flush=True)


def keep_poly(gdf):
    return gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    boundary = ox.geocode_to_gdf(PLACE)
    boundary.to_file(RAW / "boundary.gpkg")
    # a ~100 m simplification keeps the Overpass query small; features are clipped to the hex grid later
    poly = boundary.geometry.iloc[0].simplify(0.001).buffer(0.002)
    log(f"boundary: {boundary.to_crs(32643).area.iloc[0] / 1e6:,.0f} km²", t0)

    if not (RAW / "roads.graphml").exists():
        G = ox.graph_from_polygon(poly, network_type="drive", simplify=True, retain_all=False)
        ox.save_graphml(G, RAW / "roads.graphml")
        log(f"roads: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges", t0)

    if not (RAW / "landuse.gpkg").exists():
        lu = with_mirrors(ox.features_from_polygon, poly, {"landuse": ["residential", "commercial", "retail", "industrial"]})
        lu = keep_poly(lu)[["landuse", "geometry"]].reset_index(drop=True)
        lu.to_file(RAW / "landuse.gpkg")
        log(f"landuse polygons: {len(lu):,}", t0)

    if not (RAW / "pois.gpkg").exists():
        tags = {
            "building": ["apartments"],
            "amenity": ["college", "university", "school", "hospital", "cafe", "restaurant", "fast_food",
                        "bank", "pharmacy", "coworking_space"],
            "office": True,
            "shop": ["supermarket", "convenience", "mall"],
            "tourism": ["hotel", "hostel", "guest_house"],
        }
        pois = with_mirrors(ox.features_from_polygon, poly, tags)
        pois = pois.reset_index()
        cols = [c for c in ["element", "id", "building", "amenity", "office", "shop", "tourism",
                            "building:levels", "name", "geometry"] if c in pois.columns]
        pois = pois[cols].copy()
        pois["geometry"] = pois.geometry.representative_point()
        for c in pois.columns:
            if c != "geometry":
                pois[c] = pois[c].astype("string")
        gpd.GeoDataFrame(pois, geometry="geometry", crs=4326).to_file(RAW / "pois.gpkg")
        log(f"POIs: {len(pois):,}", t0)

    if not (RAW / "buildings.gpkg").exists():
        b = with_mirrors(ox.features_from_polygon, poly, {"building": ["yes", "residential", "apartments", "house",
                                                          "detached", "terrace", "dormitory"]})
        b = keep_poly(b).reset_index()
        cols = [c for c in ["building", "building:levels", "geometry"] if c in b.columns]
        b = b[cols].copy()
        for c in b.columns:
            if c != "geometry":
                b[c] = b[c].astype("string")
        gpd.GeoDataFrame(b, geometry="geometry", crs=4326).to_file(RAW / "buildings.gpkg")
        log(f"buildings: {len(b):,}", t0)
    log("done", t0)


if __name__ == "__main__":
    main()
