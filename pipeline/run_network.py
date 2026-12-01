"""Step 2: grid -> demand -> road travel times -> every siting model.

    python pipeline/run_network.py        (after fetch_osm.py; ~5-15 min)

Writes outputs/results.json, outputs/grid.gpkg (per-hex demand, coverage and chosen sites)
and data/processed/travel_times.pkl (cached; delete it to recompute).
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import osmnx as ox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsn import optimize as O          # noqa: E402
from dsn import spatial as S           # noqa: E402

PROC, OUT = ROOT / "data" / "processed", ROOT / "outputs"

# ---- business assumptions (all stress-tested below) ------------------------------------------
TOTAL_ORDERS = 150_000      # orders/day for ONE quick-commerce player in Bengaluru (assumption)
PROMISE_MIN = 10            # customer promise
PICK_MIN = 3                # pick + pack + hand-over inside the store
BASE_RIDE_MIN = PROMISE_MIN - PICK_MIN          # 7 minutes of riding
RIDE_BUDGETS = [5, 7, 9]    # sensitivity: tighter / base / looser ride budget (minutes)
TARGETS = [0.80, 0.90, 0.95]
CAPACITY = 3_000            # orders/day one dark store can pick and dispatch
FIXED_PER_DAY = 45_000      # INR/day: rent + staff + utilities for one store
MARGINS = [35, 50, 65]      # INR contribution per order before store fixed costs (low/base/high)
BASE_MARGIN = 50
SNAP_MAX_M = 400            # a candidate site must be within 400 m of the road network
SCENARIOS = {"A_residential": "A: homes only", "B_res_x_affluence": "B: homes x affluence (base)",
             "C_res_work_study": "C: + offices & colleges"}
BASE = "B_res_x_affluence"


def log(msg, t0):
    print(f"  [{time.time() - t0:6.0f}s] {msg}", flush=True)


def coverage_sets(tt: dict, n_cells: int, budget_s: float) -> list[np.ndarray]:
    reach: list[list[int]] = [[] for _ in range(n_cells)]
    for (i, j), t in tt.items():
        if t <= budget_s:
            reach[i].append(j)
    return [np.array(sorted(r), dtype=int) for r in reach]


def covered_mask(N, sites) -> np.ndarray:
    s = set(int(x) for x in sites)
    return np.array([any(int(j) in s for j in n) for n in N])


def main(travel_only: bool = False):
    t0 = time.time()
    PROC.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)

    # ---- grid & demand ----------------------------------------------------------------------
    boundary = gpd.read_file(S.RAW / "boundary.gpkg")
    grid = S.hex_grid(boundary)
    log(f"grid: {len(grid):,} hexes", t0)

    # ---- roads & travel times -----------------------------------------------------------------
    cache = PROC / "travel_times.pkl"
    if cache.exists():
        nodes, snap_m, cand, tt = pickle.loads(cache.read_bytes())
        log("travel times loaded from cache", t0)
    else:
        G = S.road_graph(peak=True)
        log(f"road graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges", t0)
        nodes, snap_m = ox.distance.nearest_nodes(G, grid["lng"].to_numpy(), grid["lat"].to_numpy(),
                                                  return_dist=True)
        nodes, snap_m = np.asarray(nodes), np.asarray(snap_m)
        cand = np.flatnonzero(snap_m < SNAP_MAX_M)
        # off-peak speeds are peak x OFFPEAK_FACTOR on every edge, so shortest paths are identical and
        # off-peak time = peak time / factor: one Dijkstra pass with a long enough cutoff serves both.
        max_s = max(max(RIDE_BUDGETS), BASE_RIDE_MIN * S.OFFPEAK_FACTOR) * 60 + 1
        tt = S.travel_times(G, nodes, cand, max_s)
        cache.write_bytes(pickle.dumps((nodes, snap_m, cand, tt)))
        log(f"travel times: {len(cand):,} candidate sites, {len(tt):,} site-cell pairs", t0)
    grid["snap_m"] = snap_m
    if travel_only:
        return None
    feats = S.demand_features(grid)
    scen = S.demand_scenarios(feats, TOTAL_ORDERS)
    grid = grid.join(feats, on="h3").join(scen, on="h3").reset_index(drop=True)
    log("demand assigned from buildings, landuse and POIs", t0)
    I, J = len(grid), len(cand)

    Nb = {b: coverage_sets(tt, I, b * 60) for b in RIDE_BUDGETS}
    off_tt = {k: v / S.OFFPEAK_FACTOR for k, v in tt.items()}
    N_off = coverage_sets(off_tt, I, BASE_RIDE_MIN * 60)
    N7 = Nb[BASE_RIDE_MIN]
    w = {s: grid[s].to_numpy() for s in SCENARIOS}
    wB = w[BASE]
    reachable = float(wB[np.array([len(n) > 0 for n in N7])].sum() / wB.sum())
    res = {
        "assumptions": {"total_orders_per_day": TOTAL_ORDERS, "promise_min": PROMISE_MIN, "pick_min": PICK_MIN,
                        "base_ride_min": BASE_RIDE_MIN, "capacity_orders_per_day": CAPACITY,
                        "fixed_inr_per_day": FIXED_PER_DAY, "margin_inr_per_order": MARGINS,
                        "offpeak_speed_factor": S.OFFPEAK_FACTOR, "peak_kmh": S.PEAK_KMH},
        "grid": {"hexes": I, "candidate_sites": J, "h3_res": S.H3_RES,
                 "area_km2": float(boundary.to_crs(S.METRIC_CRS).area.iloc[0] / 1e6),
                 "share_reachable_7min": reachable},
    }

    # ---- 1. how many stores for 80/90/95% coverage, by ride budget and traffic -------------------
    ms = {}
    for label, N in [*[(f"peak_{b}min", Nb[b]) for b in RIDE_BUDGETS], (f"offpeak_{BASE_RIDE_MIN}min", N_off)]:
        ms[label] = {}
        for t in TARGETS:
            sol = O.min_stores(wB, N, J, t)
            ms[label][f"{t:.0%}"] = int(len(sol.open_sites))
        log(f"min stores {label}: {ms[label]}", t0)
    res["min_stores"] = ms
    k90 = ms[f"peak_{BASE_RIDE_MIN}min"]["90%"]
    k95 = ms[f"peak_{BASE_RIDE_MIN}min"]["95%"]

    # ---- 2. coverage curve: optimal (MILP) vs greedy ------------------------------------------
    p_max = min(k95 + 10, 150)
    opt = []
    for p in range(1, p_max + 1):
        opt.append(O.max_coverage(wB, N7, J, p).share)
    greedy = (O.greedy_path(wB, N7, J, p_max) / wB.sum()).tolist()
    res["curve"] = {"p": list(range(1, p_max + 1)), "optimal": opt, "greedy": greedy}
    gap = np.array(opt) - np.array(greedy)
    res["greedy_gap"] = {"max_pp": float(gap.max() * 100), "at_p": int(gap.argmax() + 1),
                         "stores_saved_at_90": int(next(p for p, g in enumerate(greedy, 1) if g >= 0.90) - k90)
                         if max(greedy) >= 0.90 else None}
    log(f"curve to p={p_max}; max greedy gap {gap.max():.2%}", t0)

    # ---- 3. robustness of the network to the demand definition ---------------------------------
    plans = {s: O.max_coverage(w[s], N7, J, k90).open_sites for s in SCENARIOS}
    cross = {}
    for plan_s, sites in plans.items():
        m = covered_mask(N7, sites)
        cross[plan_s] = {eval_s: float(w[eval_s][m].sum() / w[eval_s].sum()) for eval_s in SCENARIOS}
    site_cell = lambda j: grid["h3"].iloc[cand[j]]
    base_cells = {site_cell(j) for j in plans[BASE]}
    overlap = {}
    for s, sites in plans.items():
        cells = {site_cell(j) for j in sites}
        near = sum(1 for c in cells if any(n in base_cells for n in h3.grid_disk(c, 1)))
        overlap[s] = {"same_hex": len(cells & base_cells), "within_1_ring": near, "of": len(cells)}
    # core sites: chosen (within one hex) under every demand definition
    core = [j for j in plans[BASE]
            if all(any(n in {site_cell(x) for x in plans[s]} for n in h3.grid_disk(site_cell(j), 1))
                   for s in SCENARIOS)]
    res["robustness"] = {"stores": k90, "cross_coverage": cross, "overlap_with_base": overlap,
                         "core_sites": len(core),
                         "worst_regret_pp": float(max(cross[s][s] - cross[BASE][s] for s in SCENARIOS) * 100)}
    log(f"robustness: core {len(core)}/{k90}, worst regret {res['robustness']['worst_regret_pp']:.2f} pp", t0)

    # ---- 4. capacity: coverage-only plans under-size the network --------------------------------
    cap_sol = O.capacitated(wB, N7, J, p=k90, cap=CAPACITY, time_limit=300)
    res["capacity_check"] = {"stores": k90, "uncapacitated_share": float(O.max_coverage(wB, N7, J, k90).share),
                             "served_share_with_capacity": float(cap_sol.share), "status": cap_sol.status}
    log(f"capacity check: {k90} stores serve {cap_sol.share:.1%} once capped at {CAPACITY:,}/day", t0)

    # ---- 5. profit-optimal network size, by contribution margin --------------------------------
    prof = {}
    prof_sites = None
    for mgn in MARGINS:
        sol = O.profit(wB, N7, J, FIXED_PER_DAY, mgn, CAPACITY, time_limit=600)
        n = len(sol.open_sites)
        load = np.zeros(J)
        for (i, j), v in sol.assignment.items():
            load[j] += v
        prof[str(mgn)] = {"stores": n, "served_share": float(sol.share), "orders_served": float(sol.covered),
                          "profit_inr_per_day": float(sol.objective),
                          "avg_utilisation": float(load[sol.open_sites].mean() / CAPACITY) if n else 0.0,
                          "status": sol.status}
        if mgn == BASE_MARGIN:
            prof_sites, prof_load = sol.open_sites, load
        log(f"profit @ INR {mgn}/order: {n} stores, {sol.share:.1%} served, "
            f"INR {sol.objective / 1e5:.1f} lakh/day ({sol.status})", t0)
    res["profit"] = prof

    # ---- outputs for charts and the map --------------------------------------------------------
    grid["is_candidate"] = False
    grid.loc[cand, "is_candidate"] = True
    grid["site_cov90"] = False
    grid.loc[cand[plans[BASE]], "site_cov90"] = True
    grid["core_site"] = False
    grid.loc[cand[np.array(core, dtype=int)], "core_site"] = True
    grid["site_profit"] = False
    grid.loc[cand[prof_sites], "site_profit"] = True
    grid["store_load"] = 0.0
    grid.loc[cand[prof_sites], "store_load"] = prof_load[prof_sites]
    grid["covered_cov90"] = covered_mask(N7, plans[BASE])
    best_t = np.full(I, np.inf)
    sites90 = set(int(j) for j in plans[BASE])
    for (i, j), t in tt.items():
        if j in sites90:
            best_t[i] = min(best_t[i], t)
    grid["ride_min_cov90"] = np.where(np.isfinite(best_t), best_t / 60, np.nan)
    grid.to_file(OUT / "grid.gpkg")
    (OUT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log("done", t0)
    return res


if __name__ == "__main__":
    main(travel_only="--travel-only" in sys.argv)
