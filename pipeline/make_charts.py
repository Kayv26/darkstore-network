"""Step 3: charts + interactive map for the README.   python pipeline/make_charts.py"""
from __future__ import annotations

import json
from pathlib import Path

import folium
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt               # noqa: E402
import matplotlib.ticker as mtick             # noqa: E402
import numpy as np                            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "outputs", ROOT / "reports" / "figures"
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 30, "axes.spines.top": False, "axes.spines.right": False, "xtick.color": MUTED,
    "ytick.color": MUTED, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
})
R = json.loads((OUT / "results.json").read_text())
G = gpd.read_file(OUT / "grid.gpkg")


def sub(ax, t):
    ax.text(0, 1.025, t, transform=ax.transAxes, color=INK_2, fontsize=9.5, va="bottom")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160)
    plt.close(fig)


def coverage_curve():
    c = R["curve"]
    p, opt, gr = np.array(c["p"]), np.array(c["optimal"]) * 100, np.array(c["greedy"]) * 100
    k90 = R["min_stores"][f"peak_{R['assumptions']['base_ride_min']}min"]["90%"]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.plot(p, opt, color=AQUA, lw=2.6, label="Optimal (MILP)")
    ax.plot(p, gr, color=MUTED, lw=1.6, ls="--", label="Greedy heuristic")
    ax.axhline(90, color=AXIS, lw=1)
    ax.axvline(k90, color=AXIS, lw=1)
    ax.annotate(f"{k90} stores reach 90%", (k90, 90), xytext=(k90 + 3, 72), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlabel("Number of dark stores")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_ylim(0, 101)
    ax.yaxis.grid(True)
    ax.legend(loc="lower right")
    ax.set_title("Coverage rises fast, then each extra store buys less")
    sub(ax, f"Share of modelled demand within a {R['assumptions']['base_ride_min']}-minute peak-hour ride "
            "of the nearest store")
    save(fig, "01_coverage_curve.png")


def stores_needed():
    ms = R["min_stores"]
    rows = list(ms)
    def label(r):
        kind, mins = r.split("_")
        return f"{'Off-peak' if kind == 'offpeak' else 'Peak'}, {mins.replace('min', '')}-min ride"
    labels = [label(r) for r in rows]
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    y = np.arange(len(rows))
    h = 0.26
    for k, (t, col) in enumerate([("80%", BLUE), ("90%", AQUA), ("95%", ORANGE)]):
        vals = [ms[r][t] for r in rows]
        ax.barh(y + (k - 1) * h, vals, height=h, color=col, label=f"{t} coverage", edgecolor=SURFACE)
        for yi, v in zip(y, vals):
            ax.text(v + 0.5, yi + (k - 1) * h, str(v), va="center", fontsize=8.5)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("The ride-time budget and traffic, not the city, set the network size")
    sub(ax, "Fewest stores that put 80 / 90 / 95% of demand within the ride budget")
    save(fig, "02_stores_needed.png")


def robustness():
    cr = R["robustness"]["cross_coverage"]
    sc = list(cr)
    names = {"A_residential": "A: homes", "B_res_x_affluence": "B: homes ×\naffluence",
             "C_res_work_study": "C: + offices\n& colleges"}
    M = np.array([[cr[p][e] * 100 for e in sc] for p in sc])
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    im = ax.imshow(M, cmap="Greens", vmin=M.min() - 3, vmax=100)
    for i in range(len(sc)):
        for j in range(len(sc)):
            ax.text(j, i, f"{M[i, j]:.1f}%", ha="center", va="center", fontsize=10,
                    color="white" if M[i, j] > M.min() + 0.6 * (100 - M.min()) else INK)
    ax.set_xticks(range(len(sc)), [names[s] for s in sc], fontsize=9)
    ax.set_yticks(range(len(sc)), [names[s] for s in sc], fontsize=9)
    ax.set_xlabel("Demand the plan is judged on")
    ax.set_ylabel("Demand the plan was optimised for")
    ax.spines[:].set_visible(False)
    ax.set_title("A plan built on one demand guess holds up on the others")
    sub(ax, f"Coverage with {R['robustness']['stores']} stores. In each column the diagonal is the best possible plan")
    save(fig, "03_robustness.png")


def profit():
    pr = R["profit"]
    m = sorted(pr, key=int)
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    x = np.arange(len(m))
    ax.bar(x, [pr[k]["stores"] for k in m], color=[BLUE, AQUA, ORANGE], width=0.55, edgecolor=SURFACE)
    for xi, k in zip(x, m):
        d = pr[k]
        ax.text(xi, d["stores"] + 0.8, f"{d['stores']} stores\n{d['served_share']:.0%} of demand served\n"
                f"₹{d['profit_inr_per_day'] / 1e5:.1f} lakh/day", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, [f"₹{k} / order" for k in m])
    ax.set_ylabel("Stores opened")
    ax.set_ylim(0, max(pr[k]["stores"] for k in m) * 1.45)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_title("Unit economics decide how far the network should reach")
    sub(ax, f"Profit-maximising network by contribution margin per order "
            f"(store cost ₹{R['assumptions']['fixed_inr_per_day']:,}/day, capacity "
            f"{R['assumptions']['capacity_orders_per_day']:,} orders/day)")
    save(fig, "04_profit_by_margin.png")


def static_map():
    fig, ax = plt.subplots(figsize=(8.4, 8.6))
    G.plot(column="B_res_x_affluence", ax=ax, cmap="Greys", linewidth=0, legend=False)
    unc = G[~G["covered_cov90"]]
    unc.plot(ax=ax, facecolor="none", edgecolor=ORANGE, linewidth=0.5)
    s = G[G["site_cov90"]].copy()
    s["geometry"] = s.geometry.centroid
    core = s[s["core_site"]]
    flex = s[~s["core_site"]]
    core.plot(ax=ax, color=AQUA, markersize=36, edgecolor="white", linewidth=0.8, zorder=3)
    flex.plot(ax=ax, color=ORANGE, markersize=36, edgecolor="white", linewidth=0.8, zorder=4)
    ax.set_axis_off()
    ax.set_aspect("equal")
    fig.text(0.03, 0.975, f"{len(s)} dark stores put 90% of demand within a 7-minute ride", fontsize=13,
             fontweight="bold", va="top", color=INK)
    fig.text(0.03, 0.94, f"Grey = modelled orders/day · green = robust site ({len(core)}), chosen under all 3 demand "
             f"guesses\norange = demand-sensitive site ({len(flex)}) · thin orange outline = hex not reached within 7 minutes",
             fontsize=9.5, va="top", color=INK_2, linespacing=1.5)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.87)
    fig.savefig(FIG / "05_network_map.png", dpi=160)
    plt.close(fig)


def interactive_map():
    c = G.geometry.union_all().centroid
    m = folium.Map(location=[c.y, c.x], zoom_start=11, tiles="cartodbpositron")
    d = G[["h3", "B_res_x_affluence", "covered_cov90", "ride_min_cov90", "geometry"]].copy()
    d["orders"] = d["B_res_x_affluence"].round(0)
    folium.Choropleth(geo_data=d.to_json(), data=d, columns=["h3", "orders"], key_on="feature.properties.h3",
                      fill_color="Greys", fill_opacity=0.65, line_weight=0, legend_name="Modelled orders/day",
                      name="Demand").add_to(m)
    folium.GeoJson(d.to_json(), name="Hex details", style_function=lambda f: {"fillOpacity": 0, "weight": 0},
                   tooltip=folium.GeoJsonTooltip(["orders", "ride_min_cov90", "covered_cov90"],
                                                 aliases=["Orders/day", "Ride to nearest store (min)",
                                                          "Within 7 min"])).add_to(m)
    for layer, col, colour in [("90%-coverage network", "site_cov90", "#1baf7a"),
                               ("Profit-optimal network", "site_profit", "#2a78d6")]:
        fg = folium.FeatureGroup(name=layer, show=(col == "site_cov90"))
        for _, r in G[G[col]].iterrows():
            p = r.geometry.centroid
            tip = "Core site (all demand scenarios)" if r["core_site"] and col == "site_cov90" else layer
            if col == "site_profit":
                tip += f" · {r['store_load']:,.0f} orders/day"
            folium.CircleMarker([p.y, p.x], radius=6, color="white", weight=1, fill=True, fill_color=colour,
                                fill_opacity=0.95, tooltip=tip).add_to(fg)
        fg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(ROOT / "reports" / "network_map.html")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (coverage_curve, stores_needed, robustness, profit, static_map, interactive_map):
        f()
        print("  done:", f.__name__)
