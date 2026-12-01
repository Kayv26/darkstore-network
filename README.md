# Where Should a 10-Minute Delivery App Put Its Dark Stores in Bengaluru?

**Python · OpenStreetMap (osmnx) · H3 · network analysis · mixed-integer programming (HiGHS) · folium** | 717 km², 942 hexagons, 921 candidate sites, 156K-node road network

> **Answer:** reaching **90% of demand within a 7-minute peak-hour ride takes 101 stores**. But at ₹50 contribution per
> order, the **profit-maximising network is only 65 stores**, serving 75% of demand for **₹27.2 lakh/day**. The last ~36
> stores needed for 90% coverage reach thin outer areas that don't pay back.
>
> - **Traffic, not geography, sets the size:** the same 90% target needs 45 stores off-peak but 101 at peak.
> - **The plan is robust to the demand guess:** 94 of the 101 sites land in the same or a neighbouring hexagon under all
>   three demand definitions. Optimising on the "wrong" definition costs at most **0.63 pp** of coverage.
> - **Exact optimisation beats the greedy heuristic:** greedy needs **6 more stores** to reach 90%.

![Network map](reports/figures/05_network_map.png)

**[Interactive map →](https://kayv26.github.io/darkstore-network/network_map.html)** shows demand per hexagon, ride time
to the nearest store, and both network plans as layers.

---

## 1. The question
Quick-commerce apps (Blinkit, Zepto, Instamart) promise delivery in 10 minutes. That promise is really a **siting
problem**: how many dark stores does a city need, where should they go, and how much coverage is actually worth paying
for? This project answers that for Bengaluru using public data and exact optimisation.

## 2. How it works

### 1. Demand: modelled, so treated as an assumption to stress-test
Order data is private, so demand is **modelled from OpenStreetMap**:
- the city is split into **H3 hexagons** (resolution 8, ~0.74 km² each)
- each hexagon gets its **residential floor area**: building footprint × floors, with untagged buildings outside
  residential zones down-weighted to 0.35, plus apartment points
- an **affluence multiplier** (0.5×–1.5×) comes from nearby cafés, restaurants, banks, pharmacies and supermarkets,
  averaged over neighbouring hexagons
- **offices and colleges** add daytime demand (scenario C only)

Three demand definitions are built and every one is scaled to the same city total (150,000 orders/day, an assumption
for one quick-commerce player):

| Scenario | Demand ∝ |
|---|---|
| A: homes | residential floor area |
| **B: homes × affluence** (base case) | floor area × affluence multiplier |
| C: + offices & colleges | B + daytime demand from offices and colleges |

The network is designed on B and then **re-scored on A and C**. Section 4 shows whether the answer depends on the guess.

### 2. Travel time: the real road network, not straight-line distance
- **156K-node drivable road graph** of Bengaluru from OpenStreetMap.
- Two-wheeler **peak-hour speeds** by road class: 28 km/h on motorways, 20 on primary roads, 14 on residential
  streets, 10 on service roads. Off-peak is 1.45× faster.
- Ride time from each candidate site to every hexagon is computed with Dijkstra (store → customer, respecting one-way
  streets).
- **10-minute promise = 3 min to pick and pack + 7 min to ride.** Budgets of 5 and 9 minutes are tested as sensitivity.

### 3. Optimisation models (exact MILPs, solved with HiGHS)
| Model | Question it answers |
|---|---|
| **Set covering** | Fewest stores that put 80 / 90 / 95% of demand within the ride budget |
| **Max coverage (MCLP)** | Best locations for exactly *p* stores, for every *p* from 1 upwards (the coverage curve) |
| **Capacitated coverage** | Same, but each store can dispatch at most 3,000 orders a day |
| **Profit model** | How many stores *and* where: maximise margin × orders served − ₹45,000/day per store |

Every model is checked against **brute-force enumeration** on small random instances (50 tests). The greedy heuristic
most teams would write is included as a benchmark.

## 3. Results

### How many stores? It depends far more on the ride budget and traffic than on the city
![Stores needed](reports/figures/02_stores_needed.png)

| Ride budget | 80% coverage | 90% coverage | 95% coverage |
|---|---|---|---|
| Peak, 5 min | 151 | 207 | 253 |
| **Peak, 7 min (base)** | **73** | **101** | **123** |
| Peak, 9 min | 43 | 58 | 69 |
| Off-peak, 7 min | 33 | 45 | 54 |

- **Each minute of riding budget matters a lot.** Going from 7 to 5 minutes doubles the network (101 → 207 stores).
- **Peak traffic more than doubles the stores needed** (45 off-peak → 101 at peak). A network sized on off-peak speeds
  breaks the promise every evening.

### Diminishing returns: the first stores do most of the work
![Coverage curve](reports/figures/01_coverage_curve.png)

- 20 stores cover 36% of demand, 50 cover 66%, and it takes **101 to reach 90%**.
- **Greedy vs optimal:** the "open the next-best site" heuristic is up to 1.8 pp worse. At the 90% target it needs **6
  extra stores** (≈ ₹2.7 lakh/day in store costs at ₹45K per store), which is what solving the MILP exactly is worth.

### Robustness: does the answer survive a different demand guess?
![Robustness](reports/figures/03_robustness.png)

- A 101-store plan optimised for demand B and judged on A or C loses **at most 0.63 pp** of coverage compared with the
  plan optimised for that definition.
- **94 of 101 sites** are chosen, within one hexagon, under all three definitions. These are the **robust core**, and
  they could be leased first. The other 7 are the demand-sensitive sites to validate with real order data.

### Capacity: not the binding constraint at this size
With a 3,000 orders/day cap per store, 101 stores still serve 90.0% of demand (vs 90.1% uncapacitated). The average
load is about 1,500 orders/day, so **ride time, not store capacity, limits the network**. Capacity would start to bind
if total demand roughly doubled.

### Profit: how far the network should reach
![Profit](reports/figures/04_profit_by_margin.png)

| Contribution margin per order | Stores | Demand served | Profit (₹ lakh/day) | Avg store utilisation |
|---|---|---|---|---|
| ₹35 | 43 | 59% | 11.8 | 69% |
| **₹50** | **65** | **75%** | **27.2** | 58% |
| ₹65 | 77 | 82% | 45.3 | 53% |

**The coverage target and the profit target disagree.** "90% within 7 minutes" needs 101 stores, but at realistic
margins the profitable network is 43–77 stores. The rest of the city is better served with a slower promise
(15–20 minutes) or not at all. Better unit economics (higher basket value, ads revenue) are what justify the outer
stores.

## 4. Limitations
- **Demand is modelled, not observed.** It's built from OSM residential landuse area (×2 floors) and points of interest.
  Building-footprint floor area is implemented (`dsn/spatial.py`), but the full building download for Bengaluru didn't
  finish over the public Overpass servers, so this version uses the landuse proxy. Section 3 shows the network barely
  changes across three different demand definitions, which limits the damage. The real test would be actual order data.
- **Speeds are assumptions by road class**, and off-peak is a uniform 1.45× multiplier. Live traffic data (e.g. Uber
  Movement-style speeds) would sharpen the peak/off-peak contrast.
- **Candidate sites are hexagon centres** within 400 m of a road. Real siting needs rent, size and permit checks, so
  this tells you where to look, not which building to lease.
- **Single-period, static demand.** No growth over time and no competitor stores.

## 5. Reproduce
```bash
pip install -r requirements.txt
python pipeline/fetch_osm.py       # downloads Bengaluru from OpenStreetMap (cached; slow on public servers)
python pipeline/run_network.py     # travel times + every model -> outputs/results.json, outputs/grid.gpkg (~90 s)
python pipeline/make_charts.py     # figures + reports/network_map.html
python -m pytest -q                # 53 tests: MILPs vs brute force, greedy path, coverage logic
```

```
dsn/optimize.py     MILP models (set covering, MCLP, capacitated, profit) + greedy and brute-force references
dsn/spatial.py      H3 grid, demand model (buildings or landuse fallback), road graph, travel times
pipeline/           fetch -> run -> charts
tests/              optimiser correctness and pipeline logic
```
Map data © OpenStreetMap contributors (ODbL).
