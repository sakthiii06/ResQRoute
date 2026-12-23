# 🚑 ResQRoute: Ambulance Route Optimization & Emergency Response Simulation

> **Theme 03: Emergency Care that Saves Crash Victims**
> Software proof of concept. Road network = real OpenStreetMap data. **Traffic, road closures and hospital availability are simulated (seeded random). No live traffic, no real dispatch.**

| | |
|---|---|
| **Stage** | Working software PoC (Python / Streamlit) |
| **Tests** | 15 offline tests, `pytest -q` |
| **Runs offline?** | Yes. Built-in synthetic demo city, no internet needed |

**Quick start (2 minutes, no internet required)**
```bash
pip install -r requirements.txt
streamlit run app.py        # tick "Use offline synthetic demo city" in the sidebar
```

---

## 1. Theme and problem

**Theme:** Theme 03, *Emergency Care that Saves Crash Victims*. ResQRoute targets the **transit stage** between "ambulance dispatched" and "hospital care starts".

**Problem (in brief).** After a crash, minutes matter. Ambulances are normally sent along a static shortest path that ignores congestion, ignores roads that close mid-trip, and does not consider whether the nearest hospital can actually take the patient. The result is lost minutes, or a second trip after being turned away.

**Road users and place**

| Who | Why it matters |
|---|---|
| Crash victims | Need the fastest safe transport to care |
| Ambulance drivers | Need reliable, up-to-date routes under pressure |
| Emergency responders / control rooms | Need route options and ETAs |
| Hospitals | Need early notice of arrivals and capacity |

Where: urban arterials and junctions (peak-hour congestion, signal delays), national and state highways (high-severity crashes, long detours), and rural roads to town hospitals (long distances to trauma-capable care). Pilot scope: one city corridor (Egmore, Chennai) loaded from OpenStreetMap.

**Evidence** (official sources, as cited in our idea submission; no India-wide ambulance response-time figure is claimed):

| Figure | Source |
|---|---|
| 1,72,890 road deaths in India in 2023, from 4,80,583 crashes | MoRTH, *Road Accidents in India 2023* (pub. 2025) |
| 59.3% of 2023 deaths on national and state highways | MoRTH, *Road Accidents in India 2023* |
| 13.9% of India's 2023 crashes were in Tamil Nadu, the top state | MoRTH, *Road Accidents in India 2023* |
| 20%+ of 2022 crashes between 6 pm and 9 pm | MoRTH, *Road Accidents in India 2022* (pub. 2023) |
| 68% of 2022 road deaths in rural areas | MoRTH, *Road Accidents in India 2022* |
| 1.19 million road deaths a year worldwide; post-crash care is time-sensitive | WHO, *Global Status Report on Road Safety 2023* |

---

## 2. Solution overview

ResQRoute is a simulation and decision-support dashboard that **finds, and re-finds, the fastest route for an ambulance to the right hospital**. Users are control-room staff and researchers/planners who want to stress-test emergency routing.

**What it does**
1. Takes a crash location (seeded random, map click, or coordinates).
2. Applies a traffic scenario: Normal, Peak, Road closure, Hospital full.
3. Picks a hospital by **ETA + simulated availability**, not distance alone.
4. Shows up to **3 ranked alternative routes** with ETAs.
5. **Re-routes mid-trip**: after 40% of the planned ETA, a closure or sudden congestion appears ahead, and the route (and destination, if needed) is recomputed from the ambulance's *current position*.
6. Compares against a **static baseline** and reports time saved.

**Novelty.** We do **not** claim a new routing algorithm. Dijkstra and A* are standard. What is new is the *combination* in one crash-response tool: dynamic rerouting + a traffic/closure scenario engine + side-by-side route comparison + hospital-availability-aware destination choice, measurable through batch experiments.

---

## 3. How it works

```
 Crash location ─► OSM road graph ─► Simulated traffic ─► Hospital choice ─► Route alternatives
   (user input)    (OSMnx→NetworkX)   (seeded multipliers)  (ETA + status)     (Dijkstra, penalty method)
                                                                                      │
        KPI panel ◄─ Baseline compare ◄─ Reroute from current node ◄─ Disruption at 40% of ETA
```

| Step | Implementation (all in `app.py`) |
|---|---|
| Road network | `osmnx` drive network, largest strongly-connected component, cached as GraphML in `data/` |
| Simulated traffic | `apply_traffic()`: seeded random per-segment multiplier + 4 spatial congestion hotspots (capped at 5×) |
| Hospital status | Real OSM hospitals when tagged (else simulated nodes); `Available`/`Full` is simulated |
| Hospital selection | `best_hospital()`: lowest ETA among `Available` hospitals |
| Routing | `alternative_routes()`: Dijkstra with edge-penalty method for up to 3 distinct routes; `compare_algorithms()` times Dijkstra vs A* (admissible straight-line / max-speed heuristic) and checks equal cost |
| Dynamic reroute | `simulate()`: ambulance advances until 40% of ETA, then a closure (edge removed) or 4× congestion (next ≤7 segments) occurs; everything is recomputed from the current node |
| Baseline | `baseline_trip()`: static free-flow route to the nearest hospital by free-flow time, no knowledge of traffic or hospital status, no rerouting. **+120 s** if it hits a closed road (then a free-flow detour), **+120 s** if the hospital is Full (then diverted) |
| Experiments | `run_batch()` / `summarize()`: N seeded runs per scenario → CSVs in `results/` |

**Reproducibility:** every run is seeded. Same scenario + seed + accident → identical ETAs.

---

## 4. Setup and run

Requires **Python 3.10+**.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**A. Dashboard** (`streamlit run app.py`, opens at http://localhost:8501)

| Mode | How |
|---|---|
| Offline (no internet) | Tick **"Use offline synthetic demo city"** in the sidebar |
| Real Chennai (Egmore) | Leave it unticked. First launch downloads ~3 km of roads from OpenStreetMap (internet needed once); afterwards the GraphML in `data/` is reloaded offline. Change area by `lat, lon` or a place name, e.g. `T Nagar, Chennai` |

Then: pick a scenario → pick an accident location → press **▶ Run simulation** → drag the progress slider to move the ambulance → open **Batch experiments**.

**B. Batch experiments from the terminal**
```bash
python app.py --batch --runs 40 --seed 42               # real OSM area (needs internet once)
python app.py --batch --runs 40 --seed 42 --synthetic   # offline synthetic city
```

**C. Tests** (offline, about 3 seconds)
```bash
pytest -q
```
Covers: seeded repeatability, Dijkstra == A*, valid sorted alternatives, Full hospitals never chosen, forced closure is avoided by the reroute, all four scenarios, batch + summary + CSV saving.

**Suggested demo (offline):** tick the offline city → scenario **Road closure** → seed **16** → Run. You should see a red closed segment, a green reroute, and an alert like *"Road closure detected on 'Arterial Row 4' after 1 min 36 s … recalculated from the ambulance's current position"*. A pre-rendered copy of this map is in `results/sample_map_road_closure_seed16.html`.

---

## 5. Data or components

**Data**

| Data | Real or simulated | Source |
|---|---|---|
| Road geometry and speeds | **Real** | OpenStreetMap via OSMnx (Overpass API), cached to `data/*.graphml` |
| Hospital locations | **Real** when tagged `amenity=hospital`; otherwise simulated nodes | OpenStreetMap |
| Traffic multipliers | **Simulated** | Seeded NumPy RNG (`SCENARIOS` config) |
| Road closures / congestion events | **Simulated** | Triggered at 40% of planned ETA |
| Hospital `Available` / `Full` | **Simulated** | Seeded RNG, 25% Full per hospital; "Hospital full" forces the nearest to Full |
| Offline demo city | **Synthetic** | `make_synthetic_city()`: 16×16 grid, 2 fast arterial rows/columns, 4 hospitals |

**Components and cost**: all open source.

| Component | Role |
|---|---|
| OSMnx, NetworkX | Road graph, Dijkstra, A* |
| NumPy, pandas | Simulation, batch statistics |
| Folium, streamlit-folium | Interactive map |
| Streamlit | Dashboard |
| pytest | Tests |

Estimated prototype cost: **₹0 – 3,000** (software ₹0; optional domain/assets up to ₹3,000). Deployment: local Python demo, free Streamlit cloud hosting, optional Docker.

**Feasibility and pilot path.** Deployable by a state/city emergency control room, a 108-type ambulance operator, or a research group as a planning and training tool. A realistic first pilot is replaying historical crash locations on a district's OSM network. Live-traffic and hospital-bed feeds would replace the simulated layers.

---

## 6. Results

### Test conditions
- Network: **offline synthetic demo city** (256 nodes, 896 road segments), because it is fully reproducible without internet. *Run the commands in §4B without `--synthetic` to reproduce on the real Egmore network; absolute numbers will differ.*
- 4 scenarios × **40 runs** = 160 runs, batch seed 42, identical accident locations across scenarios.
- Raw data: `results/batch_results.csv`. Summary: `results/batch_summary.csv`. Chart: `results/batch_chart.png`.

![Batch results](results/batch_chart.png)

### Numbers (mean over 40 runs per scenario)

| Scenario | ResQRoute ETA (s) | Baseline ETA (s) | Time saved (s) | Median saved (s) | Saved *excluding* assumed penalties (s) | Reroute rate | Win rate |
|---|---|---|---|---|---|---|---|
| Normal traffic | 129.9 | 185.3 | 55.4 | 0.0 | 25.4 | 0% | 35% |
| Peak traffic | 215.6 | 339.8 | 124.2 | 9.1 | 103.2 | 50% | 55% |
| Road closure | 139.4 | 211.8 | 72.4 | 7.8 | 15.4 | 52.5% | 52.5% |
| Hospital full | 223.3 | 410.7 | 187.4 | 182.1 | 67.4 | 0% | 100% |

*Win rate = share of runs where ResQRoute was strictly faster than the baseline. Ties count as non-wins.*
Dijkstra and A* returned the **same optimal cost in all 160 runs** (verified automatically).

### Measures used (road-safety impact)
Estimated response time (ETA, crash site to hospital) · rerouting delay · time saved vs. static route · share of cases sent to an open hospital. In the "Hospital full" scenario ResQRoute sent 100% of cases to an open hospital by construction. The static baseline was diverted from a Full hospital in 100% of runs.

### Where it fails / honest limitations
- **Simulated only.** No field data. Results show the *routing logic* works under assumed conditions, **not** that lives would be saved. We make no claim about real-world mortality.
- **The baseline is deliberately naive and partly assumed.** It has no traffic/status knowledge, and its +120 s penalties are our assumptions. Much of the headline "time saved" comes from those penalties (the yellow bars in the chart). The "excluding assumed penalties" column shows the part that comes purely from traffic awareness. Road-closure savings are mostly the penalty (only 15 s of 72 s).
- **ResQRoute is omniscient inside the simulator.** It sees the simulated traffic perfectly. Real systems would have noisy, delayed feeds, so real gains would be smaller.
- **Many runs show no gain.** Median saving is 0 s in Normal traffic, and 35–55% win rate outside "Hospital full". When no disruption affects the route there is nothing to improve.
- **Short trips get no disruption.** An event is injected only if ≥3 road segments remain after the 40% mark, so very short trips run undisturbed (this is why the closure reroute rate is ~52%, not 100%).
- **One disruption per trip**, always on the ambulance's planned path ahead of it.
- **A\* is not faster here.** On networks of this size Dijkstra and A* both take well under 1 ms; we report equal cost, not a speed-up.
- **Needs internet once** for a new real-world area (Overpass/Nominatim); cached afterwards. The offline demo city is not real map data.
- Not a dispatch system: no vehicle tracking, no hospital integration, no signal pre-emption.

---

## 7. Demo and pitch links

| Item | Link |
|---|---|
| Demo video (≤ 2 min) | **TODO: paste Google Drive link** |
| Pitch deck (PDF/PPT ≤ 50 MB) | **TODO: paste Google Drive link** |
| Idea submission | `ResQRoute_Idea_Submission_Humanized_version.pptx` (included in `docs/`) |
| Pre-rendered sample map | `results/sample_map_road_closure_seed16.html` (open in a browser) |

---

## 8. Team

| Name | Role / what they built |
|---|---|
| **TODO** | e.g. Routing engine, simulation, baseline |
| **TODO** | e.g. Streamlit dashboard, map visualisation |
| **TODO** | e.g. Testing, experiments, documentation |

---

## Repository layout
```
resqroute/
├── app.py                 # all logic + Streamlit dashboard + batch CLI
├── requirements.txt
├── README.md
├── data/                  # cached GraphML + hospitals JSON (auto-created for real OSM areas)
├── results/               # batch_results.csv, batch_summary.csv, batch_chart.png, sample map
├── tests/test_core.py     # 15 offline tests (synthetic city)
└── docs/                  # idea submission, demo-video script, submission checklist
```

## License / data
Code: your choice (add a LICENSE). Map data © OpenStreetMap contributors (ODbL).
