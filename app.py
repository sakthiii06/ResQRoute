"""
ResQRoute - Intelligent Ambulance Route Optimization and Emergency Response Simulation

Run dashboard :  streamlit run app.py
Run batch CLI :  python app.py --batch --runs 40 --seed 42
Offline demo  :  python app.py --batch --synthetic   (no internet needed)

IMPORTANT: Road geometry is real OpenStreetMap data. Traffic, closures and hospital
availability are SIMULATED (seeded random). No real-time traffic data is used.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import folium
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
DEFAULT_LOCATION = "13.0732, 80.2609"  # Egmore, Chennai (lat, lon)
DEFAULT_RADIUS_M = 1500                # half-width -> ~3 km x 3 km network
BLOCK_PENALTY_S = 120                  # baseline: driver stuck at closure, finds detour
DIVERSION_PENALTY_S = 120              # baseline: arrives at a Full hospital, is diverted
EVENT_PROGRESS = 0.4                   # disruption occurs after 40% of planned ETA
ALT_COLORS = ["#1a73e8", "#34a853", "#9334e6"]

SCENARIOS = {
    "Normal traffic": dict(lo=1.0, hi=1.4, hot=0.3, event=None, force_full=False),
    "Peak traffic": dict(lo=1.3, hi=2.0, hot=1.0, event="congestion", force_full=False),
    "Road closure": dict(lo=1.0, hi=1.4, hot=0.3, event="closure", force_full=False),
    "Hospital full": dict(lo=1.0, hi=1.4, hot=0.3, event=None, force_full=True),
}
EVENT_LABELS = {"Scenario default": "default", "None": None,
                "Road closure": "closure", "Sudden congestion": "congestion"}

ox.settings.use_cache = True
ox.settings.log_console = False
ox.settings.requests_timeout = 90


def fmt(seconds: float) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "n/a"
    return f"{int(seconds // 60)} min {int(seconds % 60):02d} s"


# --------------------------------------------------------------------------- #
# Geo helpers
# --------------------------------------------------------------------------- #
def haversine_m(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371000 * math.asin(math.sqrt(a))


def nearest_node(G, lat: float, lon: float):
    """Nearest graph node (no scikit-learn needed). Returns (node_id, distance_m)."""
    ids = list(G.nodes)
    ys = np.array([G.nodes[n]["y"] for n in ids])
    xs = np.array([G.nodes[n]["x"] for n in ids])
    d = (ys - lat) ** 2 + ((xs - lon) * math.cos(math.radians(lat))) ** 2
    i = int(np.argmin(d))
    return ids[i], haversine_m(lat, lon, ys[i], xs[i])


def edge_coords(G, u, v):
    d = G[u][v]
    g = d.get("geometry")
    if g is not None and hasattr(g, "coords"):
        return [(y, x) for x, y in g.coords]
    return [(G.nodes[u]["y"], G.nodes[u]["x"]), (G.nodes[v]["y"], G.nodes[v]["x"])]


def path_coords(G, path):
    pts = []
    for u, v in zip(path[:-1], path[1:]):
        pts.extend(edge_coords(G, u, v))
    return pts or [(G.nodes[path[0]]["y"], G.nodes[path[0]]["x"])]


def path_time(G, path, attr="tt") -> float:
    return sum(G[u][v][attr] for u, v in zip(path[:-1], path[1:]))


def path_length(G, path) -> float:
    return sum(G[u][v]["length"] for u, v in zip(path[:-1], path[1:]))


# --------------------------------------------------------------------------- #
# 1. Road network (OSMnx 2.x) + GraphML persistence
# --------------------------------------------------------------------------- #
def parse_location(text: str):
    """'lat, lon' or a place name (geocoded through free Nominatim)."""
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$", text)
    if m:
        return float(m.group(1)), float(m.group(2)), text.strip()
    try:
        lat, lon = ox.geocode(text)
    except Exception as exc:
        raise RuntimeError(f"Could not geocode '{text}' (network or Nominatim problem): {exc}")
    return float(lat), float(lon), text


def city_key(lat, lon, dist) -> str:
    return f"{lat:.4f}_{lon:.4f}_{int(dist)}"


def to_digraph(G) -> nx.DiGraph:
    """Collapse the MultiDiGraph into a simple DiGraph (fastest parallel edge kept)."""
    D = nx.DiGraph()
    for n, d in G.nodes(data=True):
        D.add_node(n, x=float(d["x"]), y=float(d["y"]))
    for u, v, _k, d in G.edges(keys=True, data=True):
        if u == v:
            continue
        tt = max(float(d.get("travel_time", 0) or 0), 0.1)
        if D.has_edge(u, v) and D[u][v]["travel_time"] <= tt:
            continue
        name = d.get("name", "")
        if isinstance(name, list):
            name = ", ".join(map(str, name))
        hw = d.get("highway", "")
        if isinstance(hw, list):
            hw = hw[0]
        D.add_edge(u, v, length=float(d.get("length", 0) or 0), travel_time=tt,
                   geometry=d.get("geometry"), name=str(name), highway=str(hw))
    return D


def build_graph(lat, lon, dist, gpath: Path):
    G = ox.graph_from_point((lat, lon), dist=dist, network_type="drive", simplify=True)
    G = ox.truncate.largest_component(G, strongly=True)   # guarantees connectivity
    G = ox.routing.add_edge_speeds(G)
    G = ox.routing.add_edge_travel_times(G)
    ox.save_graphml(G, gpath)
    return G


# --------------------------------------------------------------------------- #
# 3a. Hospitals (real OSM hospitals when available, simulated otherwise)
# --------------------------------------------------------------------------- #
def find_hospitals(lat, lon, dist, D, seed=42, max_h=5, min_sep_m=400):
    found = []
    try:
        gdf = ox.features_from_point((lat, lon), tags={"amenity": "hospital"}, dist=dist)
        for _, r in gdf.iterrows():
            name = r.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            pt = r.geometry.representative_point()
            node, off = nearest_node(D, pt.y, pt.x)
            if off > 400:
                continue
            found.append(dict(name=name.strip(), lat=D.nodes[node]["y"], lon=D.nodes[node]["x"],
                              node=node, source="OpenStreetMap"))
    except Exception:
        found = []  # network failure or no hospitals tagged -> fall back below

    def far_enough(h, chosen):
        return all(haversine_m(h["lat"], h["lon"], c["lat"], c["lon"]) >= min_sep_m for c in chosen)

    chosen = []
    for h in sorted(found, key=lambda h: haversine_m(lat, lon, h["lat"], h["lon"])):
        if far_enough(h, chosen) and h["node"] not in {c["node"] for c in chosen}:
            chosen.append(h)
        if len(chosen) == max_h:
            break
    rng = np.random.default_rng(seed)
    nodes = sorted(D.nodes)
    tries = 0
    while len(chosen) < 3 and tries < 500:
        tries += 1
        n = nodes[int(rng.integers(len(nodes)))]
        h = dict(name=f"Simulated Hospital {chr(65 + len(chosen))}", lat=D.nodes[n]["y"],
                 lon=D.nodes[n]["x"], node=n, source="Simulated")
        if far_enough(h, chosen) and n not in {c["node"] for c in chosen}:
            chosen.append(h)
    return chosen


def load_city(lat, lon, dist, seed=42):
    """Load GraphML from disk if cached, else download from OSM and save it."""
    DATA_DIR.mkdir(exist_ok=True)
    key = city_key(lat, lon, dist)
    gpath = DATA_DIR / f"graph_{key}.graphml"
    hpath = DATA_DIR / f"hospitals_{key}.json"
    G, source = None, "GraphML cache"
    if gpath.exists():
        try:
            G = ox.load_graphml(gpath)
        except Exception:
            gpath.unlink(missing_ok=True)
    if G is None:
        try:
            G = build_graph(lat, lon, dist, gpath)
            source = "Downloaded from OpenStreetMap and saved to GraphML"
        except Exception as exc:
            raise RuntimeError(
                "Could not download the OpenStreetMap road network. Check your internet "
                f"connection (Overpass API) or try again later. Details: {exc}")
    D = to_digraph(G)
    if D.number_of_nodes() < 20:
        raise RuntimeError("Road network is too small - choose a different location/radius.")
    hospitals = None
    if hpath.exists():
        try:
            hospitals = json.loads(hpath.read_text())
            if not all(h["node"] in D or str(h["node"]) in D or int(h["node"]) in D for h in hospitals):
                hospitals = None
            else:
                for h in hospitals:
                    h["node"] = next(n for n in (h["node"], str(h["node"]), int(h["node"])) if n in D)
        except Exception:
            hospitals = None
    if not hospitals:
        hospitals = find_hospitals(lat, lon, dist, D, seed)
        hpath.write_text(json.dumps(hospitals, default=int))
    return D, hospitals, source


# --------------------------------------------------------------------------- #
# 1b. Offline synthetic demo city (no internet, for tests / reviewers)
# --------------------------------------------------------------------------- #
def make_synthetic_city(lat=13.0732, lon=80.2609, n=16, spacing_m=170.0, seed=7):
    """Small grid 'city' with arterials and 4 hospitals. NOT real map data.

    Returns (D, hospitals, source) in the same shape as load_city().
    """
    rng = np.random.default_rng(seed)
    dlat = spacing_m / 111_320.0
    dlon = spacing_m / (111_320.0 * math.cos(math.radians(lat)))
    D = nx.DiGraph()
    idx = lambda r, c: r * n + c
    for r in range(n):
        for c in range(n):
            D.add_node(idx(r, c), y=lat + (r - n / 2) * dlat, x=lon + (c - n / 2) * dlon)
    art_rows, art_cols = {n // 4, 3 * n // 4}, {n // 3, 2 * n // 3}   # fast arterials
    for r in range(n):
        for c in range(n):
            for r2, c2 in ((r, c + 1), (r + 1, c)):
                if r2 >= n or c2 >= n:
                    continue
                arterial = (r == r2 and r in art_rows) or (c == c2 and c in art_cols)
                if not arterial and rng.random() < 0.08:             # a few missing links
                    continue
                speed = 50.0 if arterial else float(rng.choice([20.0, 30.0]))
                a, b = idx(r, c), idx(r2, c2)
                length = haversine_m(D.nodes[a]["y"], D.nodes[a]["x"], D.nodes[b]["y"], D.nodes[b]["x"])
                tt = max(length / (speed / 3.6), 0.1)
                name = f"Arterial {'Row' if r == r2 else 'Col'} {r if r == r2 else c}" if arterial \
                    else f"Street {r}-{c}"
                for u, v in ((a, b), (b, a)):
                    D.add_edge(u, v, length=length, travel_time=tt, geometry=None, name=name,
                               highway="primary" if arterial else "residential")
    comp = max(nx.strongly_connected_components(D), key=len)
    D = D.subgraph(comp).copy()
    nodes = sorted(D.nodes)
    spots = [(3, 3), (3, n - 4), (n - 4, 3), (n - 4, n - 4)]
    hospitals = []
    for k, (r, c) in enumerate(spots):
        node = idx(r, c) if idx(r, c) in D else nodes[int(rng.integers(len(nodes)))]
        hospitals.append(dict(name=f"Synthetic Hospital {chr(65 + k)}", lat=D.nodes[node]["y"],
                              lon=D.nodes[node]["x"], node=node, source="Synthetic"))
    return D, hospitals, "Offline synthetic demo grid (not real map data)"


# --------------------------------------------------------------------------- #
# 2. Simulated traffic (NOT real-time traffic)
# --------------------------------------------------------------------------- #
def apply_traffic(D, scenario: str, seed: int):
    """Seeded congestion multipliers: random base + a few spatial hotspots."""
    cfg = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    T = D.copy()
    edges = sorted(T.edges)
    nodes = sorted(T.nodes)
    hot_idx = rng.choice(len(nodes), size=min(4, len(nodes)), replace=False)
    hot = [(T.nodes[nodes[i]]["y"], T.nodes[nodes[i]]["x"]) for i in hot_idx]
    base = rng.uniform(cfg["lo"], cfg["hi"], size=len(edges))
    for (u, v), b in zip(edges, base):
        my = (T.nodes[u]["y"] + T.nodes[v]["y"]) / 2
        mx = (T.nodes[u]["x"] + T.nodes[v]["x"]) / 2
        dmin = min(haversine_m(my, mx, hy, hx) for hy, hx in hot)
        m = min(b * (1 + cfg["hot"] * math.exp(-(dmin / 400) ** 2)), 5.0)
        d = T[u][v]
        d["mult"] = float(m)
        d["tt"] = d["travel_time"] * m
    return T


# --------------------------------------------------------------------------- #
# 3b. Hospital status + best-hospital selection
# --------------------------------------------------------------------------- #
def simulate_status(T, hospitals, scenario, accident_node, seed):
    rng = random.Random(seed + 99)
    status = {i: ("Full" if rng.random() < 0.25 else "Available") for i in range(len(hospitals))}
    dist = nx.single_source_dijkstra_path_length(T, accident_node, weight="tt")
    order = sorted(range(len(hospitals)), key=lambda i: dist.get(hospitals[i]["node"], math.inf))
    if SCENARIOS[scenario]["force_full"]:
        status[order[0]] = "Full"                       # nearest hospital is Full
    if all(s == "Full" for s in status.values()):
        status[order[-1]] = "Available"                 # always keep one option
    return status


def best_hospital(T, src, hospitals, status):
    """Returns (hospital_index, eta_s, {idx: eta_s}) or None."""
    try:
        dist = nx.single_source_dijkstra_path_length(T, src, weight="tt")
    except nx.NodeNotFound:
        return None
    etas = {i: dist.get(h["node"]) for i, h in enumerate(hospitals)}
    cand = [(e, i) for i, e in etas.items() if e is not None and status[i] == "Available"]
    if not cand:
        return None
    e, i = min(cand)
    return i, e, etas


# --------------------------------------------------------------------------- #
# 4. Route optimisation: Dijkstra alternatives (penalty method) + A* comparison
# --------------------------------------------------------------------------- #
def alternative_routes(T, s, t, k=3, penalty=1.8, max_iter=12):
    pen, routes, seen = {}, [], set()
    for _ in range(max_iter):
        def w(u, v, d, pen=pen):
            return d["tt"] * pen.get((u, v), 1.0)
        try:
            p = nx.dijkstra_path(T, s, t, weight=w)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            break
        edges = set(zip(p[:-1], p[1:]))
        distinct = all(len(edges & set(zip(q[:-1], q[1:]))) / max(1, min(len(edges), len(q) - 1)) < 0.85
                       for q in routes)
        if tuple(p) not in seen and distinct:
            seen.add(tuple(p))
            routes.append(p)
            if len(routes) == k:
                break
        for e in edges:
            pen[e] = pen.get(e, 1.0) * penalty
    routes.sort(key=lambda p: path_time(T, p))
    return [dict(path=p, eta=path_time(T, p), dist_m=path_length(T, p)) for p in routes]


def compare_algorithms(T, s, t, repeats=10):
    speeds = [d["length"] / d["tt"] for _, _, d in T.edges(data=True) if d["tt"] > 0 and d["length"] > 0]
    vmax = max(speeds) if speeds else 1.0
    ys = {n: T.nodes[n]["y"] for n in T.nodes}
    xs = {n: T.nodes[n]["x"] for n in T.nodes}

    def h(a, b):  # admissible: straight-line distance at the fastest possible speed
        return haversine_m(ys[a], xs[a], ys[b], xs[b]) / vmax

    t0 = time.perf_counter()
    for _ in range(repeats):
        pd_ = nx.dijkstra_path(T, s, t, weight="tt")
    t_d = (time.perf_counter() - t0) / repeats * 1000
    t0 = time.perf_counter()
    for _ in range(repeats):
        pa = nx.astar_path(T, s, t, heuristic=h, weight="tt")
    t_a = (time.perf_counter() - t0) / repeats * 1000
    cd, ca = path_time(T, pd_), path_time(T, pa)
    return dict(dijkstra_ms=t_d, astar_ms=t_a, dijkstra_s=cd, astar_s=ca,
                same_cost=abs(cd - ca) < 1e-6)


# --------------------------------------------------------------------------- #
# 6. Static baseline (free-flow route, no live traffic knowledge, no rerouting)
# --------------------------------------------------------------------------- #
def baseline_trip(D, E, hospitals, status, accident_node):
    try:
        dist = nx.single_source_dijkstra_path_length(D, accident_node, weight="travel_time")
        cands = [(dist[h["node"]], i) for i, h in enumerate(hospitals) if h["node"] in dist]
        if not cands:
            return None
        _, bi = min(cands)                              # nearest by free-flow time, ignores status
        target = hospitals[bi]["node"]
        path = nx.dijkstra_path(D, accident_node, target, weight="travel_time")
        total, blocked = 0.0, False
        for u, v in zip(path[:-1], path[1:]):
            if not E.has_edge(u, v):                    # hits a closed road
                blocked = True
                total += BLOCK_PENALTY_S
                rest = nx.dijkstra_path(E, u, target, weight="travel_time")  # naive free-flow detour
                total += path_time(E, rest)
                break
            total += E[u][v]["tt"]
        diverted, final = False, bi
        if status[bi] == "Full":                        # arrives, hospital is Full -> diverted
            diverted = True
            total += DIVERSION_PENALTY_S
            d2 = nx.single_source_dijkstra_path_length(E, target, weight="travel_time")
            c2 = [(d2[h["node"]], i) for i, h in enumerate(hospitals)
                  if status[i] == "Available" and h["node"] in d2]
            if not c2:
                return None
            _, final = min(c2)
            p2 = nx.dijkstra_path(E, target, hospitals[final]["node"], weight="travel_time")
            total += path_time(E, p2)
        return dict(total=total, path=path, hospital=bi, final_hospital=final,
                    blocked=blocked, diverted=diverted)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


# --------------------------------------------------------------------------- #
# 5. Full simulation with dynamic rerouting
# --------------------------------------------------------------------------- #
def simulate(D, scenario, accident_node, hospitals, seed, status=None,
             event_type="default", algo_repeats=10):
    cfg = SCENARIOS[scenario]
    T = apply_traffic(D, scenario, seed)
    if status is None:
        status = simulate_status(T, hospitals, scenario, accident_node, seed)
    plan = best_hospital(T, accident_node, hospitals, status)
    if plan is None:
        return dict(ok=False, reason="No available hospital is reachable from the accident location.")
    hi, eta0, etas0 = plan
    dest = hospitals[hi]["node"]
    try:
        path = nx.dijkstra_path(T, accident_node, dest, weight="tt")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return dict(ok=False, reason="Disconnected road network: no path to the chosen hospital.")
    alts = alternative_routes(T, accident_node, dest)
    algo = compare_algorithms(T, accident_node, dest, repeats=algo_repeats)

    # --- ambulance travels along the route until the disruption trigger ---
    ev = cfg["event"] if event_type == "default" else event_type
    trigger, elapsed, idx = EVENT_PROGRESS * eta0, 0.0, 0
    while idx < len(path) - 1 and elapsed < trigger:
        elapsed += T[path[idx]][path[idx + 1]]["tt"]
        idx += 1
    E = T.copy()
    event = None
    if ev and len(path) - 1 - idx >= 3:
        if ev == "closure":
            u, v = path[idx + 1], path[idx + 2]
            E.remove_edge(u, v)
            if E.has_edge(v, u):
                E.remove_edge(v, u)
            event = dict(type="Road closure", edges=[(u, v)], street=T[u][v]["name"] or "unnamed road")
        else:
            last = min(idx + 6, len(path) - 2)
            edges = [(path[i], path[i + 1]) for i in range(idx, last + 1)]
            for u, v in edges:
                E[u][v]["tt"] *= 4.0
                E[u][v]["mult"] *= 4.0
            event = dict(type="Sudden congestion", edges=edges,
                         street=T[edges[-1][0]][edges[-1][1]]["name"] or "unnamed road")

    cur = path[idx]
    plan2 = best_hospital(E, cur, hospitals, status)
    if plan2 is None:
        return dict(ok=False, reason="No route to any available hospital after the disruption.")
    hi2, remaining, _ = plan2
    try:
        new_path = nx.dijkstra_path(E, cur, hospitals[hi2]["node"], weight="tt")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return dict(ok=False, reason="Disconnected road network after the disruption.")
    resq_total = elapsed + remaining

    rest_old = path[idx:]
    if all(E.has_edge(a, b) for a, b in zip(rest_old[:-1], rest_old[1:])):
        continue_cost = elapsed + path_time(E, rest_old)
    else:
        continue_cost = math.inf
    rerouted = event is not None and (hi2 != hi or new_path != rest_old)

    if event is None:
        alert = "No disruption occurred - ambulance followed its planned route."
    elif rerouted:
        gain = "route was blocked" if math.isinf(continue_cost) else f"saves {fmt(continue_cost - resq_total)}"
        alert = (f"{event['type']} detected on '{event['street']}' after {fmt(elapsed)} of travel. "
                 f"ResQRoute recalculated from the ambulance's current position ({gain}). "
                 f"New remaining ETA {fmt(remaining)}"
                 + (f"; destination changed to {hospitals[hi2]['name']}." if hi2 != hi else "."))
    else:
        alert = (f"{event['type']} detected on '{event['street']}', but the original route "
                 "is still the fastest - no reroute needed.")

    base = baseline_trip(D, E, hospitals, status, accident_node)
    if base is None:
        return dict(ok=False, reason="Baseline route could not be computed (disconnected network).")
    saved = base["total"] - resq_total
    return dict(ok=True, scenario=scenario, seed=seed, accident_node=accident_node, status=status,
                hospital=hi, final_hospital=hi2, etas0=etas0, path=path, idx=idx, new_path=new_path,
                alts=alts, algo=algo, event=event, alert=alert, rerouted=rerouted,
                planned_eta=eta0, elapsed_at_event=elapsed, remaining=remaining,
                resq_total=resq_total, continue_cost=continue_cost, baseline=base,
                baseline_total=base["total"], saved=saved,
                pct_saved=100 * saved / base["total"] if base["total"] > 0 else 0.0, T=T, E=E)


# --------------------------------------------------------------------------- #
# 7. Batch experiments
# --------------------------------------------------------------------------- #
def run_batch(D, hospitals, n=40, seed=42, progress_cb=None):
    nodes = sorted(D.nodes)
    hosp_nodes = {h["node"] for h in hospitals}
    rows, total, done = [], len(SCENARIOS) * n, 0
    for si, sc in enumerate(SCENARIOS):
        for i in range(n):
            rng = np.random.default_rng(seed + i)       # same accidents across scenarios
            acc = nodes[int(rng.integers(len(nodes)))]
            while acc in hosp_nodes:
                acc = nodes[int(rng.integers(len(nodes)))]
            run_seed = seed + 1000 * si + i
            r = simulate(D, sc, acc, hospitals, run_seed, algo_repeats=3)
            row = dict(scenario=sc, run=i + 1, seed=run_seed, accident_node=acc, ok=r["ok"])
            if r["ok"]:
                row.update(hospital=hospitals[r["final_hospital"]]["name"],
                           planned_eta_s=round(r["planned_eta"], 1),
                           resq_time_s=round(r["resq_total"], 1),
                           baseline_time_s=round(r["baseline_total"], 1),
                           time_saved_s=round(r["saved"], 1), pct_saved=round(r["pct_saved"], 2),
                           rerouted=r["rerouted"], baseline_blocked=r["baseline"]["blocked"],
                           baseline_diverted=r["baseline"]["diverted"],
                           baseline_penalty_s=BLOCK_PENALTY_S * int(r["baseline"]["blocked"])
                           + DIVERSION_PENALTY_S * int(r["baseline"]["diverted"]),
                           dijkstra_ms=round(r["algo"]["dijkstra_ms"], 3),
                           astar_ms=round(r["algo"]["astar_ms"], 3),
                           astar_same_cost=r["algo"]["same_cost"])
            else:
                row["reason"] = r["reason"]
            rows.append(row)
            done += 1
            if progress_cb:
                progress_cb(done / total, f"{sc}: run {i + 1}/{n}")
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["ok"]]
    if ok.empty:
        return pd.DataFrame()
    s = ok.groupby("scenario").agg(
        runs=("run", "count"),
        resqroute_mean_s=("resq_time_s", "mean"),
        baseline_mean_s=("baseline_time_s", "mean"),
        saved_mean_s=("time_saved_s", "mean"),
        saved_median_s=("time_saved_s", "median"),
        penalty_mean_s=("baseline_penalty_s", "mean"),
        saved_std_s=("time_saved_s", "std"),
        saved_pct_mean=("pct_saved", "mean"),
        reroute_rate_pct=("rerouted", lambda x: 100 * x.mean()),
        win_rate_pct=("time_saved_s", lambda x: 100 * (x > 0).mean()),
        dijkstra_ms=("dijkstra_ms", "mean"),
        astar_ms=("astar_ms", "mean"),
    ).reset_index()
    # time saved that does NOT come from the assumed fixed baseline penalties
    s["saved_excl_penalty_mean_s"] = s["saved_mean_s"] - s["penalty_mean_s"]
    s["scenario"] = pd.Categorical(s["scenario"], list(SCENARIOS), ordered=True)
    return s.sort_values("scenario").round(2).reset_index(drop=True)


def save_batch(df, summary):
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / "batch_results.csv", index=False)
    summary.to_csv(RESULTS_DIR / "batch_summary.csv", index=False)


# --------------------------------------------------------------------------- #
# 8. Streamlit dashboard
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def cached_parse(text):
    return parse_location(text)


@st.cache_resource(show_spinner="Loading road network (first run downloads from OpenStreetMap)...")
def cached_city(lat, lon, dist):
    return load_city(lat, lon, dist)


@st.cache_resource(show_spinner=False)
def cached_synth():
    return make_synthetic_city()


def travel_profile(res):
    travel = res["path"][: res["idx"] + 1] + res["new_path"][1:]
    cum = [0.0]
    for i in range(len(travel) - 1):
        G = res["T"] if i < res["idx"] else res["E"]
        cum.append(cum[-1] + G[travel[i]][travel[i + 1]]["tt"])
    return travel, cum


def build_result_map(res, hospitals, show_cong, step):
    T, E = res["T"], res["E"]
    a = res["accident_node"]
    m = folium.Map(location=[T.nodes[a]["y"], T.nodes[a]["x"]], zoom_start=15, tiles="OpenStreetMap")
    if show_cong:
        fg = folium.FeatureGroup("Simulated congestion (>= 2.0x)")
        n = 0
        for u, v, d in E.edges(data=True):
            if d.get("mult", 1) >= 2.0 and n < 1500:
                folium.PolyLine(edge_coords(E, u, v), color="#ff9800", weight=3, opacity=0.6,
                                tooltip=f"Simulated congestion x{d['mult']:.1f}").add_to(fg)
                n += 1
        fg.add_to(m)
    fg = folium.FeatureGroup("Alternative routes (Dijkstra)")
    for i, alt in enumerate(res["alts"]):
        folium.PolyLine(path_coords(T, alt["path"]), color=ALT_COLORS[i], weight=7 - 2 * i, opacity=0.75,
                        tooltip=f"Route {i + 1}: {fmt(alt['eta'])}, {alt['dist_m'] / 1000:.2f} km").add_to(fg)
    fg.add_to(m)
    fg = folium.FeatureGroup("Baseline static route", show=False)
    folium.PolyLine(path_coords(T, res["baseline"]["path"]), color="#795548", weight=4,
                    dash_array="8", tooltip=f"Static baseline: {fmt(res['baseline_total'])}").add_to(fg)
    fg.add_to(m)
    fg = folium.FeatureGroup("Dynamic reroute")
    if res["rerouted"]:
        folium.PolyLine(path_coords(E, res["new_path"]), color="#00c853", weight=8, opacity=0.9,
                        tooltip=f"Rerouted path: {fmt(res['remaining'])} remaining").add_to(fg)
    if res["event"]:
        for u, v in res["event"]["edges"]:
            folium.PolyLine(edge_coords(T, u, v), color="#d50000", weight=9,
                            tooltip=res["event"]["type"]).add_to(fg)
    fg.add_to(m)
    travel, cum = travel_profile(res)
    if step > 0:
        trail = []
        for i in range(step):
            trail.extend(edge_coords(T if i < res["idx"] else E, travel[i], travel[i + 1]))
        folium.PolyLine(trail, color="black", weight=3, tooltip="Travelled trail").add_to(m)
    for i, h in enumerate(hospitals):
        st_ = res["status"][i]
        star = i == res["final_hospital"]
        folium.Marker([h["lat"], h["lon"]],
                      icon=folium.Icon(color="green" if st_ == "Available" else "red",
                                       icon="star" if star else "plus-sign"),
                      tooltip=f"{h['name']} - {st_}" + (" (destination)" if star else "")).add_to(m)
    folium.Marker([T.nodes[a]["y"], T.nodes[a]["x"]], tooltip="Accident",
                  icon=folium.Icon(color="orange", icon="warning-sign")).add_to(m)
    n = travel[step]
    folium.Marker([T.nodes[n]["y"], T.nodes[n]["x"]], tooltip=f"Ambulance - elapsed {fmt(cum[step])}",
                  icon=folium.Icon(color="blue", icon="ambulance", prefix="fa")).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m


def main_ui():
    st.set_page_config(page_title="ResQRoute", page_icon="🚑", layout="wide")
    st.title("🚑 ResQRoute")
    st.caption("Ambulance route optimisation & emergency response simulation. "
               "Road network = real OpenStreetMap data. **Traffic, road closures and hospital "
               "availability are SIMULATED (seeded random) - this is not real-time traffic.**")

    with st.sidebar:
        st.header("Area")
        loc_text = st.text_input("Location (place name or 'lat, lon')", DEFAULT_LOCATION)
        radius = st.select_slider("Network half-width (m)", [1000, 1250, 1500], DEFAULT_RADIUS_M)
        offline = st.checkbox("Use offline synthetic demo city (no internet)", False,
                              help="A generated grid city for reviewers without internet. Not real map data.")
        try:
            if offline:
                lat, lon = 13.0732, 80.2609
                D, hospitals, source = cached_synth()
            else:
                lat, lon, _ = cached_parse(loc_text)
                D, hospitals, source = cached_city(round(lat, 5), round(lon, 5), radius)
        except Exception as exc:
            st.error(f"{exc}\n\nTip: tick 'Use offline synthetic demo city' to try the app without internet.")
            st.stop()
        st.caption(f"{D.number_of_nodes()} nodes, {D.number_of_edges()} road segments. Source: {source}")

        st.header("Scenario")
        scenario = st.selectbox("Traffic scenario", list(SCENARIOS))
        event_label = st.selectbox("Dynamic disruption during trip", list(EVENT_LABELS))
        seed = st.number_input("Random seed", 0, 1_000_000, 42)

        st.header("Accident location")
        mode = st.radio("Select by", ["Random (seeded)", "Click on map", "Enter coordinates"])
        c1, c2 = st.columns(2)
        in_lat = c1.number_input("Lat", value=float(lat), format="%.5f")
        in_lon = c2.number_input("Lon", value=float(lon), format="%.5f")

        st.header("Hospital availability")
        manual = st.checkbox("Set statuses manually")
        manual_status = {}
        if manual:
            for i, h in enumerate(hospitals):
                manual_status[i] = "Available" if st.checkbox(f"{h['name']} available", True, key=f"h{i}") else "Full"
        show_cong = st.checkbox("Show simulated congestion layer", True)
        run = st.button("▶ Run simulation", type="primary", width="stretch")

    tab_sim, tab_batch, tab_about = st.tabs(["Simulation", "Batch experiments", "About"])

    # ---------------- Simulation tab ----------------
    with tab_sim:
        if mode == "Click on map":
            with st.expander("Click the map to place the accident", expanded=True):
                pm = folium.Map(location=[lat, lon], zoom_start=15)
                for h in hospitals:
                    folium.Marker([h["lat"], h["lon"]], tooltip=h["name"],
                                  icon=folium.Icon(color="green", icon="plus-sign")).add_to(pm)
                acc_sel = st.session_state.get("acc")
                if acc_sel:
                    folium.Marker(acc_sel, icon=folium.Icon(color="orange", icon="warning-sign")).add_to(pm)
                out = st_folium(pm, height=380, use_container_width=True, key="pick",
                                returned_objects=["last_clicked"])
                if out and out.get("last_clicked"):
                    st.session_state["acc"] = (out["last_clicked"]["lat"], out["last_clicked"]["lng"])
                st.caption(f"Selected: {st.session_state.get('acc', 'none yet')}")

        if run:
            if mode == "Random (seeded)":
                rng = np.random.default_rng(int(seed))
                nodes = sorted(D.nodes)
                hn = {h["node"] for h in hospitals}
                acc_node = nodes[int(rng.integers(len(nodes)))]
                while acc_node in hn:
                    acc_node = nodes[int(rng.integers(len(nodes)))]
            else:
                pt = st.session_state.get("acc") if mode == "Click on map" else (in_lat, in_lon)
                if not pt:
                    st.warning("Click the map to choose an accident location first.")
                    st.stop()
                acc_node, off = nearest_node(D, pt[0], pt[1])
                if off > 500:
                    st.warning(f"Chosen point is {off:.0f} m from the road network; snapped to nearest road.")
            if manual and all(s == "Full" for s in manual_status.values()):
                st.error("All hospitals are marked Full. Mark at least one as available.")
                st.stop()
            with st.spinner("Simulating..."):
                res = simulate(D, scenario, acc_node, hospitals, int(seed),
                               status=manual_status if manual else None,
                               event_type=EVENT_LABELS[event_label])
            if not res["ok"]:
                st.error(res["reason"])
                st.stop()
            res["run_id"] = st.session_state.get("run_counter", 0) + 1
            st.session_state["run_counter"] = res["run_id"]
            st.session_state["res"] = res

        res = st.session_state.get("res")
        if not res:
            st.info("Choose a scenario and accident location in the sidebar, then press **Run simulation**.")
        else:
            (st.warning if res["rerouted"] else st.success)(("🔀 " if res["rerouted"] else "✅ ") + res["alert"])
            k = st.columns(4)
            k[0].metric("ResQRoute total ETA", fmt(res["resq_total"]))
            k[1].metric("Static baseline ETA", fmt(res["baseline_total"]))
            k[2].metric("Time saved", fmt(abs(res["saved"])), f"{res['pct_saved']:+.1f}%")
            k[3].metric("Destination", hospitals[res["final_hospital"]]["name"])

            travel, cum = travel_profile(res)
            step = st.slider("Ambulance progress along route (node index)", 0, len(travel) - 1,
                             res["idx"], key=f"step_{res['run_id']}")
            st.caption(f"Elapsed {fmt(cum[step])} of {fmt(cum[-1])}. Disruption occurs at node {res['idx']}.")
            left, right = st.columns([3, 2])
            with left:
                m = build_result_map(res, hospitals, show_cong, step)
                st_folium(m, height=560, use_container_width=True, returned_objects=[],
                          key=f"map_{res['run_id']}_{step}")
            with right:
                st.subheader("Alternative routes")
                best = res["alts"][0]["eta"]
                st.dataframe(pd.DataFrame([
                    dict(Route=f"Route {i + 1}", ETA=fmt(a["eta"]), Distance_km=round(a["dist_m"] / 1000, 2),
                         Delta_vs_fastest=f"+{fmt(a['eta'] - best)}" if i else "-")
                    for i, a in enumerate(res["alts"])]), hide_index=True, width="stretch")
                st.subheader("Hospitals")
                st.dataframe(pd.DataFrame([
                    dict(Hospital=h["name"], Status=res["status"][i],
                         ETA_at_dispatch=fmt(res["etas0"][i]),
                         Selected="initial" if i == res["hospital"] else ("final" if i == res["final_hospital"] else ""))
                    for i, h in enumerate(hospitals)]), hide_index=True, width="stretch")
                st.subheader("ETA comparison (min)")
                rows = {"ResQRoute (dynamic)": res["resq_total"] / 60,
                        "Static baseline": res["baseline_total"] / 60}
                if math.isfinite(res["continue_cost"]):
                    rows["Original route, no reroute"] = res["continue_cost"] / 60
                st.bar_chart(pd.Series(rows, name="minutes"))
                st.subheader("Algorithm runtime (ms)")
                al = res["algo"]
                st.bar_chart(pd.Series({"Dijkstra": al["dijkstra_ms"], "A*": al["astar_ms"]}, name="ms"))
                st.caption(f"Both algorithms found {'the same' if al['same_cost'] else 'different'} "
                           f"optimal cost ({fmt(al['dijkstra_s'])}).")
                if res["baseline"]["blocked"] or res["baseline"]["diverted"]:
                    st.caption("Baseline penalties applied: "
                               + ("blocked road (+120 s) " if res["baseline"]["blocked"] else "")
                               + ("full-hospital diversion (+120 s)" if res["baseline"]["diverted"] else ""))

    # ---------------- Batch tab ----------------
    with tab_batch:
        c1, c2 = st.columns(2)
        n_runs = c1.slider("Runs per scenario", 30, 50, 40)
        b_seed = c2.number_input("Batch seed", 0, 1_000_000, 42, key="bseed")
        if st.button("Run batch experiments (4 scenarios)"):
            bar = st.progress(0.0)
            df = run_batch(D, hospitals, n_runs, int(b_seed), lambda p, t: bar.progress(p, text=t))
            summary = summarize(df)
            if summary.empty:
                st.error("All batch runs failed - check the road network.")
            else:
                save_batch(df, summary)
                st.session_state["batch"] = (df, summary)
        if "batch" in st.session_state:
            df, summary = st.session_state["batch"]
            st.success(f"Saved to {RESULTS_DIR / 'batch_results.csv'} and batch_summary.csv")
            st.subheader("Summary statistics")
            st.dataframe(summary, hide_index=True, width="stretch")
            a, b = st.columns(2)
            a.caption("Mean total travel time (s)")
            a.bar_chart(summary.set_index("scenario")[["resqroute_mean_s", "baseline_mean_s"]])
            b.caption("Mean time saved (s) and reroute rate (%)")
            b.bar_chart(summary.set_index("scenario")[["saved_mean_s", "reroute_rate_pct"]])
            st.caption("Dijkstra vs A* mean runtime (ms)")
            st.bar_chart(summary.set_index("scenario")[["dijkstra_ms", "astar_ms"]])
            st.download_button("Download results CSV", df.to_csv(index=False), "batch_results.csv", "text/csv")
            st.download_button("Download summary CSV", summary.to_csv(index=False), "batch_summary.csv", "text/csv")
            with st.expander("Raw results"):
                st.dataframe(df, width="stretch")

    # ---------------- About tab ----------------
    with tab_about:
        st.markdown(f"""
**How it works**
- **Network:** OSMnx 2.x drive network, largest strongly connected component, cached as GraphML in `data/`.
- **Traffic (simulated):** each segment gets a seeded congestion multiplier (random base + spatial hotspots). Not live traffic.
- **Routing:** Dijkstra with edge penalties yields up to 3 alternatives; A* (straight-line / max-speed heuristic) is timed against Dijkstra.
- **Dynamic rerouting:** after {int(EVENT_PROGRESS * 100)}% of the planned ETA a closure or 4x congestion appears ahead; the route and destination are recomputed from the ambulance's current node.
- **Baseline:** static free-flow route to the nearest hospital, ignores live traffic and status. Penalties: +{BLOCK_PENALTY_S}s at a closed road (then naive free-flow detour), +{DIVERSION_PENALTY_S}s if the hospital is Full (then diverted to the next nearest).
- **Hospitals:** real OSM hospitals when tagged (otherwise `Simulated Hospital` nodes); Available/Full status is simulated.
""")


# --------------------------------------------------------------------------- #
# CLI batch mode:  python app.py --batch
# --------------------------------------------------------------------------- #
def run_batch_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--synthetic", action="store_true",
                    help="use the offline synthetic demo city instead of downloading OSM data")
    ap.add_argument("--location", default=DEFAULT_LOCATION)
    ap.add_argument("--radius", type=int, default=DEFAULT_RADIUS_M)
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.synthetic:
        D, hospitals, source = make_synthetic_city()
    else:
        lat, lon, _ = parse_location(a.location)
        D, hospitals, source = load_city(round(lat, 5), round(lon, 5), a.radius)
    print(f"Network: {D.number_of_nodes()} nodes ({source}); hospitals: {[h['name'] for h in hospitals]}")
    df = run_batch(D, hospitals, a.runs, a.seed,
                   lambda p, t: print(f"\r{p * 100:5.1f}%  {t}      ", end="", flush=True))
    summary = summarize(df)
    save_batch(df, summary)
    print("\n", summary.to_string(index=False))
    print(f"\nSaved to {RESULTS_DIR}")


if __name__ == "__main__":
    if "--batch" in sys.argv:
        run_batch_cli()
    else:
        main_ui()
