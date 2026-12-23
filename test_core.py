"""Offline tests for ResQRoute (synthetic grid city, no internet needed).

Run:  pytest -q
"""
import math
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app  # noqa: E402


@pytest.fixture(scope="module")
def city():
    D, hospitals, _ = app.make_synthetic_city()
    return D, hospitals


def pick_accident(D, hospitals, k=0):
    hosp = {h["node"] for h in hospitals}
    nodes = [n for n in sorted(D.nodes) if n not in hosp]
    return nodes[(k * 37 + 11) % len(nodes)]


def test_synthetic_city_is_connected_and_valid(city):
    D, hospitals = city
    assert nx.is_strongly_connected(D)
    assert len(hospitals) >= 3
    assert all(h["node"] in D for h in hospitals)
    assert all(d["travel_time"] > 0 and d["length"] > 0 for _, _, d in D.edges(data=True))


def test_traffic_is_seeded_and_scenarios_differ(city):
    D, _ = city
    a = app.apply_traffic(D, "Peak traffic", 5)
    b = app.apply_traffic(D, "Peak traffic", 5)
    c = app.apply_traffic(D, "Peak traffic", 6)
    ta = [d["tt"] for _, _, d in sorted(a.edges(data=True), key=lambda e: (e[0], e[1]))]
    tb = [d["tt"] for _, _, d in sorted(b.edges(data=True), key=lambda e: (e[0], e[1]))]
    tc = [d["tt"] for _, _, d in sorted(c.edges(data=True), key=lambda e: (e[0], e[1]))]
    assert ta == tb              # same seed -> identical
    assert ta != tc              # different seed -> different
    normal = app.apply_traffic(D, "Normal traffic", 5)
    assert np.mean([d["mult"] for *_, d in a.edges(data=True)]) > \
        np.mean([d["mult"] for *_, d in normal.edges(data=True)])
    assert all(d["mult"] >= 1.0 for *_, d in a.edges(data=True))


def test_dijkstra_equals_astar(city):
    D, hospitals = city
    T = app.apply_traffic(D, "Peak traffic", 3)
    for k in range(5):
        s = pick_accident(D, hospitals, k)
        t = hospitals[k % len(hospitals)]["node"]
        r = app.compare_algorithms(T, s, t, repeats=1)
        assert r["same_cost"]


def test_alternatives_are_valid_paths_sorted_by_eta(city):
    D, hospitals = city
    T = app.apply_traffic(D, "Normal traffic", 1)
    s, t = pick_accident(D, hospitals, 2), hospitals[0]["node"]
    alts = app.alternative_routes(T, s, t)
    assert 1 <= len(alts) <= 3
    etas = [a["eta"] for a in alts]
    assert etas == sorted(etas)
    for a in alts:
        assert a["path"][0] == s and a["path"][-1] == t
        assert all(T.has_edge(u, v) for u, v in zip(a["path"][:-1], a["path"][1:]))
    # the fastest alternative equals the true shortest path cost
    assert math.isclose(etas[0], nx.dijkstra_path_length(T, s, t, weight="tt"), rel_tol=1e-9)


def test_best_hospital_skips_full(city):
    D, hospitals = city
    T = app.apply_traffic(D, "Normal traffic", 1)
    s = pick_accident(D, hospitals, 1)
    all_ok = {i: "Available" for i in range(len(hospitals))}
    first, _, _ = app.best_hospital(T, s, hospitals, all_ok)
    blocked = dict(all_ok)
    blocked[first] = "Full"
    second, _, _ = app.best_hospital(T, s, hospitals, blocked)
    assert second != first
    assert app.best_hospital(T, s, hospitals, {i: "Full" for i in all_ok}) is None


@pytest.mark.parametrize("scenario", list(app.SCENARIOS))
def test_every_scenario_runs(city, scenario):
    D, hospitals = city
    r = app.simulate(D, scenario, pick_accident(D, hospitals, 3), hospitals, 42, algo_repeats=1)
    assert r["ok"], r.get("reason")
    assert r["resq_total"] > 0 and r["baseline_total"] > 0
    assert r["algo"]["same_cost"]
    assert r["status"][r["final_hospital"]] == "Available"   # never sends to a Full hospital


def test_simulation_is_reproducible(city):
    D, hospitals = city
    acc = pick_accident(D, hospitals, 4)
    a = app.simulate(D, "Road closure", acc, hospitals, 42, algo_repeats=1)
    b = app.simulate(D, "Road closure", acc, hospitals, 42, algo_repeats=1)
    assert a["ok"] and b["ok"]
    assert a["resq_total"] == b["resq_total"]
    assert a["baseline_total"] == b["baseline_total"]
    assert a["path"] == b["path"] and a["alert"] == b["alert"]


def test_forced_closure_removes_edge_and_reroute_avoids_it(city):
    D, hospitals = city
    found = False
    for k in range(25):
        r = app.simulate(D, "Road closure", pick_accident(D, hospitals, k), hospitals, 42 + k,
                         algo_repeats=1)
        if r["ok"] and r["event"]:
            found = True
            for u, v in r["event"]["edges"]:
                assert not r["E"].has_edge(u, v)           # closed in the post-event graph
                assert r["T"].has_edge(u, v)               # but open in the original
                assert (u, v) not in set(zip(r["new_path"][:-1], r["new_path"][1:]))
            assert r["alert"].startswith("Road closure")
            break
    assert found, "no run produced a closure event"


def test_hospital_full_baseline_is_diverted(city):
    D, hospitals = city
    seen = False
    for k in range(10):
        r = app.simulate(D, "Hospital full", pick_accident(D, hospitals, k), hospitals, 42 + k,
                         algo_repeats=1)
        assert r["ok"]
        nearest_free_flow = r["baseline"]["hospital"]
        if r["status"][nearest_free_flow] == "Full":
            seen = True
            assert r["baseline"]["diverted"]
            assert r["final_hospital"] != nearest_free_flow
            assert r["baseline_total"] >= app.DIVERSION_PENALTY_S
    assert seen


def test_manual_status_is_respected(city):
    D, hospitals = city
    status = {i: "Full" for i in range(len(hospitals))}
    status[len(hospitals) - 1] = "Available"
    r = app.simulate(D, "Normal traffic", pick_accident(D, hospitals, 5), hospitals, 1,
                     status=status, algo_repeats=1)
    assert r["ok"] and r["final_hospital"] == len(hospitals) - 1


def test_batch_and_summary(city, tmp_path, monkeypatch):
    D, hospitals = city
    df = app.run_batch(D, hospitals, n=3, seed=42)
    assert len(df) == 3 * len(app.SCENARIOS)
    assert df["ok"].all()
    summary = app.summarize(df)
    assert list(summary["scenario"]) == list(app.SCENARIOS)
    assert (summary["runs"] == 3).all()
    # same seed -> same batch
    df2 = app.run_batch(D, hospitals, n=3, seed=42)
    assert df["resq_time_s"].tolist() == df2["resq_time_s"].tolist()
    monkeypatch.setattr(app, "RESULTS_DIR", tmp_path)
    app.save_batch(df, summary)
    assert (tmp_path / "batch_results.csv").exists() and (tmp_path / "batch_summary.csv").exists()


def test_fmt():
    assert app.fmt(125) == "2 min 05 s"
    assert app.fmt(None) == "n/a"
    assert app.fmt(float("inf")) == "n/a"
