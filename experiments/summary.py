"""Key numbers of Experiments 1-4: decay rates, efficiency ranges, enclosure checks."""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "results").mkdir(exist_ok=True)
RES = ROOT / "results"


def load(name):
    f = RES / name
    return json.loads(f.read_text()) if f.exists() else None


def decay_rate(rows, a_min, a_max):
    a = np.array([r["a"] for r in rows if a_min <= r["a"] <= a_max])
    g = np.array([r["rel_gap"] for r in rows if a_min <= r["a"] <= a_max])
    return float(-np.polyfit(a, np.log(g), 1)[0]) if len(a) >= 2 else float("nan")


def eta_range(rows, tol=0.05):
    vals = [0.5 * (r["eta_min"] + r["eta_max"]) for r in rows
            if math.isfinite(r["eta_max"]) and r["eta_max"] - r["eta_min"] < tol]
    return [min(vals), max(vals)] if vals else None


summary = {"two_pi": 2 * math.pi}
for case in ["L", "T", "X"]:
    d = load(f"ex1_junctions_2d_{case}.json")
    if d:
        full, ref = d["reference_full"], d["reference_skeleton"]
        summary[f"ex1_{case}"] = {
            "decay_rate_a_0.75_2.5": decay_rate(d["rows"], 0.75, 2.5),
            "eta_range": eta_range(d["rows"]),
            "all_enclose": all(r["encloses_reference"] for r in d["rows"]),
            "references_overlap": bool(full["E_minus"] <= ref["E_plus"]
                                       and ref["E_minus"] <= full["E_plus"]),
            "full_rel_width": (full["E_plus"] - full["E_minus"]) / full["E_plus"],
            "skeleton_ref_rel_width": (ref["E_plus"] - ref["E_minus"]) / ref["E_plus"],
            "kirchhoff_rel_error": (d["kirchhoff"] - ref["E_plus"]) / ref["E_plus"],
            "gap_at_a1": [r["rel_gap"] for r in d["rows"] if r["a"] == 1.0][0],
            "max_div_correction": max(r["div_correction"] for r in d["rows"]),
        }
d = load("ex2_discrete_2d.json")
if d:
    summary["ex2"] = {"eta_range": eta_range(d["rows"]),
                      "all_enclose": all(r["encloses_reference"] for r in d["rows"])}
d = load("ex3_manhattan_2d.json")
if d:
    rows = d["rows"]
    summary["ex3"] = {
        "n_networks": len(rows),
        "junctions": [min(r["n_junctions"] for r in rows), max(r["n_junctions"] for r in rows)],
        "eta_range": eta_range(rows),
        "all_enclose": all(r["encloses_reference"] for r in rows),
        "rel_gap_range": [min(r["rel_gap"] for r in rows), max(r["rel_gap"] for r in rows)],
        "kirchhoff_over_gap_range": [min(abs(r["kirchhoff_rel_error"]) / r["rel_gap"]
                                         for r in rows),
                                     max(abs(r["kirchhoff_rel_error"]) / r["rel_gap"]
                                         for r in rows)],
        "max_ref_rel_width": max(r["ref_rel_width"] for r in rows),
    }
for case in ["corner", "T", "X6"]:
    d = load(f"ex4_junctions_3d_{case}.json")
    if d and d["rows"]:
        e = {"decay_rate_a_0.25_0.75": decay_rate(d["rows"], 0.25, 0.75),
             "eta_range": eta_range(d["rows"], tol=0.15),
             "eta_intervals": [[r["a"], r["eta_min"], r["eta_max"]] for r in d["rows"]],
             "all_enclose": all(r["encloses_reference"] for r in d["rows"]),
             "ref_rel_width": (d["reference_skeleton"]["E_plus"]
                               - d["reference_skeleton"]["E_minus"])
             / d["reference_skeleton"]["E_plus"],
             "gap_at_a1": [r["rel_gap"] for r in d["rows"] if r["a"] == 1.0][:1]}
        if "reference_full" in d:
            f, s = d["reference_full"], d["reference_skeleton"]
            e["references_overlap"] = bool(f["E_minus"] <= s["E_plus"]
                                           and s["E_minus"] <= f["E_plus"])
        summary[f"ex4_{case}"] = e

# ---- conforming finite elements (NGSolve)
for case in ["L", "T", "X"]:
    d = load(f"fe1_junctions_2d_{case}.json")
    if d:
        f = d["reference_full"]
        summary[f"fe1_{case}"] = {
            "decay_rate_a_0.75_2.5": decay_rate(d["rows"], 0.75, 2.5),
            "eta_range": eta_range(d["rows"]),
            "all_enclose": all(r["encloses_reference"] for r in d["rows"]),
            "references_consistent": d["references_consistent"],
            "reference_rel_width": (d["reference"][1] - d["reference"][0]) / d["reference"][1],
            "gap_at_a1": [r["rel_gap"] for r in d["rows"] if r["a"] == 1.0][0],
            "full_domain_rel_width": (f["E_plus"] - f["E_minus"]) / f["E_plus"],
        }
d = load("fe2_discrete_2d.json")
if d:
    summary["fe2"] = {
        "eta_range_m_eq_k": eta_range([r for r in d["rows"] if r["m"] == r["k"]]),
        "eta_range_m_eq_k_minus_1": eta_range([r for r in d["rows"] if r["m"] == r["k"] - 1]),
        "all_enclose": all(r["encloses_reference"] for r in d["rows"]),
    }
d = load("fe3_random_2d.json")
if d:
    rnd = {k: v for k, v in d["networks"].items() if k.startswith("random")}
    cs = [c for v in rnd.values() for c in v["cases"].values()]
    if cs:
        summary["fe3"] = {
            "networks": sorted(rnd), "junctions": sorted({v["info"]["junctions"] for v in rnd.values()}),
            "eta_range": [min(c["eta"][0] for c in cs), max(c["eta"][1] for c in cs)],
            "all_inside": all(c["inside"] for c in cs),
            "rel_width_range": [min(c["rel_width"] for c in cs), max(c["rel_width"] for c in cs)],
            "ref_rel_width_max": max(c["ref_rel_width"] for c in cs),
            "kirchhoff_over_width": [min(c["kirchhoff_rel_error"] / c["rel_width"] for c in cs),
                                     max(c["kirchhoff_rel_error"] / c["rel_width"] for c in cs)],
            "calibrated_over_width": [min(c.get("calibrated_over_width", 1e99) for c in cs),
                                      max(c.get("calibrated_over_width", 0) for c in cs)],
            "width_by_eps": {k: [v["cases"]["X"]["rel_width"], v["cases"]["Y"]["rel_width"]]
                             for k, v in rnd.items()},
            "honeycomb_delta": {k: v.get("delta") for k, v in d["networks"].items()
                                if k.startswith("honeycomb")},
        }
for case in ["corner", "T", "X6"]:
    d = load(f"fe4_junctions_3d_{case}.json")
    if d and d["rows"]:
        summary[f"fe4_{case}"] = {
            "decay_rate_a_0.25_1.0": decay_rate(d["rows"], 0.25, 1.0),
            "eta_range": eta_range(d["rows"], tol=0.15),
            "all_enclose": all(r["encloses_reference"] for r in d["rows"]),
            "references_consistent": d.get("references_consistent"),
            "mesh": d.get("mesh", "isotropic"),
        }
d = load("fe4_robustness_3d.json")
if d:
    summary["fe4_robustness"] = {"eta_range": eta_range(d["rows"], tol=0.1),
                                 "all_enclose": all(r["encloses_reference"] for r in d["rows"]),
                                 "rows": [[r["k"], round(r["h"], 3), r["rel_gap"],
                                           0.5 * (r["eta_min"] + r["eta_max"])] for r in d["rows"]]}
(RES / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
