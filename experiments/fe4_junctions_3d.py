"""FE4: 3D junctions with the conforming discretisation of Section 2.4 (P_k, divergence-free RT_m on
tetrahedra) -- bounds, efficiency, decay in a/w, and robustness in h and k = m.

Same networks as experiments/ex4_junctions_3d.py (corner, T, six-member cross; square members of
side w and length 8w). Part A (decay): k = m = 2, maxh = w/2, refined by bisection towards the
re-entrant edges (one level). Reference interval: intersection of the conforming skeleton bounds
with a = 2.5w (k = m = 3; k = m = 2 for the six-member cross) and the HyperHDG reference of
Experiment 4. Part B (robustness): corner with
a = w on quasi-uniform meshes (maxh = w/2, w/3, w/4), k = m = 1, 2, 3.

Part C (decay on graded meshes): k = m = 3 on tensor-product meshes graded towards the re-entrant
edges (as for HyperHDG: h = w/2, three geometric layers, ratio 0.2), split into tetrahedra (Kuhn).
Reference interval: intersection of all guaranteed brackets of the same energy (HyperHDG
reference, part A reference, all part C brackets).

Usage: fe4_junctions_3d.py [A|B|C] [case ...]   Output: results/fe4_junctions_3d_<case>.json,
results/fe4_robustness_3d.json, results/fe4c_junctions_3d_<case>.json
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "results").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from ex4_junctions_3d import CASES, make_net  # noqa: E402
from fem_patchlib import network_patch_data, tensor_network_patch_data  # noqa: E402
from networks import skeleton_bounds  # noqa: E402

A_LIST = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
K, MAXH, LEVELS = 2, 0.5, 1
K_REF, A_REF = 3, 2.5


def reference(case, net):
    k_ref = K_REF if case != "X6" else 2  # six arms: k = m = 3 would need > 12 GB (direct solver)
    rlo, rup, _ = skeleton_bounds(net, A_REF, network_patch_data(net, A_REF, k_ref, k_ref, MAXH,
                                                                 LEVELS, verbose=True))
    brackets = [(rlo, rup)]
    out = {"reference_skeleton": {"a": A_REF, "k": k_ref, "E_minus": rlo, "E_plus": rup}}
    hh = ROOT / "results" / f"ex4_junctions_3d_{case}.json"
    if hh.exists():
        h = json.loads(hh.read_text())["reference_skeleton"]
        out["reference_hyperhdg"] = h
        brackets.append((h["E_minus"], h["E_plus"]))
    out["reference"] = [max(b[0] for b in brackets), min(b[1] for b in brackets)]
    out["references_consistent"] = bool(out["reference"][0] <= out["reference"][1])
    return out


def part_a(case):
    net = make_net(case)
    t0 = time.time()
    out = {"case": case, "k": K, "m": K, "maxh": MAXH, "levels": LEVELS, "rows": []}
    out.update(reference(case, net))
    lo_ref, up_ref = out["reference"]
    out["kirchhoff"] = net.kirchhoff()
    for a in A_LIST:
        lo, up, info = skeleton_bounds(net, a, network_patch_data(net, a, K, K, MAXH, LEVELS,
                                                                  verbose=True))
        row = {"a": a, "E_minus": lo, "E_plus": up, "rel_gap": (up - lo) / up,
               "eta_min": (up - lo) / (up - lo_ref),
               "eta_max": (up - lo) / (up - up_ref) if up > up_ref else float("inf"),
               "encloses_reference": bool(lo <= up_ref and up >= lo_ref),
               "div_correction": info["div_correction"]}
        out["rows"].append(row)
        print(f"FE3D {case} a={a}: rel gap {row['rel_gap']:.3e}, eta in [{row['eta_min']:.3f}, "
              f"{row['eta_max']:.3f}], encloses {row['encloses_reference']}", flush=True)
        (ROOT / "results" / f"fe4_junctions_3d_{case}.json").write_text(json.dumps(out, indent=1))
    out["seconds"] = time.time() - t0
    (ROOT / "results" / f"fe4_junctions_3d_{case}.json").write_text(json.dumps(out, indent=1))


def part_b():
    net = make_net("corner")
    ref = json.loads((ROOT / "results" / "fe4_junctions_3d_corner.json").read_text())["reference"]
    rows = []
    for k in (1, 2, 3):
        for h in (0.5, 1 / 3, 0.25):
            if k == 3 and h < 0.3:
                continue  # memory
            lo, up, _ = skeleton_bounds(net, 1.0, network_patch_data(net, 1.0, k, k, h, 0,
                                                                     verbose=True))
            row = {"k": k, "m": k, "h": h, "E_minus": lo, "E_plus": up, "rel_gap": (up - lo) / up,
                   "eta_min": (up - lo) / (up - ref[0]), "eta_max": (up - lo) / (up - ref[1]),
                   "encloses_reference": bool(lo <= ref[1] and up >= ref[0])}
            rows.append(row)
            print(f"robustness k=m={k} h={h:.3f}: rel gap {row['rel_gap']:.3e}, eta in "
                  f"[{row['eta_min']:.3f}, {row['eta_max']:.3f}]", flush=True)
            (ROOT / "results" / "fe4_robustness_3d.json").write_text(
                json.dumps({"case": "corner", "a": 1.0, "reference": ref, "rows": rows}, indent=1))


KC, HC, LAYERS_C = 3, 0.5, 3
A_LIST_C = [0.25, 0.5, 0.75, 1.0, 1.25]


def part_c(case):
    net = make_net(case)
    t0 = time.time()
    out = {"case": case, "k": KC, "m": KC, "h": HC, "layers": LAYERS_C, "mesh": "graded Kuhn",
           "rows": []}
    brackets = []
    for a in A_LIST_C:
        lo, up, info = skeleton_bounds(net, a, tensor_network_patch_data(net, a, KC, KC, HC,
                                                                         LAYERS_C, verbose=True))
        out["rows"].append({"a": a, "E_minus": lo, "E_plus": up, "rel_gap": (up - lo) / up,
                            "div_correction": info["div_correction"]})
        brackets.append((lo, up))
        print(f"FE3D graded {case} a={a}: rel gap {(up - lo) / up:.3e}", flush=True)
    for name in (f"ex4_junctions_3d_{case}.json", f"fe4_junctions_3d_{case}.json"):
        fpath = ROOT / "results" / name
        if fpath.exists():
            dd = json.loads(fpath.read_text())
            r = dd.get("reference_skeleton")
            if r:
                brackets.append((r["E_minus"], r["E_plus"]))
                out.setdefault("references_used", []).append(name)
    lo_ref, up_ref = max(b[0] for b in brackets), min(b[1] for b in brackets)
    out["reference"] = [lo_ref, up_ref]
    out["references_consistent"] = bool(lo_ref <= up_ref)
    out["kirchhoff"] = net.kirchhoff()
    for row in out["rows"]:
        lo, up = row["E_minus"], row["E_plus"]
        row["eta_min"] = (up - lo) / (up - lo_ref)
        row["eta_max"] = (up - lo) / (up - up_ref) if up > up_ref else float("inf")
        row["encloses_reference"] = bool(lo <= up_ref and up >= lo_ref)
        print(f"  a={row['a']}: eta in [{row['eta_min']:.3f}, {row['eta_max']:.3f}]", flush=True)
    out["seconds"] = time.time() - t0
    (ROOT / "results" / f"fe4c_junctions_3d_{case}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "A"
    if part == "A":
        for case in sys.argv[2:] or list(CASES):
            part_a(case)
    elif part == "C":
        for case in sys.argv[2:] or list(CASES):
            part_c(case)
    else:
        part_b()
