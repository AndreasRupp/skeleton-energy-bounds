"""FE1: 2D junctions with the conforming discretisation of Section 2.4 (P_k, divergence-free RT_m,
k = m) -- guaranteed bounds, efficiency (Theorems 3.2/3.3) and decay in a/w (Theorem 3.4).

Same networks as experiments/ex1_junctions_2d.py (L, T, X junctions, members of length 10w).
Patch meshes: netgen, maxh = w/4, geometrically refined by bisection towards the re-entrant
corners (20 levels).
Reference interval: intersection of guaranteed brackets of the same exact energy: conforming
skeleton bounds with a = 4w (k = m = 8, 26 levels), a full-domain conforming bracket (k = m = 3, mixed
RT x P), and the HyperHDG reference of Experiment 1 (an independent code and discretisation).
Divergence-free RT_m fields are computed as curls of continuous P_{m+1} stream functions, which
is the same space on the simply connected patches.

Output: results/fe1_junctions_2d_<case>.json
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "results").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import fem  # noqa: E402
from ex1_junctions_2d import CASES, make_net  # noqa: E402
from fem_patchlib import network_patch_data  # noqa: E402
from networks import skeleton_bounds  # noqa: E402

A_LIST = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5]
K, MAXH, LEVELS = 6, 0.25, 20
K_REF, A_REF, LEVELS_REF = 8, 4.0, 26


def run(case):
    net = make_net(case)
    t0 = time.time()
    out = {"case": case, "k": K, "m": K, "maxh": MAXH, "levels": LEVELS, "rows": []}
    rlo, rup, _ = skeleton_bounds(net, A_REF,
                                  network_patch_data(net, A_REF, K_REF, K_REF, MAXH, LEVELS_REF))
    out["reference_skeleton"] = {"a": A_REF, "k": K_REF, "E_minus": rlo, "E_plus": rup}
    shape, dirichlet, singular = fem.axis_network_shape(net)
    mesh = fem.make_mesh(shape, 2, 0.5, singular, levels=8, radius=0.5, factor=0.7)
    p = fem.FEMPatch(mesh, 2, [], 3, 3)
    fm, fp, finfo = p.full_bracket(dirichlet)
    out["reference_full"] = {"E_minus": fm, "E_plus": fp, "elements": int(mesh.ne), **finfo}
    brackets = [(rlo, rup), (fm, fp)]
    hh = ROOT / "results" / f"ex1_junctions_2d_{case}.json"
    if hh.exists():
        h = json.loads(hh.read_text())["reference_skeleton"]
        out["reference_hyperhdg"] = h
        brackets.append((h["E_minus"], h["E_plus"]))
    lo_ref, up_ref = max(b[0] for b in brackets), min(b[1] for b in brackets)
    out["reference"] = [lo_ref, up_ref]
    out["references_consistent"] = bool(lo_ref <= up_ref)
    out["kirchhoff"] = net.kirchhoff()
    for a in A_LIST:
        lo, up, info = skeleton_bounds(net, a, network_patch_data(net, a, K, K, MAXH, LEVELS))
        row = {"a": a, "E_minus": lo, "E_plus": up, "rel_gap": (up - lo) / up,
               "eta_min": (up - lo) / (up - lo_ref),
               "eta_max": (up - lo) / (up - up_ref) if up > up_ref else float("inf"),
               "encloses_reference": bool(lo <= up_ref and up >= lo_ref),
               "div_correction": info["div_correction"]}
        out["rows"].append(row)
        print(f"FE {case} a={a}: rel gap {row['rel_gap']:.3e}, eta in [{row['eta_min']:.3f}, "
              f"{row['eta_max']:.3f}], encloses {row['encloses_reference']}", flush=True)
    out["seconds"] = time.time() - t0
    (ROOT / "results" / f"fe1_junctions_2d_{case}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    for case in sys.argv[1:] or list(CASES):
        run(case)
