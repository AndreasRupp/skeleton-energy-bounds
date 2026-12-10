"""Experiment 4: 3D junctions of square members (side w) -- bounds, efficiency, decay.

Junctions: corner (three orthogonal members), planar T, and the six-member cross, each with
members of length 8w (centre to Dirichlet face). Patch problems: LDG-H degree 3 on graded box
meshes. For the square cross-section of side w the first positive Neumann eigenvalue is
(pi/w)^2, so Theorem 3.4 predicts the decay exp(-2 pi a / w). Reference: skeleton bounds with
a = 2.5w; for the corner also a full-domain bracket (degree 2) as an independent check.

Usage: ex4_junctions_3d.py [case ...]   (cases: corner, T, X6; default all)
Output: results/ex4_junctions_3d_<case>.json
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "results").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from networks import Network, network_mesh, skeleton_bounds  # noqa: E402
from patch import Patch  # noqa: E402
from patchlib import network_patch_data  # noqa: E402

ELL = 8.0
CASES = {
    "corner": [("E", 1.0), ("N", 0.0), ("U", 0.0)],
    "T": [("W", 1.0), ("E", 0.0), ("N", 0.0)],
    "X6": [("W", 1.0), ("E", 0.0), ("N", 0.5), ("S", 0.0), ("U", 0.25), ("D", 0.0)],
}
VEC = {"E": (1, 0, 0), "W": (-1, 0, 0), "N": (0, 1, 0), "S": (0, -1, 0),
       "U": (0, 0, 1), "D": (0, 0, -1)}
A_LIST = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
A_REF = 2.5
K, H, LAYERS = 3, 0.25, 2


def make_net(case):
    net = Network(3)
    j = net.add_junction([0.0, 0.0, 0.0])
    for arm, val in CASES[case]:
        net.add_member(("junction", j), ("dirichlet", val, ELL * np.array(VEC[arm], float)))
    return net


def run(case):
    net = make_net(case)
    t0 = time.time()
    out = {"case": case, "k": K, "h": H, "layers": LAYERS, "ell": ELL, "rows": []}
    rlo, rup, _ = skeleton_bounds(net, A_REF,
                                  network_patch_data(net, A_REF, K, H, LAYERS, verbose=True))
    out["reference_skeleton"] = {"a": A_REF, "E_minus": rlo, "E_plus": rup}
    lo_ref, up_ref = rlo, rup
    if case == "corner":
        mesh, dirichlet = network_mesh(net, h=0.5, layers=2)
        fm, fp, fh, finfo = Patch(mesh, [], 2, f"ex4_full_{case}",
                                  dirichlet=dirichlet).full_bracket()
        out["reference_full"] = {"E_minus": fm, "E_plus": fp, "E_hdg": fh,
                                 "n_el": int(mesh.n_el), "checks": finfo}
        print(f"full-domain bracket [{fm:.10f}, {fp:.10f}], skeleton ref [{rlo:.10f}, "
              f"{rup:.10f}]", flush=True)
        lo_ref, up_ref = max(rlo, fm), min(rup, fp)
    out["kirchhoff"] = net.kirchhoff()
    for a in A_LIST:
        lo, up, info = skeleton_bounds(net, a, network_patch_data(net, a, K, H, LAYERS,
                                                                  verbose=True))
        row = {"a": a, "E_minus": lo, "E_plus": up, "rel_gap": (up - lo) / up,
               "eta_min": (up - lo) / (up - lo_ref),
               "eta_max": (up - lo) / (up - up_ref) if up > up_ref else float("inf"),
               "encloses_reference": bool(lo <= up_ref and up >= lo_ref),
               "div_correction": info["div_correction"]}
        out["rows"].append(row)
        print(f"{case} a={a}: rel gap {row['rel_gap']:.3e}, eta in [{row['eta_min']:.3f}, "
              f"{row['eta_max']:.3f}], encloses {row['encloses_reference']}", flush=True)
        (ROOT / "results" / f"ex4_junctions_3d_{case}.json").write_text(json.dumps(out, indent=1))
    out["seconds"] = time.time() - t0
    (ROOT / "results" / f"ex4_junctions_3d_{case}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    for case in sys.argv[1:] or list(CASES):
        run(case)
