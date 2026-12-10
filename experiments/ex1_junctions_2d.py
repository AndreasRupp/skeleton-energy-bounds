"""Experiment 1: 2D junctions -- guaranteed bounds, efficiency, exponential decay in a/w.

Networks: one junction (L, T or X type, core = member width w = 1) with members of length 10
(centre to Dirichlet face). Patch problems: LDG-H (HyperHDG), degree k, geometrically graded box
meshes, admissible reconstructions (fields.py). Reference bracket: the same skeleton bounds with
arm length 4 (independent: different patches), and a full-domain bracket (whole network as one
patch, degree 6) as a second, completely independent check.

Output: results/ex1_junctions_2d.json
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from networks import Network, network_mesh, skeleton_bounds  # noqa: E402
from patch import Patch  # noqa: E402
from patchlib import network_patch_data  # noqa: E402

ELL = 10.0
CASES = {
    "L": [("E", 1.0), ("N", 0.0)],
    "T": [("W", 1.0), ("E", 0.0), ("N", 0.0)],
    "X": [("W", 1.0), ("E", 0.0), ("N", 0.5), ("S", 0.0)],
}
VEC = {"E": (1, 0), "W": (-1, 0), "N": (0, 1), "S": (0, -1)}
A_LIST = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
A_REF = 4.0
K, H, LAYERS = 8, 0.25, 6


def make_net(case):
    net = Network(2)
    j = net.add_junction([0.0, 0.0])
    for arm, val in CASES[case]:
        p = ELL * np.array(VEC[arm], float)
        net.add_member(("junction", j), ("dirichlet", val, p))
    return net


def run(case):
    net = make_net(case)
    out = {"case": case, "k": K, "h": H, "layers": LAYERS, "ell": ELL, "rows": []}
    t0 = time.time()
    ref_lo, ref_up, _ = skeleton_bounds(net, A_REF, network_patch_data(net, A_REF, K, H, LAYERS))
    out["reference_skeleton"] = {"a": A_REF, "E_minus": ref_lo, "E_plus": ref_up}
    mesh, dirichlet = network_mesh(net, h=0.125, layers=6)
    fm, fp, fh, finfo = Patch(mesh, [], 6, f"ex1_full_{case}", dirichlet=dirichlet).full_bracket()
    out["reference_full"] = {"E_minus": fm, "E_plus": fp, "E_hdg": fh, "n_el": int(mesh.n_el),
                             "checks": finfo}
    lo_ref, up_ref = max(ref_lo, fm), min(ref_up, fp)
    out["kirchhoff"] = net.kirchhoff()
    for a in A_LIST:
        pdat = network_patch_data(net, a, K, H, LAYERS)
        lo, up, info = skeleton_bounds(net, a, pdat)
        row = {"a": a, "E_minus": lo, "E_plus": up, "rel_gap": (up - lo) / up,
               # efficiency index with the reference interval [lo_ref, up_ref]
               "eta_min": (up - lo) / (up - lo_ref), "eta_max": (up - lo) / (up - up_ref)
               if up > up_ref else float("inf"),
               "encloses_reference": bool(lo <= up_ref and up >= lo_ref),
               "div_correction": info["div_correction"]}
        out["rows"].append(row)
        print(f"{case} a={a}: rel gap {row['rel_gap']:.3e}, eta in [{row['eta_min']:.3f}, "
              f"{row['eta_max']:.3f}], encloses {row['encloses_reference']}", flush=True)
    out["seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    cases = sys.argv[1:] or list(CASES)
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    for case in cases:
        data = run(case)
        (res / f"ex1_junctions_2d_{case}.json").write_text(json.dumps(data, indent=1))
