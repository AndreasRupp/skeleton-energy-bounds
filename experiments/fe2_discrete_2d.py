"""FE2: robustness of the discrete bounds E_h^+, E_h^- of Section 2.4 (Theorem 3.3).

T-junction of Experiment 1 with a = w; quasi-uniform netgen meshes (no local refinement) with
maxh = w/2, w/4, w/8, w/16; conforming P_k potentials and divergence-free RT_m fluxes for
m = k = 1..4 (covered by Theorem 3.3) and m = k - 1 (not covered). Efficiency index
eta_h = (E_h^+ - E_h^-) / (E_h^+ - E) with the reference intervals of Experiment 1 and FE1.

Output: results/fe2_discrete_2d.json
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "results").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from ex1_junctions_2d import make_net  # noqa: E402
from fem_patchlib import network_patch_data  # noqa: E402
from networks import skeleton_bounds  # noqa: E402

A = 1.0
H_LIST = [0.5, 0.25, 0.125, 0.0625]
PAIRS = [(1, 1), (2, 2), (3, 3), (4, 4), (1, 0), (2, 1), (3, 2)]

if __name__ == "__main__":
    net = make_net("T")
    refs = [json.loads((ROOT / "results" / "ex1_junctions_2d_T.json").read_text())
            ["reference_skeleton"]]
    f1 = ROOT / "results" / "fe1_junctions_2d_T.json"
    if f1.exists():
        refs.append(dict(zip(("E_minus", "E_plus"), json.loads(f1.read_text())["reference"])))
    ref = [max(r["E_minus"] for r in refs), min(r["E_plus"] for r in refs)]
    t0 = time.time()
    rows = []
    for k, m in PAIRS:
        for h in H_LIST:
            lo, up, info = skeleton_bounds(net, A, network_patch_data(net, A, k, m, h, levels=0))
            row = {"k": k, "m": m, "h": h, "E_minus": lo, "E_plus": up, "rel_gap": (up - lo) / up,
                   "eta_min": (up - lo) / (up - ref[0]), "eta_max": (up - lo) / (up - ref[1]),
                   "upper_rel_error": (up - 0.5 * sum(ref)) / up,
                   "lower_rel_error": (0.5 * sum(ref) - lo) / up,
                   "encloses_reference": bool(lo <= ref[1] and up >= ref[0])}
            rows.append(row)
            print(f"k={k} m={m} h={h}: rel gap {row['rel_gap']:.3e}, eta in [{row['eta_min']:.3f}, "
                  f"{row['eta_max']:.3f}], encloses {row['encloses_reference']}", flush=True)
            (ROOT / "results" / "fe2_discrete_2d.json").write_text(json.dumps(
                {"case": "T", "a": A, "reference": ref, "rows": rows,
                 "seconds": time.time() - t0}, indent=1))
