"""Experiment 2: discrete bounds on uniform patch meshes -- robustness in h and k.

T-junction network of Experiment 1, arm length a = w. Patch meshes are uniform (no grading),
mesh size h in {1, 1/2, 1/4, 1/8} (in units of w), LDG-H degree k in {1, ..., 4}. For each pair
the discrete bounds E_h^-, E_h^+ are guaranteed; the efficiency index
eta_h = (E_h^+ - E_h^-) / (E_h^+ - E) is computed with the reference interval of Experiment 1
(skeleton bounds with a = 4w, k = 8, graded meshes).

Output: results/ex2_discrete_2d.json
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "results").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from ex1_junctions_2d import A_REF, H, K, LAYERS, make_net  # noqa: E402
from networks import skeleton_bounds  # noqa: E402
from patchlib import network_patch_data  # noqa: E402

A = 1.0
H_LIST = [1.0, 0.5, 0.25, 0.125]
K_LIST = [1, 2, 3, 4]

if __name__ == "__main__":
    net = make_net("T")
    t0 = time.time()
    ref_lo, ref_up, _ = skeleton_bounds(net, A_REF, network_patch_data(net, A_REF, K, H, LAYERS))
    out = {"case": "T", "a": A, "reference": [ref_lo, ref_up], "rows": []}
    for k in K_LIST:
        for h in H_LIST:
            lo, up, info = skeleton_bounds(net, A, network_patch_data(net, A, k, h, layers=0))
            row = {"k": k, "h": h, "E_minus": lo, "E_plus": up, "rel_gap": (up - lo) / up,
                   "upper_error": (up - 0.5 * (ref_lo + ref_up)) / up,
                   "lower_error": (0.5 * (ref_lo + ref_up) - lo) / up,
                   "eta_min": (up - lo) / (up - ref_lo), "eta_max": (up - lo) / (up - ref_up),
                   "encloses_reference": bool(lo <= ref_up and up >= ref_lo)}
            out["rows"].append(row)
            print(f"k={k} h={h}: rel gap {row['rel_gap']:.3e}, eta in [{row['eta_min']:.3f}, "
                  f"{row['eta_max']:.3f}], encloses {row['encloses_reference']}", flush=True)
    out["seconds"] = time.time() - t0
    (ROOT / "results" / "ex2_discrete_2d.json").write_text(json.dumps(out, indent=1))
