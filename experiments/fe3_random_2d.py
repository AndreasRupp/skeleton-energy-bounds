"""FE3: random planar networks with arbitrary angles,
conforming patch problems with P_2 potentials and divergence-free RT_2 fluxes (k = m = 2, covered
by Theorem 3.3).

Networks (src/random_networks.py): eps = 0.04 (window W = 8, 14, 22, 30, i.e.
70 to 908 junctions), eps = 0.02 and 0.01 (W = 14, 22); load cases X and Y. Arm length a = eps.
Reference: the same skeleton bounds with a = 3 eps and k = m = 4 on finer meshes.
Baselines: Kirchhoff graph model, and the Kirchhoff model with a junction length correction fitted
exactly on a regular honeycomb (valence 3, 120 degrees) and transferred to the random networks.

Usage: fe3_random_2d.py [n_procs]       Output: results/fe3_random_2d.json
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "results").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

import random_networks as R  # noqa: E402

A, K, MAXH, LEVELS = 1.0, 2, 1 / 3, 6
A_REF, K_REF, LEVELS_REF = 3.0, 4, 16
RUNS = {0.04: [(8, 11), (14, 12), (22, 13), (30, 14)], 0.02: [(14, 12), (22, 13)],
        0.01: [(14, 12), (22, 13)]}


def evaluate(net, pool, label):
    t0 = time.time()
    pat = R.compute_patches(net, A, K, MAXH, LEVELS, pool)
    ref = R.compute_patches(net, A_REF, K_REF, MAXH, LEVELS_REF, pool)
    out = {"info": R.describe(net), "dofs": pat["dofs"], "dofs_ref": ref["dofs"], "cases": {}}
    for case in "XY":
        r = R.bounds_with_correction(net, pat, case)
        rr = R.bounds_with_correction(net, ref, case)
        lo, up, rlo, rup = r["E_minus"], r["E_plus"], rr["E_minus"], rr["E_plus"]
        ek = R.kirchhoff(net, case)
        out["cases"][case] = {
            "E_minus": lo, "E_plus": up, "ref": [rlo, rup], "rel_width": (up - lo) / up,
            "ref_rel_width": (rup - rlo) / rup, "inside": bool(lo <= rlo and rup <= up),
            "eta": [(up - lo) / (up - rlo), (up - lo) / (up - rup)],
            "kirchhoff_rel_error": abs(ek - 0.5 * (rlo + rup)) / up,
            "div_correction": r["div_correction"], "balance_defect": r["balance_defect"],
            "eta_junction_share_top10": float(np.sort(r["eta_j"])[::-1][:max(1, len(r["eta_j"]) // 10)].sum()
                                              / r["eta_sum"]),
        }
        c = out["cases"][case]
        print(f"[{label} {case}] width {c['rel_width']:.2e}, ref width {c['ref_rel_width']:.1e}, "
              f"inside {c['inside']}, eta in [{c['eta'][0]:.3f}, {c['eta'][1]:.3f}], Kirchhoff "
              f"{c['kirchhoff_rel_error']:.2e} ({c['kirchhoff_rel_error'] / c['rel_width']:.0f}x)",
              flush=True)
    out["seconds"] = time.time() - t0
    return out, pat, ref


if __name__ == "__main__":
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    res = {"a": A, "k": K, "m": K, "maxh_rel": MAXH, "levels": LEVELS, "a_ref": A_REF,
           "k_ref": K_REF, "levels_ref": LEVELS_REF, "networks": {}}
    f = ROOT / "results" / "fe3_random_2d.json"
    with Pool(procs) as pool:
        for eps, sizes in RUNS.items():
            P, E = R.honeycomb_graph(10)
            hc = R.build_network(P, E, 10, eps)
            out, _, ref = evaluate(hc, pool, f"honeycomb eps={eps}")
            rr = R.bounds_with_correction(hc, ref, "X")
            mid = 0.5 * (rr["E_minus"] + rr["E_plus"])
            delta = brentq(lambda dl: R.kirchhoff(hc, "X", dl) - mid, -5, 5)
            out["delta"] = delta
            res["networks"][f"honeycomb_eps{eps}"] = out
            print(f"honeycomb eps={eps}: fitted junction length correction {delta:.4f} eps", flush=True)
            for W, seed in sizes:
                P, E = R.random_graph(W, seed)
                net = R.build_network(P, E, W, eps)
                out, _, ref = evaluate(net, pool, f"random W={W} eps={eps}")
                for case in "XY":
                    c = out["cases"][case]
                    ekc = R.kirchhoff(net, case, delta)
                    c["calibrated_rel_error"] = abs(ekc - 0.5 * sum(c["ref"])) / c["E_plus"]
                    c["calibrated_over_width"] = c["calibrated_rel_error"] / c["rel_width"]
                res["networks"][f"random_W{W}_eps{eps}"] = out
                f.write_text(json.dumps(res, indent=1))
    f.write_text(json.dumps(res, indent=1))
