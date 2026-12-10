"""Experiment 3: random Manhattan networks -- efficiency independent of size, slenderness,
junction type and core size.

Junctions on an n x n grid (n up to 32, i.e. 1024 junctions) with random column and row
spacings (slenderness range), members between grid neighbours, 25% of the interior members removed at random (the network stays
connected), terminal members to Dirichlet faces on the left (u = 1) and right (u = 0). Junction
types: dead end, straight, corner, T, cross. Core sizes: all equal to w, or random in
{w, 2w, 3w}. Arm length a = w; reference: skeleton bounds with a = 3w (k = 6, graded meshes),
whose width is far below the gap at a = w. Also reported: the relative error of the Kirchhoff
graph model (nodes at junction centres).

Output: results/ex3_manhattan_2d.json
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "results").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from networks import Network, skeleton_bounds  # noqa: E402
from patchlib import network_patch_data  # noqa: E402

A, A_REF = 1.0, 3.0
K, H, LAYERS = 6, 0.25, 6


def connected(n_nodes, edges):
    parent = list(range(n_nodes))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in edges:
        parent[find(i)] = find(j)
    return len({find(i) for i in range(n_nodes)}) == 1


def manhattan(n, spacing, cores, remove=0.25, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.concatenate([[0.0], np.cumsum(rng.uniform(*spacing, size=n - 1))])
    ys = np.concatenate([[0.0], np.cumsum(rng.uniform(*spacing, size=n - 1))])
    net = Network(2)
    idx = {}
    for i in range(n):
        for j in range(n):
            idx[i, j] = net.add_junction([xs[i], ys[j]], core=float(rng.choice(cores)))
    cand = [((i, j), (i + 1, j)) for i in range(n - 1) for j in range(n)] + \
           [((i, j), (i, j + 1)) for i in range(n) for j in range(n - 1)]
    order = rng.permutation(len(cand))
    keep = set(range(len(cand)))
    target = int(remove * len(cand))
    removed = 0
    for c in order:
        if removed >= target:
            break
        trial = keep - {c}
        edges = [(idx[cand[t][0]], idx[cand[t][1]]) for t in trial]
        if connected(n * n, edges):
            keep = trial
            removed += 1
    for c in sorted(keep):
        net.add_member(("junction", idx[cand[c][0]]), ("junction", idx[cand[c][1]]))
    for j in range(n):
        ln = rng.uniform(*spacing)
        net.add_member(("dirichlet", 1.0, [xs[0] - ln, ys[j]]), ("junction", idx[0, j]))
        net.add_member(("junction", idx[n - 1, j]), ("dirichlet", 0.0, [xs[-1] + ln, ys[j]]))
    return net


def evaluate(net):
    lo, up, info = skeleton_bounds(net, A, network_patch_data(net, A, K, H, LAYERS))
    rlo, rup, _ = skeleton_bounds(net, A_REF, network_patch_data(net, A_REF, K, H, LAYERS))
    ek = net.kirchhoff()
    mid = 0.5 * (rlo + rup)
    types = {}
    for j in range(len(net.junctions)):
        key = "".join(net.port_list(j))
        types[key] = types.get(key, 0) + 1
    return {"E_minus": lo, "E_plus": up, "ref": [rlo, rup], "rel_gap": (up - lo) / up,
            "ref_rel_width": (rup - rlo) / rup,
            "eta_min": (up - lo) / (up - rlo), "eta_max": (up - lo) / (up - rup),
            "encloses_reference": bool(lo <= rup and up >= rlo),
            "kirchhoff_rel_error": (ek - mid) / mid,
            "n_junctions": len(net.junctions), "n_members": len(net.members),
            "junction_types": types, "div_correction": info["div_correction"]}


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    configs = []
    for n in [2, 4, 8, 16, 32]:
        for cores, label in [((1.0,), "core w"), ((1.0, 2.0, 3.0), "core w-3w")]:
            configs.append((n, (12.0, 24.0), cores, label))
    for spacing in [(24.0, 48.0), (48.0, 96.0)]:
        configs.append((8, spacing, (1.0,), "core w"))
    for n, spacing, cores, label in configs:
        for seed in range(3):
            net = manhattan(n, spacing, cores, seed=seed)
            r = evaluate(net)
            r.update({"n": n, "spacing": spacing, "cores": label, "seed": seed})
            rows.append(r)
            print(f"n={n} spacing={spacing} {label} seed={seed}: J={r['n_junctions']} "
                  f"gap {r['rel_gap']:.3e} eta [{r['eta_min']:.3f},{r['eta_max']:.3f}] "
                  f"ref width {r['ref_rel_width']:.1e} Kirchhoff {r['kirchhoff_rel_error']:.2e} "
                  f"encloses {r['encloses_reference']}", flush=True)
            (ROOT / "results" / "ex3_manhattan_2d.json").write_text(
                json.dumps({"a": A, "a_ref": A_REF, "k": K, "h": H, "rows": rows,
                            "seconds": time.time() - t0}, indent=1))
