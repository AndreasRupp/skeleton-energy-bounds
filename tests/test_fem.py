"""Conforming FE backend (NGSolve): exactness on straight bars, enclosure for a T-junction."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import fem  # noqa: E402
from networks import Network, skeleton_bounds  # noqa: E402


def bar(dim, k, m):
    p = fem.axis_patch(dim, ["W", "E"], 1.0, k, m, maxh=0.5)  # straight patch of length 3
    J = p.upper()
    C, div = p.lower()
    eJ = np.abs(J - np.array([[1, -1], [-1, 1]]) / 3.0).max()
    eC = abs(C[0, 0] - 3.0)
    print(f"bar d={dim} k={k} m={m}: |J-J_ex| {eJ:.1e} |C-C_ex| {eC:.1e} div_l1 {div.max():.1e}")
    return max(eJ, eC, div.max())


def tjunction(k, m, a=1.0, maxh=0.25, levels=4):
    net = Network(2)
    j = net.add_junction([0.0, 0.0])
    net.add_member(("dirichlet", 1.0, [-10.0, 0.0]), ("junction", j))
    net.add_member(("junction", j), ("dirichlet", 0.0, [10.0, 0.0]))
    net.add_member(("junction", j), ("dirichlet", 0.0, [0.0, 10.0]))
    ports = net.port_list(0)
    p = fem.axis_patch(2, ports, a, k, m, maxh=maxh, levels=levels)
    J = p.upper()
    C, div = p.lower()
    lo, up, info = skeleton_bounds(net, a, [(ports, J, C, div)])
    ref = (0.067542189385, 0.067542189392)  # HyperHDG reference (results/ex1_junctions_2d_T.json)
    ok = lo <= ref[1] and up >= ref[0]
    print(f"T k={k} m={m} a={a}: [{lo:.12f}, {up:.12f}] rel gap {(up-lo)/up:.3e} encloses "
          f"HyperHDG reference: {ok}; elements {p.n_elements}")
    return ok


if __name__ == "__main__":
    worst = max(bar(d, k, m) for d, k, m in [(2, 1, 0), (2, 2, 2), (3, 1, 1), (3, 2, 2)])
    ok = all(tjunction(k, k) for k in (1, 2, 3))
    print("worst", worst, "enclosure", ok)
    sys.exit(0 if worst < 1e-9 and ok else 1)
