"""2D stream-function patches: exactness on a straight bar, enclosure for the T-junction."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import fem  # noqa: E402
from networks import Network, skeleton_bounds  # noqa: E402

REF_T = (0.067542189385, 0.067542189392)  # HyperHDG reference (results/ex1_junctions_2d_T.json)


def tnet():
    net = Network(2)
    j = net.add_junction([0.0, 0.0])
    net.add_member(("dirichlet", 1.0, [-10.0, 0.0]), ("junction", j))
    net.add_member(("junction", j), ("dirichlet", 0.0, [10.0, 0.0]))
    net.add_member(("junction", j), ("dirichlet", 0.0, [0.0, 10.0]))
    return net


if __name__ == "__main__":
    worst = 0.0
    for k, m in [(1, 0), (2, 2), (3, 3)]:
        p = fem.axis_patch_2d(["E", "W"], 1.0, k, m, maxh=0.5)   # straight, length 3
        J = p.upper(); C, _ = p.lower()
        e = max(np.abs(J - np.array([[1, -1], [-1, 1]]) / 3).max(), abs(C[0, 0] - 3))
        worst = max(worst, e)
        print(f"bar k={k} m={m}: error {e:.1e}")
    net = tnet()
    ports = net.port_list(0)
    ok = True
    for k in (1, 2, 3, 4):
        p = fem.axis_patch_2d(ports, 1.0, k, k, maxh=0.25, levels=8)
        J = p.upper(); C, div = p.lower()
        lo, up, _ = skeleton_bounds(net, 1.0, [(ports, J, C, div)])
        enc = lo <= REF_T[1] and up >= REF_T[0]
        ok &= enc
        print(f"T k=m={k}: [{lo:.12f}, {up:.12f}] rel gap {(up-lo)/up:.3e} encloses {enc}")
    sys.exit(0 if worst < 1e-10 and ok else 1)
