"""T-junction: admissibility checks and enclosure of an independent full-domain bracket."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from networks import Network, junction_patch, network_mesh, skeleton_bounds  # noqa: E402
from patch import Patch  # noqa: E402


def tnet(ell=10.0):
    net = Network(2)
    j = net.add_junction([0.0, 0.0])
    net.add_member(("dirichlet", 1.0, [-ell, 0.0]), ("junction", j))
    net.add_member(("junction", j), ("dirichlet", 0.0, [ell, 0.0]))
    net.add_member(("junction", j), ("dirichlet", 0.0, [0.0, ell]))
    return net


if __name__ == "__main__":
    k, h = 3, 0.25
    net = tnet()
    t0 = time.time()
    mesh, dirichlet = network_mesh(net, h=h, layers=6)
    ref = Patch(mesh, [], k, "tjunction_full", dirichlet=dirichlet)
    Em, Ep, Eh, info = ref.full_bracket()
    print(f"full domain: {mesh.n_el} boxes, E in [{Em:.12f}, {Ep:.12f}], width {(Ep-Em)/Ep:.2e},"
          f" HDG {Eh:.12f}, checks {info}, {time.time()-t0:.1f}s")
    EK = net.kirchhoff()
    print(f"Kirchhoff {EK:.12f}, rel. error {(EK-0.5*(Em+Ep))/Ep:.3e}")
    for a in [0.5, 1.0, 2.0]:
        ports = net.port_list(0)
        p = junction_patch(2, ports, a, k, h, layers=6)
        J, Jh = p.upper()
        C, inf = p.lower()
        lo, up, inf2 = skeleton_bounds(net, a, [(ports, J, C)])
        ok = lo <= Em + 1e-12 and up >= Ep - 1e-12
        print(f"a={a}: E- {lo:.12f} E+ {up:.12f} rel gap {(up-lo)/up:.3e} encloses ref: {ok}; "
              f"patch checks {inf}, balance {inf2['balance']:.1e}")
