"""Cached conforming patch matrices (J, C, div_l1) of axis-aligned junction patches."""

import json
import time
from pathlib import Path

import numpy as np

import fem

CACHE = Path(__file__).resolve().parent.parent / "results" / "fem_cache"


def patch_matrices(dim, arms, a, k, m, maxh, levels=0, core=1.0, verbose=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    arms = list(arms)
    key = f"fem_d{dim}_{''.join(arms)}_a{a:g}_c{core:g}_k{k}_m{m}_h{maxh:g}_L{levels}"
    f = CACHE / f"{key}.npz"
    if f.exists():
        z = np.load(f)
        return {"J": z["J"], "C": z["C"], "div_l1": z["div_l1"],
                "info": json.loads(str(z["info"]))}
    t0 = time.time()
    if dim == 2:  # stream-function form of the divergence-free RT_m fields (exact, SPD)
        p = fem.axis_patch_2d(arms, a, k, m, maxh, core=core, levels=levels)
    else:         # mixed RT_m x P_m^disc on tetrahedra
        p = fem.axis_patch(dim, arms, a, k, m, maxh, core=core, levels=levels)
    J = p.upper()
    if len(arms) > 1:
        # 2D: stream functions; 3D: hybridized mixed RT_m (same field as the mixed method)
        C, div_l1 = p.lower() if dim == 2 else p.lower_hybrid()
        ndl = p.ndof_lower
    else:
        C, div_l1, ndl = np.zeros((0, 0)), np.zeros(0), 0
    info = {"elements": int(p.n_elements), "ndof_H1": int(p.ndof_upper), "ndof_mixed": int(ndl),
            "seconds": time.time() - t0, "div_l1": float(div_l1.max()) if len(div_l1) else 0.0}
    np.savez(f, J=J, C=C, div_l1=div_l1, info=json.dumps(info))
    if verbose:
        print(f"  patch {key}: {info}", flush=True)
    return {"J": J, "C": C, "div_l1": div_l1, "info": info}


def network_patch_data(net, a, k, m, maxh, levels=0, verbose=False):
    data = []
    for j, jn in enumerate(net.junctions):
        ports = net.port_list(j)
        pm = patch_matrices(net.d, ports, a, k, m, maxh, levels, core=jn["core"], verbose=verbose)
        data.append((ports, pm["J"], pm["C"], pm["div_l1"]))
    return data


def tensor_patch_matrices(dim, arms, a, k, m, h, layers=2, core=1.0, verbose=False):
    """Patch matrices on tensor-product graded simplicial (Kuhn) meshes (fem.tensor_patch)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    arms = list(arms)
    key = f"femkuhn_d{dim}_{''.join(arms)}_a{a:g}_c{core:g}_k{k}_m{m}_h{h:g}_L{layers}"
    f = CACHE / f"{key}.npz"
    if f.exists():
        z = np.load(f)
        return {"J": z["J"], "C": z["C"], "div_l1": z["div_l1"],
                "info": json.loads(str(z["info"]))}
    t0 = time.time()
    p = fem.tensor_patch(dim, arms, a, k, m, h, layers=layers, core=core)
    J = p.upper()
    C, div_l1 = p.lower_hybrid() if dim == 3 else p.lower()
    info = {"elements": int(p.n_elements), "ndof_H1": int(p.ndof_upper),
            "ndof_dual": int(p.ndof_lower), "seconds": time.time() - t0,
            "div_l1": float(div_l1.max()) if len(div_l1) else 0.0}
    np.savez(f, J=J, C=C, div_l1=div_l1, info=json.dumps(info))
    if verbose:
        print(f"  patch {key}: {info}", flush=True)
    return {"J": J, "C": C, "div_l1": div_l1, "info": info}


def tensor_network_patch_data(net, a, k, m, h, layers=2, verbose=False):
    data = []
    for j, jn in enumerate(net.junctions):
        ports = net.port_list(j)
        pm = tensor_patch_matrices(net.d, ports, a, k, m, h, layers, core=jn["core"],
                                   verbose=verbose)
        data.append((ports, pm["J"], pm["C"], pm["div_l1"]))
    return data
