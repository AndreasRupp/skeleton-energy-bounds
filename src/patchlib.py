"""Cached patch matrices (J, C, div_l1) of junction patches, computed with HyperHDG."""

import json
import time
from pathlib import Path

import numpy as np

from networks import junction_patch

CACHE = Path(__file__).resolve().parent.parent / "results" / "patch_cache"


def patch_matrices(d, arms, a, k, h, core=1.0, layers=6, sigma=0.2, verbose=False):
    """Return dict with J (m x m), C ((m-1) x (m-1)), div_l1 (m-1), checks, mesh size."""
    CACHE.mkdir(parents=True, exist_ok=True)
    arms = list(arms)
    key = f"d{d}_{''.join(arms)}_a{a:g}_c{core:g}_k{k}_h{h:g}_L{layers}_s{sigma:g}"
    f = CACHE / f"{key}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        return {"J": z["J"], "C": z["C"], "div_l1": z["div_l1"],
                "info": json.loads(str(z["info"]))}
    t0 = time.time()
    p = junction_patch(d, arms, a, k, h, core=core, sigma=sigma, layers=layers, name=key)
    J, J_hdg = p.upper()
    if len(arms) > 1:
        C, info = p.lower()
        div_l1 = p.div_l1
    else:
        C, info, div_l1 = np.zeros((0, 0)), {}, np.zeros(0)
    info.update({"n_el": int(p.mesh.n_el), "n_dofs": int(p.sys.n_dofs),
                 "seconds": time.time() - t0, "min_box": float((p.mesh.hi - p.mesh.lo).min())})
    np.savez(f, J=J, C=C, div_l1=div_l1, J_hdg=J_hdg, info=json.dumps(info))
    for ext in (".geo", ".coo"):
        g = p.sys.workdir / f"{key}{ext}"
        if g.exists():
            g.unlink()
    if verbose:
        print(f"  patch {key}: {info}", flush=True)
    return {"J": J, "C": C, "div_l1": div_l1, "info": info}


def network_patch_data(net, a, k, h, layers=6, verbose=False):
    """patch_data list for skeleton_bounds (one entry per junction, cached by type)."""
    data = []
    for j, jn in enumerate(net.junctions):
        ports = net.port_list(j)
        pm = patch_matrices(net.d, ports, a, k, h, core=jn["core"], layers=layers,
                            verbose=verbose)
        data.append((ports, pm["J"], pm["C"], pm["div_l1"]))
    return data
