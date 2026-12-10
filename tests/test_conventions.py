"""Check HyperHDG's conventions on a linear solution, which LDG-H reproduces exactly.

u = 1 + 2x - 3y (2D) or u = 1 + 2x - 3y + 0.5z (3D) on a box domain cut into boxes of different
sizes; Dirichlet traces on all boundary faces, interior traces from the condensed system.
Checks: face trace coefficients, bulk coefficients of u and of the flux q = -grad u, and the sign
of the condensed residual on boundary faces: K lambda gives the moments of the outward
derivative du/dn = -q.n, so K is positive semidefinite.
"""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from hhdg import BoxMesh, HDGSystem  # noqa: E402

GRAD = np.array([2.0, -3.0, 0.5])
S3 = 1.0 / (2.0 * np.sqrt(3.0))


def u_exact(x):
    return 1.0 + x @ GRAD[: x.shape[-1]]


def face_coeffs(mesh, k):
    """Coefficients of u on every face in the face Legendre basis (linear: only 0 and 1)."""
    d = mesh.d
    n = (k + 1) ** (d - 1)
    c = np.zeros((mesh.n_faces, n))
    c[:, 0] = u_exact(mesh.face_center)
    for f in range(mesh.n_faces):
        e = mesh.face_owner[f, 0]
        others = [j for j in range(d) if j != mesh.face_dir[f]]
        for pos, j in enumerate(others):
            c[f, (k + 1) ** pos] = GRAD[j] * (mesh.hi[e, j] - mesh.lo[e, j]) * S3
    return c


def run(d, k):
    bps = [np.array([0.0, 0.3, 1.0, 1.6, 2.0]), np.array([0.0, 0.4, 1.0]),
           np.array([0.0, 0.25, 0.7])][:d]
    mesh = BoxMesh(bps, lambda c: np.ones(len(c), dtype=bool))
    sysm = HDGSystem(mesh, k, f"conv_d{d}_k{k}")
    exact = face_coeffs(mesh, k)
    lam_exact = np.zeros(sysm.n_dofs)
    lam_exact[sysm.face_dofs.ravel()] = exact.ravel()
    bnd = np.unique(sysm.face_dofs[mesh.face_boundary].ravel())
    free = np.setdiff1d(np.arange(sysm.n_dofs), bnd)
    lam = np.zeros(sysm.n_dofs)
    lam[bnd] = lam_exact[bnd]
    rhs = -sysm.K[free][:, bnd] @ lam[bnd]
    lam[free] = spla.spsolve(sysm.K[free][:, free].tocsc(), rhs)
    err_trace = np.abs(lam - lam_exact).max()

    coef = sysm.local_solutions(lam)[0]  # (n_el, d+1, (k+1)^d)
    h = mesh.hi - mesh.lo
    centre = 0.5 * (mesh.hi + mesh.lo)
    expect = np.zeros_like(coef)
    expect[:, d, 0] = u_exact(centre)
    for j in range(d):
        expect[:, d, (k + 1) ** j] = GRAD[j] * h[:, j] * S3
        expect[:, j, 0] = -GRAD[j]
    err_bulk = np.abs(coef - expect).max()

    res = sysm.K @ lam
    fb = np.where(mesh.face_boundary)[0]
    normal_sign = np.empty(len(fb))
    for n_, f in enumerate(fb):
        e = mesh.face_owner[f, 0]
        loc = list(mesh.faces[e]).index(f)
        normal_sign[n_] = 1.0 if loc % 2 == 1 else -1.0
    qn = -GRAD[mesh.face_dir[fb]] * normal_sign
    moments = res[sysm.face_dofs[fb, 0]]
    err_res = np.abs(moments + qn * mesh.face_area[fb]).max()
    print(f"d={d} k={k}: trace error {err_trace:.2e}, bulk error {err_bulk:.2e}, "
          f"boundary residual vs -|F| q.n {err_res:.2e}")
    return max(err_trace, err_bulk, err_res)


if __name__ == "__main__":
    worst = max(run(d, k) for d, k in [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2)])
    print("worst", worst)
    sys.exit(0 if worst < 1e-9 else 1)
