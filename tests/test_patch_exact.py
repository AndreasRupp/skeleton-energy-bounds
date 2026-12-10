"""Straight bar: the network fields are exact, so J, C and the bracket are exact.

Bar [0, ell] x [0, 1]^(d-1) with interfaces at both ends: J = (1/ell) [[1,-1],[-1,1]], C = ell.
Full-domain bracket with u = 1 at x = 0 and u = 0 at x = ell: E = 1/ell.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from hhdg import BoxMesh  # noqa: E402
from patch import Patch  # noqa: E402


def run(d, k):
    ell = 2.5
    bps = [np.linspace(0, ell, 6), np.array([0.0, 0.3, 1.0]), np.array([0.0, 0.6, 1.0])][:d]
    mesh = BoxMesh(bps, lambda c: np.ones(len(c), dtype=bool))
    b = np.where(mesh.face_boundary & (mesh.face_dir == 0))[0]
    left = b[np.isclose(mesh.face_center[b, 0], 0.0)]
    right = b[np.isclose(mesh.face_center[b, 0], ell)]
    p = Patch(mesh, [left, right], k, f"bar_d{d}_k{k}", dirichlet=[(left, 1.0), (right, 0.0)])
    J, J_hdg = p.upper()
    C, info = p.lower()
    Em, Ep, Eh, info2 = p.full_bracket()
    errJ = np.abs(J - np.array([[1, -1], [-1, 1]]) / ell).max()
    errC = abs(C[0, 0] - ell)
    errE = max(abs(Em - 1 / ell), abs(Ep - 1 / ell))
    print(f"d={d} k={k}: |J-J_ex| {errJ:.1e} |C-C_ex| {errC:.1e} |E+-E|,|E--E| {errE:.1e} "
          f"div {info['div']:.1e} jump {info['jump']:.1e} bc {info['bc']:.1e} | full: {info2}")
    return max(errJ, errC, errE, info["div"], info["jump"], info["bc"])


if __name__ == "__main__":
    worst = max(run(d, k) for d, k in [(2, 1), (2, 3), (3, 1), (3, 2)])
    print("worst", worst)
    sys.exit(0 if worst < 1e-9 else 1)
