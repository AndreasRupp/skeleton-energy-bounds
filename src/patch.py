"""Patch matrices and full-domain brackets from HyperHDG solutions.

Patch (junction core plus arms) with interfaces Gamma_1..Gamma_m:
  - upper: basis potentials phi_r with trace 1 on Gamma_r, 0 on the other interfaces, zero
    Neumann data elsewhere (LDG-H), made conforming with exact interface traces (fields.py);
    J_r s = (grad phi_r, grad phi_s);
  - lower: basis fluxes for the balanced totals b_r = e_r - e_m (r < m): outward flux density
    +1/|Gamma_r| on Gamma_r, -1/|Gamma_m| on Gamma_m, zero elsewhere (LDG-H with these Neumann
    data), reconstructed in H(div) with zero divergence; C_rs = (sigma_r, sigma_s).
The quadratic forms lambda^T J lambda and a^T C a (a = first m-1 outward totals of a balanced
vector) are energies of admissible fields, so the skeleton problems over them give guaranteed
bounds (Theorem 3.1 of the manuscript).
"""

import numpy as np
import scipy.sparse.linalg as spla

import fields
from hhdg import HDGSystem


def _splu(A):
    """Sparse LU with a symmetric fill-reducing ordering (the matrices are symmetric)."""
    return spla.splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                     options=dict(SymmetricMode=True))


class Patch:
    def __init__(self, mesh, interfaces, k, name, dirichlet=None):
        """interfaces: list of arrays of boundary face ids; dirichlet: list of (faces, value)."""
        self.mesh, self.k, self.name = mesh, k, name
        self.interfaces = [np.asarray(f, dtype=np.int64) for f in interfaces]
        self.dirichlet = dirichlet or []
        self.sys = HDGSystem(mesh, k, name)
        self.space = fields.ConformingSpace(mesh, k + 1)  # post-processed potentials
        self.area = [mesh.face_area[f].sum() for f in self.interfaces]

    # ----------------------------------------------------------------------------------------
    def _dofs(self, faces):
        return self.sys.face_dofs[faces].ravel()

    def upper(self):
        """J (m x m) of conforming basis potentials, and the LDG-H energies for comparison."""
        s, m = self.sys, len(self.interfaces)
        all_if = np.concatenate(self.interfaces)
        D = np.unique(self._dofs(all_if))
        F = np.setdiff1d(np.arange(s.n_dofs), D)
        lam = np.zeros((m, s.n_dofs))
        for r, faces in enumerate(self.interfaces):
            lam[r, s.face_dofs[faces, 0]] = 1.0
        lu = _splu(s.K[F][:, F].tocsc())
        KFD = s.K[F][:, D]
        for r in range(m):
            lam[r, F] = lu.solve(-(KFD @ lam[r, D]))
        coef = s.local_solutions(lam)
        nodal = self.space.nodal_from_legendre(fields.postprocess_potential(s, coef))
        g = self.space.average(nodal)
        for r, faces in enumerate(self.interfaces):
            nodes = self.space.face_nodes(faces)
            g[:, nodes] = 0.0
            g[r, nodes] = 1.0
        J = self.space.gram(g)
        J_hdg = lam @ (s.K @ lam.T)
        return 0.5 * (J + J.T), 0.5 * (J_hdg + J_hdg.T)

    def lower(self, check=True):
        """C ((m-1) x (m-1)) of H(div) basis fluxes for b_r = e_r - e_m, and diagnostics."""
        s, m = self.sys, len(self.interfaces)
        rhs = np.zeros((m - 1, s.n_dofs))
        last = self.interfaces[-1]
        for r in range(m - 1):
            for faces, g in ((self.interfaces[r], 1.0 / self.area[r]),
                             (last, -1.0 / self.area[-1])):
                # K lambda = moments of du/dn = -sigma.n
                rhs[r, s.face_dofs[faces, 0]] = -g * self.mesh.face_area[faces]
        pin = s.face_dofs[0, 0]
        F = np.setdiff1d(np.arange(s.n_dofs), [pin])
        lu = _splu(s.K[F][:, F].tocsc())
        lam = np.zeros((m - 1, s.n_dofs))
        for r in range(m - 1):
            lam[r, F] = lu.solve(rhs[r, F])
        coef = s.local_solutions(lam)
        sigma = fields.rt_reconstruction(s, lam, coef)
        # exact admissibility: prescribed normal fluxes on all boundary faces
        nb = s.ndpn
        data = {f: np.zeros((m - 1, nb)) for f in np.where(self.mesh.face_boundary)[0]}
        for r in range(m - 1):
            for faces, g in ((self.interfaces[r], 1.0 / self.area[r]),
                             (last, -1.0 / self.area[-1])):
                for f in faces:
                    data[f][r, 0] = g
        sigma = fields.equilibrate(s, sigma, data)
        C = fields.flux_gram(s, sigma)
        info = {}
        if check:
            div, jump = fields.flux_checks(s, sigma)
            bnd = np.where(self.mesh.face_boundary)[0]
            bn = fields.boundary_normal_coefficients(s, sigma, bnd)
            expect = np.zeros_like(bn)
            pos = {f: n for n, f in enumerate(bnd)}
            for r in range(m - 1):
                for faces, g in ((self.interfaces[r], 1.0 / self.area[r]),
                                 (last, -1.0 / self.area[-1])):
                    expect[r, [pos[f] for f in faces], 0] = g
            info = {"div": float(div), "jump": float(jump),
                    "bc": float(np.abs(bn - expect).max() * max(self.area))}
        # ||div sigma_r||_{L^1} (rounding level); enters a rigorous correction of E^-
        self.div_l1 = fields.divergence_l1_bound(s, sigma)
        info["div_l1"] = float(self.div_l1.max())
        return 0.5 * (C + C.T), info

    # ----------------------------------------------------------------------------------------
    def full_bracket(self):
        """Two-sided bounds for the energy of the Dirichlet problem on the whole mesh.

        Dirichlet faces carry constant values, all other boundary faces zero Neumann data.
        Returns (E_minus, E_plus, E_hdg, info).
        """
        s = self.sys
        D = np.unique(np.concatenate([self._dofs(f) for f, _ in self.dirichlet]))
        F = np.setdiff1d(np.arange(s.n_dofs), D)
        lam = np.zeros(s.n_dofs)
        for faces, val in self.dirichlet:
            lam[s.face_dofs[faces, 0]] = val
        lam[F] = _splu(s.K[F][:, F].tocsc()).solve(-(s.K[F][:, D] @ lam[D]))
        lam = lam[None, :]
        coef = s.local_solutions(lam)
        # upper bound: conforming potential with exact Dirichlet traces
        nodal = self.space.nodal_from_legendre(fields.postprocess_potential(s, coef))
        g = self.space.average(nodal)
        for faces, val in self.dirichlet:
            g[:, self.space.face_nodes(faces)] = val
        E_plus = float(self.space.gram(g)[0, 0])
        # lower bound: reconstructed flux (approximates -grad u)
        sigma = fields.rt_reconstruction(s, lam, coef)
        dir_faces = np.concatenate([f for f, _ in self.dirichlet])
        neu_faces = np.setdiff1d(np.where(self.mesh.face_boundary)[0], dir_faces)
        data = {f: np.zeros((1, s.ndpn)) for f in neu_faces}
        sigma = fields.equilibrate(s, sigma, data, free_boundary=dir_faces)
        norm2 = float(fields.flux_gram(s, sigma)[0, 0])
        bnd_term = 0.0
        for faces, val in self.dirichlet:
            bn = fields.boundary_normal_coefficients(s, sigma, faces)  # outward sigma.n
            bnd_term += val * float((bn[0, :, 0] * self.mesh.face_area[faces]).sum())
        # div sigma = r at rounding level: E >= E^-(sigma) - 2 ||r||_{L^1} max|g| (max. principle)
        div_l1 = float(fields.divergence_l1_bound(s, sigma)[0])
        gmax = max(abs(v) for _, v in self.dirichlet)
        E_minus = -2.0 * bnd_term - norm2 - 2.0 * div_l1 * gmax
        E_hdg = float(lam[0] @ (s.K @ lam[0]))
        div, jump = fields.flux_checks(s, sigma)
        neu = np.setdiff1d(np.where(self.mesh.face_boundary)[0],
                           np.concatenate([f for f, _ in self.dirichlet]))
        bn = fields.boundary_normal_coefficients(s, sigma, neu) if len(neu) else np.zeros(1)
        info = {"div": float(div), "jump": float(jump), "neumann": float(np.abs(bn).max()),
                "div_l1": div_l1}
        return E_minus, E_plus, E_hdg, info
