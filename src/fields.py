"""Admissible fields from LDG-H solutions on box meshes.

Lower bounds need fluxes in H(div) with zero divergence and prescribed normal components;
upper bounds need H^1 potentials with prescribed constant traces. LDG-H gives neither directly.

Flux.  The LDG-H numerical flux  qhat.n = q_h.n + tau (u_h - lambda)  is single-valued on
interior faces (the condensed equations) and equals the Neumann data on boundary faces. On each
box K we take sigma in the tensorial Raviart-Thomas space RT_[k](K) (component i of degree k+1 in
x_i and k in the other variables) with
  - normal components  sigma.n = qhat.n  on the faces of K,
  - interior moments   (sigma_i, p)_K = (q_h,i, p)_K  for p of degree k-1 in x_i, k in the others.
Then sigma is in H(div), and div sigma (in Q_k) vanishes: for w in Q_k,
(div sigma, w) = <qhat.n, w> - (q_h, grad w) = (f, w) = 0 by the local LDG-H equation. In the
orthonormal Legendre basis these conditions decouple: the coefficients of degree < k in x_i are
those of q_h,i, the two remaining ones follow from the two face values.

Potential.  The LDG-H potential u_h is averaged at the Gauss-Lobatto nodes shared by neighbouring
boxes (Oswald interpolation), and nodes on faces with prescribed constant traces get the
prescribed value. The result is a continuous Q_k function with exactly these traces.

Both reconstructions are linear in the data, so Gram matrices of reconstructed basis fields give
the patch matrices of admissible subspaces.
"""

import numpy as np

from hhdg import gauss_legendre_01, gauss_lobatto_01, legendre, legendre_derivative

TAU = 1.0  # LDG-H stabilisation used in hhdg_driver.cxx


def _tensor(coef, d, k):
    """(..., (k+1)^d) -> (..., k+1, ..., k+1), first coordinate fastest in the flat index."""
    shape = coef.shape[:-1] + (k + 1,) * d
    # flat index i0 + (k+1) i1 + ... : reshape in C order gives axes (i_{d-1}, ..., i0)
    t = coef.reshape(coef.shape[:-1] + (k + 1,) * d)
    axes = list(range(coef.ndim - 1)) + [coef.ndim - 1 + d - 1 - j for j in range(d)]
    return np.transpose(t, axes).reshape(shape)


def _flat(t, d):
    """Inverse of _tensor for the last d axes (first coordinate fastest)."""
    lead = t.ndim - d
    axes = list(range(lead)) + [lead + d - 1 - j for j in range(d)]
    tt = np.transpose(t, axes)
    return tt.reshape(t.shape[:lead] + (-1,))


# --------------------------------------------------------------------------------------------
# Fluxes
# --------------------------------------------------------------------------------------------
def numerical_flux(sysm, traces, coef):
    """Legendre coefficients of qhat.n (outward) on all faces of all elements.

    Returns (n_rhs, n_el, 2d, (k+1)^(d-1)).
    """
    d, k, mesh = sysm.d, sysm.k, sysm.mesh
    n_rhs = coef.shape[0]
    Lend = legendre(k, np.array([0.0, 1.0]))  # (k+1, 2)
    out = np.empty((n_rhs, mesh.n_el, 2 * d, (k + 1) ** (d - 1)))
    for i in range(d):
        qi = _tensor(coef[:, :, i, :], d, k)  # (rhs, el, k+1,...)
        u = _tensor(coef[:, :, d, :], d, k)
        qi = np.moveaxis(qi, 2 + i, 2)  # direction i first among the d axes
        u = np.moveaxis(u, 2 + i, 2)
        for s in (0, 1):
            qf = np.tensordot(Lend[:, s], qi, axes=([0], [2]))  # (rhs, el, others...)
            uf = np.tensordot(Lend[:, s], u, axes=([0], [2]))
            qf = _flat(qf, d - 1) if d > 1 else qf[..., None]
            uf = _flat(uf, d - 1) if d > 1 else uf[..., None]
            faces = mesh.faces[:, 2 * i + s]
            lam = traces[:, sysm.face_dofs[faces]]  # (rhs, el, ndpn)
            sign = 1.0 if s == 1 else -1.0
            out[:, :, 2 * i + s, :] = sign * qf + TAU * (uf - lam)
    return out


def rt_reconstruction(sysm, traces, coef):
    """Coefficients of the RT_[k] reconstruction: list over directions i of arrays
    (n_rhs, n_el, k+2, (k+1)^(d-1)) [degree in x_i, flat index of the other variables]."""
    d, k = sysm.d, sysm.k
    qn = numerical_flux(sysm, traces, coef)
    L01 = legendre(k + 1, np.array([0.0, 1.0]))  # (k+2, 2)
    A = np.array([[L01[k, 0], L01[k + 1, 0]], [L01[k, 1], L01[k + 1, 1]]])
    Ainv = np.linalg.inv(A)
    sigma = []
    for i in range(d):
        qi = np.moveaxis(_tensor(coef[:, :, i, :], d, k), 2 + i, 2)  # (rhs, el, k+1, others)
        # Legendre coefficients of degree 0..k-1 in x_i (others flattened, first fastest)
        lead = np.stack([_flat(qi[:, :, a], d - 1) for a in range(k)], axis=2)
        alpha = -qn[:, :, 2 * i, :]   # sigma_i at x_i = 0 (outward normal -e_i)
        beta = qn[:, :, 2 * i + 1, :]  # sigma_i at x_i = 1
        rest0 = alpha - np.einsum("a,reab->reb", L01[:k, 0], lead)
        rest1 = beta - np.einsum("a,reab->reb", L01[:k, 1], lead)
        ck = Ainv[0, 0] * rest0 + Ainv[0, 1] * rest1
        ck1 = Ainv[1, 0] * rest0 + Ainv[1, 1] * rest1
        s = np.concatenate([lead, ck[:, :, None, :], ck1[:, :, None, :]], axis=2)
        sigma.append(s)
    return sigma


def flux_gram(sysm, sigma, scale=1.0):
    """Gram matrix (sigma_r, sigma_s)_{L^2} of reconstructed fluxes (orthonormal bases)."""
    vol = sysm.mesh.volume
    G = 0.0
    for s in sigma:
        flat = s.reshape(s.shape[0], s.shape[1], -1)
        G = G + np.einsum("reb,e,teb->rt", flat, vol, flat)
    return G * scale


def sigma_component_tensor(sigma_i, i, d, k):
    """(rhs, el, k+2, others_flat) -> (rhs, el, m_0, ..., m_{d-1}) in natural axis order."""
    t = sigma_i.reshape(sigma_i.shape[:3] + (-1,))
    t = _tensor(t, d - 1, k)  # (rhs, el, k+2, o_1, ..., o_{d-1}), others increasing
    return np.moveaxis(t, 2, 2 + i)


def flux_checks(sysm, sigma):
    """Max |div sigma| times the largest element size, and max jump of sigma.n across faces."""
    d, k, mesh = sysm.d, sysm.k, sysm.mesh
    x, _ = gauss_legendre_01(k + 2)
    h = mesh.hi - mesh.lo
    div = 0.0
    for i in range(d):
        t = sigma_component_tensor(sigma[i], i, d, k)
        for j in range(d):
            M = legendre_derivative(k + 1, x) if j == i else legendre(k, x)
            t = np.tensordot(t, M, axes=([2], [0]))  # quadrature axes appended in order
        div = div + t / h[None, :, i].reshape((1, -1) + (1,) * d)
    div_max = np.abs(div).max() * h.max()
    L01 = legendre(k + 1, np.array([0.0, 1.0]))
    jump = 0.0
    for i in range(d):
        v0 = np.tensordot(L01[:, 0], sigma[i], axes=([0], [2]))  # (rhs, el, others_flat)
        v1 = np.tensordot(L01[:, 1], sigma[i], axes=([0], [2]))
        inner = np.where((~mesh.face_boundary) & (mesh.face_dir == i))[0]
        e0, e1 = mesh.face_owner[inner, 0], mesh.face_owner[inner, 1]
        left_is_e0 = mesh.faces[e0, 2 * i + 1] == inner
        a = np.where(left_is_e0[None, :, None], v1[:, e0], v1[:, e1])
        b = np.where(left_is_e0[None, :, None], v0[:, e1], v0[:, e0])
        if len(inner):
            jump = max(jump, np.abs(a - b).max())
    return div_max, jump


def boundary_normal_coefficients(sysm, sigma, face_ids):
    """Legendre coefficients of the outward sigma.n on the given boundary faces:
    (n_rhs, n_faces, (k+1)^(d-1))."""
    mesh, k = sysm.mesh, sysm.k
    L01 = legendre(k + 1, np.array([0.0, 1.0]))
    out = np.empty((sigma[0].shape[0], len(face_ids), (k + 1) ** (sysm.d - 1)))
    for n, f in enumerate(face_ids):
        e = mesh.face_owner[f, 0]
        loc = list(mesh.faces[e]).index(f)
        i, s = loc // 2, loc % 2
        val = np.tensordot(L01[:, s], sigma[i][:, e], axes=([0], [1]))
        out[:, n] = val if s == 1 else -val
    return out


# --------------------------------------------------------------------------------------------
# Potentials
# --------------------------------------------------------------------------------------------
class ConformingSpace:
    """Continuous Q_k functions on the Gauss-Lobatto nodes of a box mesh."""

    def __init__(self, mesh, k):
        self.mesh, self.k, self.d = mesh, k, mesh.d
        d = self.d
        self.gll = gauss_lobatto_01(k + 1)
        grids = np.meshgrid(*[self.gll] * d, indexing="ij")
        ref = np.stack([g.ravel(order="F") for g in grids], axis=1)  # first coordinate fastest
        self.ref_nodes = ref
        phys = mesh.lo[:, None, :] + ref[None, :, :] * (mesh.hi - mesh.lo)[:, None, :]
        key = np.round(phys.reshape(-1, d) * 2 ** 30).astype(np.int64)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        self.node_of = inv.reshape(mesh.n_el, -1)
        self.n_nodes = len(uniq)
        self.count = np.bincount(self.node_of.ravel(), minlength=self.n_nodes)
        # evaluation of Legendre (k) at GLL nodes, Lagrange derivatives at Gauss points
        self.V = legendre(k, self.gll)  # (k+1 modes, k+1 nodes)
        xg, wg = gauss_legendre_01(k + 2)
        self.xg, self.wg = xg, wg
        # Lagrange basis on GLL nodes evaluated at Gauss points: solve with Legendre Vandermonde
        Vg = legendre(k, xg)  # (modes, nq)
        dVg = legendre_derivative(k, xg)
        Vinv = np.linalg.inv(self.V)  # nodal -> modal: modal = Vinv^T? see below
        # nodal values n_p = sum_a m_a L_a(x_p)  =>  n = V^T m  =>  m = V^{-T} n
        self.lag = (Vg.T @ np.linalg.inv(self.V.T))      # (nq, nodes)
        self.dlag = (dVg.T @ np.linalg.inv(self.V.T))    # (nq, nodes)

    def nodal_from_legendre(self, coef_u):
        """Values at element GLL nodes of Legendre coefficient arrays (..., n_el, (k+1)^d)."""
        d, k = self.d, self.k
        t = _tensor(coef_u, d, k)
        lead = t.ndim - d
        for j in range(d):
            # contract axis lead (current first coordinate) with V; result appended at end
            t = np.tensordot(t, self.V, axes=([lead], [0]))
        return _flat(t, d)

    def average(self, elem_vals):
        """Oswald average: (n_rhs, n_el, n_loc_nodes) -> global nodal values (n_rhs, n_nodes)."""
        n_rhs = elem_vals.shape[0]
        g = np.zeros((n_rhs, self.n_nodes))
        for r in range(n_rhs):
            np.add.at(g[r], self.node_of.ravel(), elem_vals[r].ravel())
        return g / self.count[None, :]

    def face_nodes(self, face_ids):
        """Global node ids on the given faces."""
        mesh, d = self.mesh, self.d
        nodes = []
        for f in face_ids:
            e = mesh.face_owner[f, 0]
            loc = list(mesh.faces[e]).index(f)
            i, s = loc // 2, loc % 2
            on = np.isclose(self.ref_nodes[:, i], float(s))
            nodes.append(self.node_of[e, on])
        return np.unique(np.concatenate(nodes)) if nodes else np.zeros(0, dtype=np.int64)

    def gradients(self, g):
        """Gradients at tensor Gauss points: (n_rhs, n_el, nq^d, d) for global nodal values g."""
        d, k = self.d, self.k
        ev = g[:, self.node_of]  # (rhs, el, nodes_loc)
        t = _tensor(ev, d, k)
        lead = t.ndim - d
        h = self.mesh.hi - self.mesh.lo
        grads = []
        for i in range(d):
            tt = t
            for j in range(d):
                M = self.dlag if j == i else self.lag  # (nq, nodes)
                tt = np.tensordot(tt, M.T, axes=([lead], [0]))
            grads.append(_flat(tt, d) / h[None, :, i, None])
        return np.stack(grads, axis=-1)

    def gram(self, g):
        """Gram matrix (grad v_r, grad v_s) for global nodal values g (n_rhs, n_nodes)."""
        d = self.d
        G = self.gradients(g)
        w = self.wg
        W = w
        for _ in range(d - 1):
            W = np.multiply.outer(W, w)
        W = W.ravel(order="F")
        vol = self.mesh.volume
        return np.einsum("repi,e,p,tepi->rt", G, vol, W, G)


# --------------------------------------------------------------------------------------------
# Exact equilibration of reconstructed fluxes
# --------------------------------------------------------------------------------------------
def _rt_maps(d, k):
    """Reference maps of one RT_[k] component (direction i, others flattened).

    c (k+2, nb) = A x + B f with x (k, nb) the interior coefficients and f = (alpha, beta) (2, nb)
    the values at x_i = 0, 1; T_i maps c to the Legendre coefficients (natural flat index) of
    d/dxi_i of the component.
    """
    nb = (k + 1) ** (d - 1)
    L01 = legendre(k + 1, np.array([0.0, 1.0]))  # (k+2, 2)
    Ainv = np.linalg.inv(np.array([[L01[k, 0], L01[k + 1, 0]], [L01[k, 1], L01[k + 1, 1]]]))
    # top coefficients: [c_k, c_{k+1}] = Ainv @ ([alpha, beta] - L01[:k].T @ x)
    xq, wq = gauss_legendre_01(k + 3)
    dL = legendre_derivative(k + 1, xq)  # (k+2, nq)
    Lq = legendre(k, xq)                 # (k+1, nq)
    Dm = (Lq * wq) @ dL.T                # (k+1, k+2): d/dt L_a in the basis L_0..L_k
    # in one transverse mode: c = Px x + Pf f (x: k, f: 2)
    Px = np.zeros((k + 2, k))
    Px[:k, :k] = np.eye(k)
    Px[k:, :] = -Ainv @ L01[:k].T
    Pf = np.zeros((k + 2, 2))
    Pf[k:, :] = Ainv
    return Dm @ Px, Dm @ Pf  # (k+1, k), (k+1, 2): derivative coefficients per transverse mode


def _derivative_to_natural(i, d, k, v):
    """v (..., k+1 [dir i], nb [others flat]) -> (..., (k+1)^d) natural flat index."""
    t = _tensor(v, d - 1, k)  # (..., k+1, o_1, ..., o_{d-1})
    lead = v.ndim - 2
    t = np.moveaxis(t, lead, lead + i)
    return _flat(t, d)


def equilibrate(sysm, sigma, prescribed, free_boundary=()):
    """Make reconstructed RT_[k] fluxes exactly admissible.

    prescribed: dict face id -> outward normal flux coefficients (n_rhs, nb) on boundary faces
    (Neumann data, zero on lateral walls); free_boundary: boundary faces without condition
    (Dirichlet faces). Interior faces get the average of both sides, element balances are
    restored by a minimal correction of the constant face modes on interior and free faces,
    and the interior coefficients are corrected (minimal change) so that div sigma = 0.
    """
    d, k, mesh = sysm.d, sysm.k, sysm.mesh
    n_rhs = sigma[0].shape[0]
    nb = (k + 1) ** (d - 1)
    L01 = legendre(k + 1, np.array([0.0, 1.0]))
    h = mesh.hi - mesh.lo
    # face values (sigma_i component, i = face direction) per face, from the owners
    fval = np.zeros((n_rhs, mesh.n_faces, nb))
    cnt = np.zeros(mesh.n_faces)
    for i in range(d):
        for s in (0, 1):
            v = np.tensordot(L01[:, s], sigma[i], axes=([0], [2]))  # (rhs, el, nb)
            faces = mesh.faces[:, 2 * i + s]
            np.add.at(fval, (slice(None), faces), v)
            np.add.at(cnt, faces, 1.0)
    fval /= cnt[None, :, None]
    bnd = np.where(mesh.face_boundary)[0]
    out_sign = np.zeros(mesh.n_faces)  # sigma_i = out_sign * (sigma.n) on boundary faces
    for f in bnd:
        e = mesh.face_owner[f, 0]
        loc = int(np.where(mesh.faces[e] == f)[0][0])
        out_sign[f] = 1.0 if loc % 2 == 1 else -1.0
    for f, val in prescribed.items():
        fval[:, f, :] = out_sign[f] * np.asarray(val)
    # element balance defects and minimal correction of constant modes
    adjustable = np.where((~mesh.face_boundary) | np.isin(np.arange(mesh.n_faces),
                                                          np.asarray(free_boundary, int)))[0]
    pos = -np.ones(mesh.n_faces, dtype=np.int64)
    pos[adjustable] = np.arange(len(adjustable))
    area = mesh.face_area
    rows, cols, vals = [], [], []
    defect = np.zeros((n_rhs, mesh.n_el))
    for i in range(d):
        for s in (0, 1):
            faces = mesh.faces[:, 2 * i + s]
            sgn = 1.0 if s == 1 else -1.0
            defect += sgn * area[faces][None, :] * fval[:, faces, 0]
            sel = pos[faces] >= 0
            rows.append(np.where(sel)[0]); cols.append(pos[faces][sel])
            vals.append(sgn * area[faces][sel])
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    B = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(mesh.n_el, len(adjustable))).tocsr()
    W = sp.diags(1.0 / area[adjustable])
    Lap = (B @ W @ B.T).tocsc()
    # graph Laplacian; singular (constants) if no free boundary faces: pin one element
    singular = len(free_boundary) == 0
    keep = np.arange(1, mesh.n_el) if singular else np.arange(mesh.n_el)
    lu = spla.splu(Lap[keep][:, keep], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                   options=dict(SymmetricMode=True))
    for r in range(n_rhs):
        phi = np.zeros(mesh.n_el)
        phi[keep] = lu.solve(-defect[r, keep])
        delta = W @ (B.T @ phi)
        fval[r, adjustable, 0] += delta
    # rebuild sigma with these face values and divergence-free interior coefficients
    Mx, Mf = _rt_maps(d, k)
    new_sigma = []
    xs, fs = [], []
    for i in range(d):
        alpha = fval[:, mesh.faces[:, 2 * i], :]       # (rhs, el, nb) sigma_i at xi_i = 0
        beta = fval[:, mesh.faces[:, 2 * i + 1], :]
        x0 = sigma[i][:, :, :k, :].copy()              # (rhs, el, k, nb)
        xs.append(x0)
        fs.append(np.stack([alpha, beta], axis=2))     # (rhs, el, 2, nb)
    # div coefficients: sum_i (1/h_i) natural( Mx x_i + Mf f_i )
    nx = d * k * nb
    nd = (k + 1) ** d
    # matrix of x -> div for unit h (per direction), natural index
    Gx = []
    for i in range(d):
        G = np.zeros((nd, k, nb))
        for a in range(k):
            for b in range(nb):
                v = np.zeros((k + 1, nb))
                v[:, b] = Mx[:, a]
                G[:, a, b] = _derivative_to_natural(i, d, k, v)
        Gx.append(G.reshape(nd, k * nb))
    M = np.concatenate([Gx[i][None, :, :] / h[:, i, None, None] for i in range(d)], axis=2)
    Mp = np.linalg.pinv(M, rcond=1e-12)  # (el, nx, nd)
    for r in range(n_rhs):
        div0 = np.zeros((mesh.n_el, nd))
        xvec = np.concatenate([xs[i][r].reshape(mesh.n_el, -1) for i in range(d)], axis=1)
        for i in range(d):
            fd = np.einsum("ka,eab->ekb", Mf, fs[i][r])  # (el, k+1, nb)
            div0 += _derivative_to_natural(i, d, k, fd) / h[:, i, None]
            xi = xs[i][r]
            dx = np.einsum("ka,eab->ekb", Mx, xi)
            div0 += _derivative_to_natural(i, d, k, dx) / h[:, i, None]
        corr = -np.einsum("exn,en->ex", Mp, div0)
        xvec = xvec + corr
        for i in range(d):
            xs[i][r] = xvec[:, i * k * nb:(i + 1) * k * nb].reshape(mesh.n_el, k, nb)
    Px = np.zeros((k + 2, k)); Px[:k, :k] = np.eye(k)
    L01k = legendre(k + 1, np.array([0.0, 1.0]))
    Ai = np.linalg.inv(np.array([[L01k[k, 0], L01k[k + 1, 0]], [L01k[k, 1], L01k[k + 1, 1]]]))
    Px[k:, :] = -Ai @ L01k[:k].T
    Pf = np.zeros((k + 2, 2)); Pf[k:, :] = Ai
    for i in range(d):
        c = np.einsum("ca,reab->recb", Px, xs[i]) + np.einsum("ca,reab->recb", Pf, fs[i])
        new_sigma.append(c)
    return new_sigma


def divergence_coefficients(sysm, sigma):
    """Legendre coefficients (natural flat index) of div sigma: (n_rhs, n_el, (k+1)^d)."""
    d, k, mesh = sysm.d, sysm.k, sysm.mesh
    xq, wq = gauss_legendre_01(k + 3)
    Dm = (legendre(k, xq) * wq) @ legendre_derivative(k + 1, xq).T  # (k+1, k+2)
    h = mesh.hi - mesh.lo
    div = 0.0
    for i in range(d):
        dv = np.einsum("ka,reab->rekb", Dm, sigma[i])
        div = div + _derivative_to_natural(i, d, k, dv) / h[None, :, i, None]
    return div


def divergence_l1_bound(sysm, sigma):
    """Upper bound of ||div sigma||_{L^1} per right-hand side: sum_K |K| ||coef_K||_2."""
    div = divergence_coefficients(sysm, sigma)
    return np.einsum("e,re->r", sysm.mesh.volume, np.sqrt((div ** 2).sum(axis=2)))


def postprocess_potential(sysm, coef):
    """Local LDG-H post-processing: u* in Q_{k+1}(K) with (grad u*, grad w) = -(q_h, grad w)
    for all w in Q_{k+1}(K) and mean(u*) = mean(u_h). Returns Legendre coefficients
    (n_rhs, n_el, (k+2)^d). Solved by fast diagonalisation of the tensorial stiffness."""
    d, k, mesh = sysm.d, sysm.k, sysm.mesh
    n = k + 2
    xq, wq = gauss_legendre_01(k + 3)
    Lk = legendre(k, xq)
    dLn = legendre_derivative(k + 1, xq)
    S1 = (dLn * wq) @ dLn.T          # (n, n) 1D stiffness in the orthonormal basis
    G1 = (Lk * wq) @ dLn.T           # (k+1, n): int L_a L_b'
    lam1, V = np.linalg.eigh(S1)
    h = mesh.hi - mesh.lo
    n_rhs = coef.shape[0]
    out = np.zeros((n_rhs, mesh.n_el) + (n,) * d)
    for r in range(n_rhs):
        rhs = 0.0
        for i in range(d):
            q = _tensor(coef[r, :, i, :], d, k)  # (el, k+1, ..., k+1)
            # zero-extend the other directions to degree k+1, apply G1 in direction i
            pad = [(0, 0)] + [(0, 0) if j == i else (0, 1) for j in range(d)]
            q = np.pad(q, pad)
            q = np.moveaxis(q, 1 + i, -1)
            q = q @ G1                       # (el, ..., n) in direction i
            q = np.moveaxis(q, -1, 1 + i)
            rhs = rhs - q / h[:, i].reshape((-1,) + (1,) * d)
        # stiffness: sum_i h_i^-2 S1 (direction i); transform with V^T along every axis
        t = rhs
        for j in range(d):
            t = np.moveaxis(np.moveaxis(t, 1 + j, -1) @ V, -1, 1 + j)
        ev = 0.0
        for i in range(d):
            shape = [1] * d
            shape[i] = n
            ev = ev + lam1.reshape(shape)[None] / (h[:, i] ** 2).reshape((-1,) + (1,) * d)
        zero = np.abs(ev) < 1e-12 * np.abs(ev).max()
        t = np.where(zero, 0.0, t / np.where(zero, 1.0, ev))
        for j in range(d):
            t = np.moveaxis(np.moveaxis(t, 1 + j, -1) @ V.T, -1, 1 + j)
        # mean value: coefficient (0,...,0) equals the mean of u_h
        t[(slice(None),) + (0,) * d] = coef[r, :, d, 0]
        out[r] = t
    return _flat(out, d)
