"""Conforming finite element backend (NGSolve): the discrete spaces of Section 2.4.

Patch omega_j (polygon / polyhedron, conforming simplicial mesh):
  V_{j,h} = continuous P_k (H1, order k), Q_{j,h} = divergence-free RT_m.
  J_j^+ : Gram matrix of the discrete harmonic liftings phi_r in V_{j,h} with trace 1 on Gamma_r,
          0 on the other interfaces (zero Neumann data elsewhere)            -> (2.12)
  C_j   : Gram matrix of the minimal-energy fields sigma_r in Q_{j,h} with uniform outward normal
          flux +1/|Gamma_r| on Gamma_r, -1/|Gamma_m| on Gamma_m, zero on the walls. They solve the
          mixed problem RT_m x P_m^disc, so div sigma_r = 0 holds elementwise (P_m = div RT_m).
The skeleton problems over these matrices give exactly E_h^+ and E_h^- of the manuscript.

All linear systems are solved with SciPy's SuperLU (single-threaded); NGSolve only assembles.
Divergence residuals of the computed fields (rounding level) are measured and enter the
rigorous correction of E^- in networks.skeleton_bounds.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import ngsolve as ng
from netgen import occ

ng.SetNumThreads(1)


def _scipy(mat, n):
    r, c, v = mat.COO()
    return sp.coo_matrix((np.asarray(v), (np.asarray(r, dtype=np.int64),
                                          np.asarray(c, dtype=np.int64))), shape=(n, n)).tocsr()


def _lu(A):
    """Sparse LU for symmetric positive definite matrices (symmetric ordering, no pivoting)."""
    return spla.splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                     options=dict(SymmetricMode=True))


def _lu_indefinite(A):
    """Sparse LU with partial pivoting for the (indefinite) mixed systems."""
    return spla.splu(A.tocsc(), permc_spec="COLAMD")


def _mask(bitarray, n):
    return np.array([bitarray[i] for i in range(n)], dtype=bool)


# --------------------------------------------------------------------------------------------
# meshes
# --------------------------------------------------------------------------------------------
def _dist_to_segments(P, segs):
    """Distance of points P (n, d) to a list of segments [(a, b)] (a == b: point)."""
    dmin = np.full(len(P), np.inf)
    for a, b in segs:
        a, b = np.asarray(a, float), np.asarray(b, float)
        ab = b - a
        L2 = float(ab @ ab)
        t = np.zeros(len(P)) if L2 == 0 else np.clip((P - a) @ ab / L2, 0.0, 1.0)
        dmin = np.minimum(dmin, np.linalg.norm(P - (a + t[:, None] * ab), axis=1))
    return dmin


def make_mesh(shape, dim, maxh, singular=(), levels=0, radius=None, factor=None):
    """Netgen mesh of an OCC shape, refined `levels` times by bisection (conforming) towards the
    singular points/segments: in every level exactly the elements whose distance from the
    singular set is below their diameter are marked. This gives geometrically graded meshes
    (a bounded number of new elements per level and singular point) that stay shape regular.
    (radius and factor are accepted for backward compatibility and ignored.)"""
    geo = occ.OCCGeometry(shape, dim=dim)
    mesh = ng.Mesh(geo.GenerateMesh(maxh=maxh))
    for lev in range(levels):
        pts = np.array([v.point for v in mesh.vertices])[:, :dim]
        dist = _dist_to_segments(pts, singular)
        for el in mesh.Elements(ng.VOL):
            vs = [v.nr for v in el.vertices]
            P = pts[vs]
            diam = max(np.linalg.norm(P[i] - P[j]) for i in range(len(vs))
                       for j in range(i + 1, len(vs)))
            mesh.SetRefinementFlag(el, bool(dist[vs].min() < diam))
        mesh.Refine()
    return mesh


# --------------------------------------------------------------------------------------------
# patches
# --------------------------------------------------------------------------------------------
class FEMPatch:
    """interfaces: list of (boundary name, outward unit normal (d,), area)."""

    def __init__(self, mesh, dim, interfaces, k, m):
        self.mesh, self.dim, self.k, self.m = mesh, dim, k, m
        self.interfaces = interfaces
        self.names = [nm for nm, _, _ in interfaces]
        self.volume = ng.Integrate(ng.CF(1.0), mesh)

    @property
    def n_elements(self):
        return self.mesh.ne

    def upper(self):
        """J (m x m) of the discrete harmonic liftings in continuous P_k."""
        V = ng.H1(self.mesh, order=self.k, dirichlet="|".join(self.names))
        u, v = V.TnT()
        a = ng.BilinearForm(ng.grad(u) * ng.grad(v) * ng.dx).Assemble()
        A = _scipy(a.mat, V.ndof)
        free = _mask(V.FreeDofs(), V.ndof)
        F, D = np.where(free)[0], np.where(~free)[0]
        U = np.zeros((V.ndof, len(self.names)))
        gfu = ng.GridFunction(V)
        for r, nm in enumerate(self.names):
            gfu.vec[:] = 0.0
            gfu.Set(1.0, definedon=self.mesh.Boundaries(nm))
            U[:, r] = gfu.vec.FV().NumPy()
            U[F, r] = 0.0
        lu = _lu(A[F][:, F])
        U[F] = lu.solve(-(A[F][:, D] @ U[D]))
        J = U.T @ (A @ U)
        self.ndof_upper = V.ndof
        return 0.5 * (J + J.T)

    def lower(self):
        """C ((m-1) x (m-1)) of minimal-energy divergence-free RT_m fields, and the bound
        ||div sigma_r||_{L1} <= |omega|^{1/2} ||div sigma_r||_{L2} (rounding level)."""
        mesh, d = self.mesh, self.dim
        S = ng.HDiv(mesh, order=self.m, RT=True, dirichlet=".*")
        Q = ng.L2(mesh, order=self.m)
        X = ng.FESpace([S, Q])
        (s, p), (t, q) = X.TnT()
        b = ng.BilinearForm(X)
        b += (s * t + ng.div(s) * q + ng.div(t) * p) * ng.dx
        b.Assemble()
        A = _scipy(b.mat, X.ndof)
        mass = ng.BilinearForm(S)
        ss, tt = S.TnT()
        mass += ss * tt * ng.dx
        mass.Assemble()
        M = _scipy(mass.mat, S.ndof)
        free = _mask(X.FreeDofs(), X.ndof)
        free[S.ndof] = False  # pin the constant pressure mode of one element (data balanced)
        F, D = np.where(free)[0], np.where(~free)[0]
        lu = _lu_indefinite(A[F][:, F])
        gf = ng.GridFunction(X)
        sig = gf.components[0]
        nI = len(self.interfaces)
        Sig = np.zeros((S.ndof, nI - 1))
        div_l1 = np.zeros(nI - 1)
        last_name, last_n, last_area = self.interfaces[-1]
        gtmp = ng.GridFunction(X)

        def boundary_data(name, vec):
            # separate GridFunction per boundary: Set does not keep values set elsewhere
            gtmp.vec[:] = 0.0
            gtmp.components[0].Set(ng.CF(tuple(vec)), definedon=mesh.Boundaries(name))
            return gtmp.vec.FV().NumPy().copy()

        x_last = boundary_data(last_name, -np.asarray(last_n, float) / last_area)
        for r in range(nI - 1):
            nm, nr, area = self.interfaces[r]
            x = boundary_data(nm, np.asarray(nr, float) / area) + x_last
            x[F] = 0.0
            rhs = -(A[F][:, D] @ x[D])
            x[F] = lu.solve(rhs)
            for _ in range(2):  # iterative refinement: divergence residual to rounding level
                x[F] += lu.solve(rhs - A[F][:, F] @ x[F])
            gf.vec.FV().NumPy()[:] = x
            Sig[:, r] = x[:S.ndof]
            div_l2 = np.sqrt(abs(ng.Integrate(ng.div(sig) ** 2, mesh)))
            div_l1[r] = np.sqrt(self.volume) * div_l2
        C = Sig.T @ (M @ Sig)
        self.ndof_lower = X.ndof
        self.div_l1 = div_l1
        return 0.5 * (C + C.T), div_l1

    def full_bracket(self, dirichlet):
        """Two-sided bounds for the Dirichlet problem on the whole mesh: dirichlet = list of
        (boundary name, value); all other boundaries carry zero Neumann data.
        E^+: Galerkin solution in continuous P_k. E^-: mixed RT_m x P_m solution (sigma = -grad u),
        E^-(sigma) = -2 sum_i g_i Phi_i - ||sigma||^2, corrected for the divergence residual."""
        mesh = self.mesh
        dnames = "|".join(nm for nm, _ in dirichlet)
        V = ng.H1(mesh, order=self.k, dirichlet=dnames)
        u, v = V.TnT()
        a = ng.BilinearForm(ng.grad(u) * ng.grad(v) * ng.dx).Assemble()
        A = _scipy(a.mat, V.ndof)
        gfu = ng.GridFunction(V)
        x = np.zeros(V.ndof)
        for nm, val in dirichlet:  # one Set per boundary: Set does not keep other values
            gfu.vec[:] = 0.0
            gfu.Set(float(val), definedon=mesh.Boundaries(nm))
            x += gfu.vec.FV().NumPy()
        free = _mask(V.FreeDofs(), V.ndof)
        F, D = np.where(free)[0], np.where(~free)[0]
        x[F] = _lu(A[F][:, F]).solve(-(A[F][:, D] @ x[D]))
        E_plus = float(x @ (A @ x))
        # mixed problem with natural Dirichlet data, essential zero flux on the walls
        others = [nm for nm in set(mesh.GetBoundaries()) if nm not in [n for n, _ in dirichlet]]
        S = ng.HDiv(mesh, order=self.m, RT=True, dirichlet="|".join(others) if others else "")
        Q = ng.L2(mesh, order=self.m)
        X = ng.FESpace([S, Q])
        (s, p), (t, q) = X.TnT()
        b = ng.BilinearForm(X)
        b += (s * t + ng.div(s) * q + ng.div(t) * p) * ng.dx
        b.Assemble()
        n = ng.specialcf.normal(self.dim)
        f = ng.LinearForm(X)
        for nm, val in dirichlet:
            f += -float(val) * (t.Trace() * n) * ng.ds(definedon=mesh.Boundaries(nm))
        f.Assemble()
        Ab = _scipy(b.mat, X.ndof)
        free = _mask(X.FreeDofs(), X.ndof)
        F = np.where(free)[0]
        y = np.zeros(X.ndof)
        y[F] = _lu_indefinite(Ab[F][:, F]).solve(f.vec.FV().NumPy()[F])
        gf = ng.GridFunction(X)
        gf.vec.FV().NumPy()[:] = y
        sig = gf.components[0]
        norm2 = ng.Integrate(sig * sig, mesh)
        bnd = sum(float(val) * ng.Integrate(sig * n, mesh, definedon=mesh.Boundaries(nm))
                  for nm, val in dirichlet)
        div_l1 = np.sqrt(self.volume) * np.sqrt(abs(ng.Integrate(ng.div(sig) ** 2, mesh)))
        gmax = max(abs(v) for _, v in dirichlet)
        E_minus = float(-2.0 * bnd - norm2 - 2.0 * gmax * div_l1)
        return E_minus, E_plus, {"ndof_H1": V.ndof, "ndof_mixed": X.ndof, "div_l1": div_l1}


# --------------------------------------------------------------------------------------------
# geometry of axis-aligned junction patches and networks (lengths in units of the width w = 1)
# --------------------------------------------------------------------------------------------
DIRS = {"E": (0, 1), "W": (0, -1), "N": (1, 1), "S": (1, -1), "U": (2, 1), "D": (2, -1)}


def _box(lo, hi, dim):
    if dim == 2:
        return occ.WorkPlane().MoveTo(lo[0], lo[1]).Rectangle(hi[0] - lo[0], hi[1] - lo[1]).Face()
    return occ.Box(occ.Pnt(*lo), occ.Pnt(*hi))


def _fuse(parts):
    shape = parts[0]
    for p in parts[1:]:
        shape = shape + p
    return shape


def axis_patch(dim, arms, a, k, m, maxh, core=1.0, levels=0, radius=None, factor=None):
    """FEMPatch of the junction: core [-core/2, core/2]^dim plus arms of length a, width 1."""
    half = 0.5 * core
    parts = [_box([-half] * dim, [half] * dim, dim)]
    singular = []
    for arm in arms:
        i, s = DIRS[arm]
        lo, hi = [-0.5] * dim, [0.5] * dim
        lo[i], hi[i] = (half, half + a) if s > 0 else (-half - a, -half)
        parts.append(_box(lo, hi, dim))
        # re-entrant corners (2D) / edges (3D) where the arm meets the core
        base = np.zeros(dim)
        base[i] = s * half
        others = [j for j in range(dim) if j != i]
        if dim == 2:
            for sgn in (-0.5, 0.5):
                p = base.copy(); p[others[0]] = sgn
                singular.append((p, p))
        else:
            j1, j2 = others
            for c1, c2, c3, c4 in [(-.5, -.5, .5, -.5), (.5, -.5, .5, .5),
                                   (.5, .5, -.5, .5), (-.5, .5, -.5, -.5)]:
                p0 = base.copy(); p0[j1], p0[j2] = c1, c2
                p1 = base.copy(); p1[j1], p1[j2] = c3, c4
                singular.append((p0, p1))
    shape = _fuse(parts)
    interfaces = []
    faces = shape.edges if dim == 2 else shape.faces
    for f in faces:
        f.name = "wall"
    for r, arm in enumerate(arms):
        i, s = DIRS[arm]
        pos = s * (half + a)
        normal = np.zeros(dim); normal[i] = s
        for f in faces:
            c = f.center
            cc = [c.x, c.y, c.z][:dim]
            if abs(cc[i] - pos) < 1e-9:
                f.name = f"if{r}"
        interfaces.append((f"if{r}", normal, 1.0))
    factor = factor if factor is not None else (0.7 if dim == 2 else 0.5)
    mesh = make_mesh(shape, dim, maxh, singular, levels, radius, factor)
    return FEMPatch(mesh, dim, interfaces, k, m)


def axis_network_shape(net):
    """OCC shape of a whole axis-aligned network (networks.Network) with named Dirichlet
    faces; returns (shape, dirichlet list, singular set)."""
    dim = net.d
    parts, singular, dirichlet = [], [], []
    for jn in net.junctions:
        c, half = jn["centre"], 0.5 * jn["core"]
        parts.append(_box(c - half, c + half, dim))
    for e, mem in enumerate(net.members):
        axis = mem["axis"]
        ends = []
        for end in mem["ends"]:
            if end[0] == "junction":
                ends.append(net.junctions[end[1]]["centre"][axis])
            else:
                ends.append(mem["dirichlet_pos"])
        ref = [net.junctions[end[1]]["centre"] for end in mem["ends"] if end[0] == "junction"][0]
        lo, hi = ref - 0.5, ref + 0.5
        lo[axis], hi[axis] = min(ends), max(ends)
        parts.append(_box(lo, hi, dim))
    shape = _fuse(parts)
    faces = shape.edges if dim == 2 else shape.faces
    for f in faces:
        f.name = "wall"
    for e, mem in enumerate(net.members):
        if "dirichlet_pos" not in mem:
            continue
        axis = mem["axis"]
        ref = [net.junctions[end[1]]["centre"] for end in mem["ends"] if end[0] == "junction"][0]
        for f in faces:
            c = f.center
            cc = np.array([c.x, c.y, c.z][:dim])
            others = [j for j in range(dim) if j != axis]
            if abs(cc[axis] - mem["dirichlet_pos"]) < 1e-9 and \
                    np.all(np.abs(cc[others] - ref[others]) < 0.5):
                f.name = f"dir{e}"
        dirichlet.append((f"dir{e}", mem["dirichlet_value"]))
    for j, jn in enumerate(net.junctions):
        c, half = jn["centre"], 0.5 * jn["core"]
        for arm in net.port_list(j):
            i, s = DIRS[arm]
            base = c.copy(); base[i] += s * half
            others = [jj for jj in range(dim) if jj != i]
            if dim == 2:
                for sgn in (-0.5, 0.5):
                    p = base.copy(); p[others[0]] += sgn
                    singular.append((p, p))
            else:
                j1, j2 = others
                for c1, c2, c3, c4 in [(-.5, -.5, .5, -.5), (.5, -.5, .5, .5),
                                       (.5, .5, -.5, .5), (-.5, .5, -.5, -.5)]:
                    p0 = base.copy(); p0[j1] += c1; p0[j2] += c2
                    p1 = base.copy(); p1[j1] += c3; p1[j2] += c4
                    singular.append((p0, p1))
    return shape, dirichlet, singular


# --------------------------------------------------------------------------------------------
# 2D patches given by their outline; fluxes as curls of stream functions
# --------------------------------------------------------------------------------------------
class PolygonPatch2D(FEMPatch):
    """2D patch with CCW outline segs = [(P0, P1, kind)], kind = interface index or -1 (wall).

    Potentials: continuous P_k with constant traces on the interfaces (FEMPatch.upper).
    Fluxes: sigma = curl psi = (d_y psi, -d_x psi) with psi continuous P_{m+1}. On a simply
    connected polygon these fields are exactly the divergence-free fields of RT_m, and
    sigma.n = d psi / ds along the CCW boundary, so prescribing the normal flux means prescribing
    psi on the boundary as the cumulative outward flux. Hence C is the Gram matrix of discrete
    harmonic stream functions (an SPD problem), and div sigma = 0 holds identically.
    """

    def __init__(self, segs, k, m, maxh, singular=(), levels=0, radius=None, factor=0.7):
        self.segs = [(np.asarray(p0, float), np.asarray(p1, float), kind) for p0, p1, kind in segs]
        wp = occ.WorkPlane().MoveTo(*self.segs[0][0])
        for i, (p0, p1, kind) in enumerate(self.segs[:-1]):
            wp.LineTo(*p1, name=f"seg{i}")
        wp.Close(name=f"seg{len(self.segs) - 1}")
        mesh = make_mesh(wp.Face(), 2, maxh, singular, levels, radius, factor)
        n_if = 1 + max(kind for _, _, kind in self.segs)
        interfaces = []
        for r in range(n_if):
            i = [i for i, s in enumerate(self.segs) if s[2] == r][0]
            p0, p1, _ = self.segs[i]
            t = (p1 - p0) / np.linalg.norm(p1 - p0)
            interfaces.append((f"seg{i}", np.array([t[1], -t[0]]), float(np.linalg.norm(p1 - p0))))
        super().__init__(mesh, 2, interfaces, k, m)

    def _psi_boundary(self, q):
        """Boundary CF of psi for outward interface totals q (sum q = 0)."""
        vals, c = {}, 0.0
        for i, (p0, p1, kind) in enumerate(self.segs):
            inc = q[kind] if kind >= 0 else 0.0
            d = p1 - p0
            t = ((ng.x - p0[0]) * d[0] + (ng.y - p0[1]) * d[1]) / float(d @ d)
            vals[f"seg{i}"] = c + inc * t
            c += inc
        assert abs(c) < 1e-12
        return self.mesh.BoundaryCF(vals)

    def lower(self):
        W = ng.H1(self.mesh, order=self.m + 1, dirichlet=".*")
        u, v = W.TnT()
        a = ng.BilinearForm(ng.grad(u) * ng.grad(v) * ng.dx).Assemble()
        A = _scipy(a.mat, W.ndof)
        free = _mask(W.FreeDofs(), W.ndof)
        F, D = np.where(free)[0], np.where(~free)[0]
        lu = _lu(A[F][:, F])
        n_if = len(self.interfaces)
        Psi = np.zeros((W.ndof, n_if - 1))
        gf = ng.GridFunction(W)
        for r in range(n_if - 1):
            q = np.zeros(n_if)
            q[r], q[-1] = 1.0, -1.0
            gf.vec[:] = 0.0
            gf.Set(self._psi_boundary(q), ng.BND)
            x = gf.vec.FV().NumPy().copy()
            x[F] = lu.solve(-(A[F][:, D] @ x[D]))
            Psi[:, r] = x
        C = Psi.T @ (A @ Psi)
        self.ndof_lower = W.ndof
        self.div_l1 = np.zeros(n_if - 1)  # div curl psi = 0 identically
        return 0.5 * (C + C.T), self.div_l1


def axis_outline(arms, a, core=1.0):
    """CCW outline of the 2D axis-aligned patch: core square of side `core` with arms (width 1,
    length a) in the directions `arms`; returns segs and the re-entrant corner candidates."""
    h = 0.5 * core
    sides = [("S", (-h, -h), (h, -h), (0, -1)), ("E", (h, -h), (h, h), (1, 0)),
             ("N", (h, h), (-h, h), (0, 1)), ("W", (-h, h), (-h, -h), (-1, 0))]
    pts, kinds, singular = [], [], []
    order = list(arms)
    for name, c0, c1, d in sides:
        c0, c1, d = np.array(c0, float), np.array(c1, float), np.array(d, float)
        pts.append((c0, -1))
        if name in order:
            t = (c1 - c0) / np.linalg.norm(c1 - c0)
            bm, bp = 0.5 * (c0 + c1) - 0.5 * t, 0.5 * (c0 + c1) + 0.5 * t
            pts += [(bm, -1), (bm + a * d, order.index(name)), (bp + a * d, -1), (bp, -1)]
            singular += [(bm, bm), (bp, bp)]
    segs = []
    for i, (p, kind) in enumerate(pts):
        q = pts[(i + 1) % len(pts)][0]
        if np.linalg.norm(q - p) > 1e-12:
            segs.append((p, q, kind))
    return segs, singular


def axis_patch_2d(arms, a, k, m, maxh, core=1.0, levels=0, radius=None):
    segs, singular = axis_outline(arms, a, core)
    return PolygonPatch2D(segs, k, m, maxh, singular, levels, radius)


def lower_hybrid(self):
    """C ((m-1) x (m-1)) via the hybridized mixed method: broken RT_m, P_m^disc and a facet
    multiplier of degree m. The element-local unknowns are condensed (NGSolve), the symmetric
    facet system is solved with SciPy, and the local fields are recovered. The solution is the
    same divergence-free RT_m field as in FEMPatch.lower: div sigma = 0 holds elementwise, and
    the facet equations enforce sigma.n continuous and equal to the data (sigma.n is in P_m on
    every facet). Residual normal jumps are at rounding level."""
    mesh, d = self.mesh, self.dim
    S = ng.HDiv(mesh, order=self.m, RT=True, discontinuous=True)
    Q = ng.L2(mesh, order=self.m)
    Fs = ng.FacetFESpace(mesh, order=self.m)
    X = ng.FESpace([S, Q, Fs])
    (s, p, lam), (t, q, mu) = X.TnT()
    n = ng.specialcf.normal(d)
    a = ng.BilinearForm(X, condense=True)
    a += (s * t + ng.div(s) * q + ng.div(t) * p) * ng.dx
    a += (-(t * n) * lam - (s * n) * mu) * ng.dx(element_boundary=True)
    a.Assemble()
    nI = len(self.interfaces)
    free = _mask(X.FreeDofs(True), X.ndof)
    fstart = S.ndof + Q.ndof
    first = fstart + int(np.argmax(free[fstart:]))
    free[first] = False  # pure Neumann problem: fix the constant of the multiplier
    Fd = np.where(free)[0]
    A = _scipy(a.mat, X.ndof)
    lu = _lu(-A[Fd][:, Fd])  # the condensed facet system is negative definite
    mass = ng.BilinearForm(S)
    ss, tt = S.TnT()
    mass += ss * tt * ng.dx
    mass.Assemble()
    M = _scipy(mass.mat, S.ndof)
    gf = ng.GridFunction(X)
    sig = gf.components[0]
    last_name, _, last_area = self.interfaces[-1]
    Sig = np.zeros((S.ndof, nI - 1))
    div_l1 = np.zeros(nI - 1)
    for r in range(nI - 1):
        nm, _, area = self.interfaces[r]
        f = ng.LinearForm(X)
        # facet equations: -sum_K <sigma.n, mu> = -<g, mu> on the boundary (g outward density)
        f += -(1.0 / area) * mu.Trace() * ng.ds(definedon=mesh.Boundaries(nm))
        f += (1.0 / last_area) * mu.Trace() * ng.ds(definedon=mesh.Boundaries(last_name))
        f.Assemble()
        rhs = f.vec.CreateVector()
        rhs.data = f.vec
        rhs.data += a.harmonic_extension_trans * rhs
        b = rhs.FV().NumPy()
        x = np.zeros(X.ndof)
        x[Fd] = -lu.solve(b[Fd])
        gf.vec.FV().NumPy()[:] = x
        gf.vec.data += a.harmonic_extension * gf.vec
        gf.vec.data += a.inner_solve * rhs
        Sig[:, r] = gf.vec.FV().NumPy()[:S.ndof]
        div_l1[r] = np.sqrt(self.volume) * np.sqrt(abs(ng.Integrate(ng.div(sig) ** 2, mesh,
                                                                    element_wise=False)))
    C = Sig.T @ (M @ Sig)
    self.ndof_lower = int(len(Fd))
    self.div_l1 = div_l1
    return 0.5 * (C + C.T), div_l1


FEMPatch.lower_hybrid = lower_hybrid


# --------------------------------------------------------------------------------------------
# tensor-product graded simplicial meshes (Kuhn subdivision of graded box grids)
# --------------------------------------------------------------------------------------------
def kuhn_mesh(boxmesh, face_names):
    """Netgen mesh from a BoxMesh (hhdg.BoxMesh): every box is split into d! simplices along its
    main diagonal (Kuhn), which is conforming across boxes. face_names(face id) -> boundary name.
    Boundary triangles follow the induced split of the boundary faces and point outwards."""
    import itertools
    import netgen.meshing as nm
    d = boxmesh.d
    corners = []
    for c in range(2 ** d):
        bits = np.array([(c >> i) & 1 for i in range(d)], dtype=bool)
        corners.append(np.where(bits, boxmesh.hi, boxmesh.lo))
    corners = np.stack(corners, axis=1)                       # (n_el, 2^d, d)
    key = np.round(corners.reshape(-1, d) * 2 ** 30).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(boxmesh.n_el, 2 ** d)
    pts = np.empty((len(uniq), d))
    pts[inv.ravel()] = corners.reshape(-1, d)
    mesh = nm.Mesh(dim=d)
    pid = [mesh.Add(nm.MeshPoint(nm.Pnt(*(list(p) + [0.0] * (3 - d))))) for p in pts]
    names = sorted({face_names(f) for f in np.where(boxmesh.face_boundary)[0]})
    bc_index = {}
    for i, name in enumerate(names):
        if d == 3:
            fd = mesh.Add(nm.FaceDescriptor(surfnr=i + 1, domin=1, domout=0, bc=i + 1))
        else:
            fd = mesh.Add(nm.FaceDescriptor(bc=i + 1))
        mesh.SetBCName(i, name)
        bc_index[name] = fd
    if d == 2:
        mesh.Add(nm.FaceDescriptor(surfnr=1, domin=1, bc=1))
    # Kuhn simplices: path 0 -> e_p1 -> e_p1 + e_p2 -> ... -> (1,...,1)
    for e in range(boxmesh.n_el):
        for perm in itertools.permutations(range(d)):
            c, verts = 0, [inv[e, 0]]
            for ax in perm:
                c |= 1 << ax
                verts.append(inv[e, c])
            P = pts[verts]
            vol = np.linalg.det(P[1:] - P[0])
            if vol < 0:
                verts[0], verts[1] = verts[1], verts[0]
            if d == 3:
                mesh.Add(nm.Element3D(1, [pid[v] for v in verts]))
            else:
                mesh.Add(nm.Element2D(len(names) + 1, [pid[v] for v in verts]))
    # boundary facets
    for f in np.where(boxmesh.face_boundary)[0]:
        e = boxmesh.face_owner[f, 0]
        loc = int(np.where(boxmesh.faces[e] == f)[0][0])
        i, s = loc // 2, loc % 2
        others = [j for j in range(d) if j != i]
        def cid(bits_other):
            c = s << i
            for j, b in zip(others, bits_other):
                c |= b << j
            return inv[e, c]
        outward = np.zeros(d); outward[i] = 1.0 if s == 1 else -1.0
        if d == 3:
            quads = [[cid((0, 0)), cid((1, 0)), cid((1, 1))], [cid((0, 0)), cid((1, 1)), cid((0, 1))]]
            for tri in quads:
                P = pts[tri]
                if np.cross(P[1] - P[0], P[2] - P[0]) @ outward < 0:
                    tri = [tri[0], tri[2], tri[1]]
                mesh.Add(nm.Element2D(bc_index[face_names(f)], [pid[v] for v in tri]))
        else:
            seg = [cid((0,)), cid((1,))]
            P = pts[seg]
            t = P[1] - P[0]
            if np.array([t[1], -t[0]]) @ outward < 0:
                seg = seg[::-1]
            mesh.Add(nm.Element1D([pid[v] for v in seg], index=bc_index[face_names(f)]))
    mesh.SetMaterial(1, "patch")
    return ng.Mesh(mesh)


def tensor_patch(dim, arms, a, k, m, h, layers=2, core=1.0, sigma=0.2):
    """Junction patch on a tensor-product grid graded towards the re-entrant corners/edges
    (as the HyperHDG patches), split into simplices (Kuhn)."""
    from hhdg import BoxMesh
    from networks import graded_breakpoints, DIRS as HDIRS
    half = 0.5 * core
    lines = [[-half, half, -0.5, 0.5] for _ in range(dim)]
    for arm in arms:
        i, s = HDIRS[dim][arm]
        lines[i].append(s * (half + a))
    singular = [[-0.5, 0.5, -half, half] for _ in range(dim)]
    bps = [graded_breakpoints(lines[i], singular[i], h, sigma, layers) for i in range(dim)]

    def inside(c):
        ok = np.all(np.abs(c) < half, axis=1)
        for arm in arms:
            i, s = HDIRS[dim][arm]
            others = [j for j in range(dim) if j != i]
            ok |= np.all(np.abs(c[:, others]) < 0.5, axis=1) & (s * c[:, i] > 0) & \
                (s * c[:, i] < half + a)
        return ok

    box = BoxMesh(bps, inside)
    names = {}
    interfaces = []
    for r, arm in enumerate(arms):
        i, s = HDIRS[dim][arm]
        normal = np.zeros(dim); normal[i] = s
        interfaces.append((f"if{r}", normal, 1.0))
        for f in np.where(box.face_boundary)[0]:
            if box.face_dir[f] == i and abs(box.face_center[f, i] - s * (half + a)) < 1e-9:
                names[f] = f"if{r}"
    mesh = kuhn_mesh(box, lambda f: names.get(f, "wall"))
    return FEMPatch(mesh, dim, interfaces, k, m)
