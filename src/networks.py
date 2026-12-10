"""Junction patches, networks of axis-aligned members, skeleton problems, Kirchhoff model.

Lengths are in units of the member width w (cross-section [-1/2, 1/2]^(d-1)); a network of
width w is the scaled copy, and patch matrices scale like J ~ w^(d-2), C ~ w^(2-d).
"""

import itertools

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from hhdg import BoxMesh
from patch import Patch

DIRS = {2: {"E": (0, 1), "W": (0, -1), "N": (1, 1), "S": (1, -1)},
        3: {"E": (0, 1), "W": (0, -1), "N": (1, 1), "S": (1, -1), "U": (2, 1), "D": (2, -1)}}


# --------------------------------------------------------------------------------------------
# meshes
# --------------------------------------------------------------------------------------------
def graded_breakpoints(lines, singular, h, sigma=0.2, layers=4, lo=None, hi=None):
    """Breakpoints containing `lines`, spacing <= h, geometrically graded towards `singular`."""
    lines = np.unique(np.round(np.asarray(lines, dtype=float), 12))
    pts = [lines]
    for a, b in zip(lines[:-1], lines[1:]):
        n = max(1, int(np.ceil((b - a) / h - 1e-9)))
        pts.append(np.linspace(a, b, n + 1))
    bp = np.unique(np.round(np.concatenate(pts), 12))
    extra = []
    for c in singular:
        for side in (-1.0, 1.0):
            # size of the cell next to c on this side
            nb = bp[bp > c + 1e-12] if side > 0 else bp[bp < c - 1e-12]
            if len(nb) == 0:
                continue
            first = (nb.min() - c) if side > 0 else (c - nb.max())
            for j in range(1, layers + 1):
                extra.append(c + side * first * sigma ** j)
    bp = np.unique(np.round(np.concatenate([bp, extra]), 12))
    return bp


def junction_patch(d, arms, a, k, h, core=1.0, sigma=0.2, layers=4, name=None):
    """Patch: core [-core/2, core/2]^d with arms of length a and width 1 in directions `arms`.

    Returns a Patch whose interfaces follow the order of `arms`.
    """
    arms = list(arms)
    half = 0.5 * core
    lines = [[-half, half, -0.5, 0.5] for _ in range(d)]
    for arm in arms:
        i, s = DIRS[d][arm]
        lines[i].append(s * (half + a))
    singular = [[-0.5, 0.5, -half, half] for _ in range(d)]
    bps = [graded_breakpoints(lines[i], singular[i] if core > 0 else [], h, sigma, layers)
           for i in range(d)]

    def inside(c):
        ok = np.all(np.abs(c) < half, axis=1)
        for arm in arms:
            i, s = DIRS[d][arm]
            others = [j for j in range(d) if j != i]
            in_arm = np.all(np.abs(c[:, others]) < 0.5, axis=1)
            along = (s * c[:, i] > 0) & (s * c[:, i] < half + a)
            ok |= in_arm & along
        return ok

    mesh = BoxMesh(bps, inside)
    interfaces = []
    b = np.where(mesh.face_boundary)[0]
    for arm in arms:
        i, s = DIRS[d][arm]
        sel = b[(mesh.face_dir[b] == i) & np.isclose(mesh.face_center[b, i], s * (half + a))]
        interfaces.append(sel)
    tag = name or f"patch_d{d}_{''.join(arms)}_a{a:g}_c{core:g}_k{k}_h{h:g}_L{layers}"
    return Patch(mesh, interfaces, k, tag)


# --------------------------------------------------------------------------------------------
# networks
# --------------------------------------------------------------------------------------------
class Network:
    """Junctions (centre, core size) and members between junction ports or Dirichlet ends.

    members: list of dicts {"ends": [end0, end1], "dir": axis, "length": centre distance}
      end = ("junction", j, arm) or ("dirichlet", value, position along axis)
    All lengths in units of the member width.
    """

    def __init__(self, d):
        self.d = d
        self.junctions = []  # dicts: centre, core, arms (filled later)
        self.members = []

    def add_junction(self, centre, core=1.0):
        self.junctions.append({"centre": np.asarray(centre, float), "core": core, "arms": {}})
        return len(self.junctions) - 1

    def add_member(self, end0, end1):
        """end = ("junction", j) or ("dirichlet", value, point)."""
        p0 = self._point(end0)
        p1 = self._point(end1)
        diff = p1 - p0
        axis = int(np.argmax(np.abs(diff)))
        assert np.allclose(np.delete(diff, axis), 0.0), "members must be axis-aligned"
        sgn = 1 if diff[axis] > 0 else -1
        names = {v: kname for kname, v in DIRS[self.d].items()}
        ends = []
        for end, s in ((end0, sgn), (end1, -sgn)):
            if end[0] == "junction":
                arm = names[(axis, s)]
                assert arm not in self.junctions[end[1]]["arms"], "arm used twice"
                self.junctions[end[1]]["arms"][arm] = len(self.members)
                ends.append(("junction", end[1], arm))
            else:
                ends.append(("dirichlet", end[1]))
        member = {"ends": ends, "axis": axis, "length": abs(diff[axis])}
        for end in (end0, end1):
            if end[0] == "dirichlet":
                member["dirichlet_pos"] = float(np.asarray(end[2])[axis])
                member["dirichlet_value"] = end[1]
        self.members.append(member)

    def _point(self, end):
        return self.junctions[end[1]]["centre"] if end[0] == "junction" else np.asarray(end[2])

    def port_list(self, j):
        order = list(DIRS[self.d].keys())
        return [arm for arm in order if arm in self.junctions[j]["arms"]]

    # ----------------------------------------------------------------------------------------
    def remaining_length(self, e, a):
        m = self.members[e]
        L = m["length"]
        for end in m["ends"]:
            if end[0] == "junction":
                L -= 0.5 * self.junctions[end[1]]["core"] + a
        return L

    def kirchhoff(self):
        """Energy of the graph model: nodes at junction centres, conductance 1/length (2D,
        width 1) resp. area/length."""
        nJ = len(self.junctions)
        A = sp.lil_matrix((nJ, nJ))
        b = np.zeros(nJ)
        E0 = 0.0
        terms = []
        for m in self.members:
            c = 1.0 / m["length"]
            e0, e1 = m["ends"]
            if e0[0] == "junction" and e1[0] == "junction":
                i, j = e0[1], e1[1]
                A[i, i] += c; A[j, j] += c; A[i, j] -= c; A[j, i] -= c
                terms.append(("jj", i, j, c))
            elif e0[0] == "junction" or e1[0] == "junction":
                jj = e0 if e0[0] == "junction" else e1
                g = e1[1] if e0[0] == "junction" else e0[1]
                i = jj[1]
                A[i, i] += c; b[i] += c * g
                terms.append(("jd", i, g, c))
        x = spla.spsolve(A.tocsc(), b)
        for t in terms:
            if t[0] == "jj":
                E0 += t[3] * (x[t[1]] - x[t[2]]) ** 2
            else:
                E0 += t[3] * (x[t[1]] - t[2]) ** 2
        return E0


def skeleton_bounds(net, a, patch_data, width=1.0):
    """E+ and E- of the skeleton problems.

    patch_data[j] = (ports, J, C) or (ports, J, C, div_l1) for junction j (width units);
    member cross-section area = width^(d-1), lengths scaled by width. div_l1[r] bounds
    ||div sigma_r||_{L^1} of the basis fluxes (rounding level); E^- is reduced by
    2 max|g| sum_j sum_r |a_jr| div_l1_jr, which keeps it a guaranteed bound
    (E >= E^-(sigma) - 2 ||div sigma||_{L^1} ||u||_inf, ||u||_inf <= max|g|).
    """
    d = net.d
    area = width ** (d - 1)
    sJ, sC = width ** (d - 2), width ** (2 - d)
    # ---- upper: unknown per port
    port_id = {}
    for j in range(len(net.junctions)):
        for arm in patch_data[j][0]:
            port_id[(j, arm)] = len(port_id)
    n = len(port_id)
    rows, cols, vals = [], [], []
    rhs = np.zeros(n)
    const = 0.0
    for j in range(len(net.junctions)):
        ports, J = patch_data[j][0], patch_data[j][1]
        ids = [port_id[(j, arm)] for arm in ports]
        for p, q in itertools.product(range(len(ids)), repeat=2):
            rows.append(ids[p]); cols.append(ids[q]); vals.append(sJ * J[p, q])
    for e, m in enumerate(net.members):
        L = net.remaining_length(e, a) * width
        c = area / L
        assert L > 0
        idx, gval = [], []
        for end in m["ends"]:
            if end[0] == "junction":
                idx.append(port_id[(end[1], end[2])])
            else:
                gval.append(end[1])
        if len(idx) == 2:
            i, k2 = idx
            rows += [i, k2, i, k2]; cols += [i, k2, k2, i]; vals += [c, c, -c, -c]
        elif len(idx) == 1:
            i = idx[0]
            rows.append(i); cols.append(i); vals.append(c)
            rhs[i] += c * gval[0]
            const += c * gval[0] ** 2
        else:
            const += c * (gval[0] - gval[1]) ** 2
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
    lam = spla.spsolve(A, rhs)
    E_plus = float(lam @ (A @ lam) - 2 * rhs @ lam + const)

    # ---- lower: unknown member flux q_e (direction end0 -> end1)
    nm = len(net.members)
    rowsA, colsA, valsA = [], [], []
    b = np.zeros(nm)
    for e, m in enumerate(net.members):
        L = net.remaining_length(e, a) * width
        rowsA.append(e); colsA.append(e); valsA.append(L / area)
        for side, end in enumerate(m["ends"]):
            if end[0] == "dirichlet":
                # outward flux through the Dirichlet face: +q_e at end1, -q_e at end0
                b[e] += end[1] * (1.0 if side == 1 else -1.0)
    Brows, Bcols, Bvals = [], [], []
    for j in range(len(net.junctions)):
        ports, C = patch_data[j][0], patch_data[j][2]
        out = []  # (member, sign) of outward port fluxes
        for arm in ports:
            e = net.junctions[j]["arms"][arm]
            side = 0 if tuple(net.members[e]["ends"][0]) == ("junction", j, arm) else 1
            out.append((e, 1.0 if side == 0 else -1.0))
        m_j = len(out)
        for p in range(m_j - 1):
            for q in range(m_j - 1):
                e1, s1 = out[p]
                e2, s2 = out[q]
                rowsA.append(e1); colsA.append(e2); valsA.append(sC * C[p, q] * s1 * s2)
        for e, s in out:
            Brows.append(j); Bcols.append(e); Bvals.append(s)
    A2 = sp.coo_matrix((valsA, (rowsA, colsA)), shape=(nm, nm)).tocsc()
    nJ = len(net.junctions)
    B = sp.coo_matrix((Bvals, (Brows, Bcols)), shape=(nJ, nm)).tocsc()
    KKT = sp.bmat([[A2, B.T], [B, None]]).tocsc()
    sol = spla.spsolve(KKT, np.concatenate([-b, np.zeros(nJ)]))
    q = sol[:nm]
    F = float(q @ (A2 @ q) + 2 * b @ q)
    # rigorous correction for the rounding-level divergence of the patch fluxes
    gmax = max([abs(end[1]) for m in net.members for end in m["ends"] if end[0] == "dirichlet"]
               + [0.0])
    corr = 0.0
    for j in range(len(net.junctions)):
        if len(patch_data[j]) < 4:
            continue
        ports, div_l1 = patch_data[j][0], patch_data[j][3]
        for p_, arm in enumerate(ports[:-1]):
            e = net.junctions[j]["arms"][arm]
            corr += abs(q[e]) * div_l1[p_]
    E_minus = -F - 2.0 * gmax * corr
    balance = float(np.abs(B @ q).max()) if nJ else 0.0
    return E_minus, E_plus, {"balance": balance, "div_correction": 2.0 * gmax * corr}


def network_mesh(net, h, sigma=0.2, layers=4):
    """Box mesh of the whole network (for full-domain reference brackets), with Dirichlet
    face groups. Returns (mesh, dirichlet list)."""
    d = net.d
    lines = [[] for _ in range(d)]
    singular = [[] for _ in range(d)]
    boxes = []  # (lo, hi)
    for jn in net.junctions:
        c, half = jn["centre"], 0.5 * jn["core"]
        boxes.append((c - half, c + half))
        for i in range(d):
            lines[i] += [c[i] - half, c[i] + half, c[i] - 0.5, c[i] + 0.5]
            singular[i] += [c[i] - half, c[i] + half, c[i] - 0.5, c[i] + 0.5]
    dir_faces = []
    for m in net.members:
        axis = m["axis"]
        pts = []
        for end in m["ends"]:
            if end[0] == "junction":
                pts.append(net.junctions[end[1]]["centre"])
            else:
                pts.append(None)
        # recover the geometry from the stored ends
        ref = [p for p in pts if p is not None][0]
        lo = ref.copy() - 0.5
        hi = ref.copy() + 0.5
        p_end = []
        for end, p in zip(m["ends"], pts):
            if p is None:
                p_end.append(end)
        # positions along the axis
        if all(p is not None for p in pts):
            a0, a1 = sorted([pts[0][axis], pts[1][axis]])
        else:
            jpos = ref[axis]
            dpos = m["dirichlet_pos"]
            a0, a1 = sorted([jpos, dpos])
            lines[axis].append(dpos)
            dir_faces.append((axis, dpos, ref, m["dirichlet_value"]))
        lo[axis], hi[axis] = a0, a1
        boxes.append((lo, hi))
    bps = [graded_breakpoints(lines[i], singular[i], h, sigma, layers) for i in range(d)]
    boxes_lo = np.array([b_[0] for b_ in boxes])
    boxes_hi = np.array([b_[1] for b_ in boxes])

    def inside(c):
        ok = np.zeros(len(c), dtype=bool)
        for lo, hi in zip(boxes_lo, boxes_hi):
            ok |= np.all((c > lo + 1e-12) & (c < hi - 1e-12), axis=1)
        return ok

    mesh = BoxMesh(bps, inside)
    b = np.where(mesh.face_boundary)[0]
    dirichlet = []
    for axis, pos, ref, val in dir_faces:
        others = [j for j in range(d) if j != axis]
        sel = b[(mesh.face_dir[b] == axis) & np.isclose(mesh.face_center[b, axis], pos)
                & np.all(np.abs(mesh.face_center[b][:, others] - ref[others]) < 0.5, axis=1)]
        dirichlet.append((sel, val))
    return mesh, dirichlet
