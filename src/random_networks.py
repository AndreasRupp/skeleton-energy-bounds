"""Random planar networks with arbitrary angles and conforming patch problems (NGSolve,
src/fem.py): P_k potentials and divergence-free RT_m fields, k = m.

Geometry: Poisson-disc points -> Delaunay graph -> edges removed at random and wherever two edges
at a node form an angle < 40 degrees; clipped to the window [0, W]^2; every edge is a strip of
width eps; junction j is the convex core through the corners of its arms at radius r0_j. Load
cases: u = 1 / 0 on the terminal faces of two opposite window sides (X: left/right, Y:
bottom/top). Skeleton problems, Kirchhoff model and local indicators as in Section 2 of the
manuscript, with the rigorous divergence correction of E^-.
"""
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix, bmat
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
from netgen import occ

import fem


def rot(d):
    return np.array([-d[1], d[0]])


# ----------------------------------------------------------------------------------------------
# network generation
# ----------------------------------------------------------------------------------------------
def poisson_disc(Wx, Wy, r, rng, n_try=60000):
    pts = np.empty((0, 2))
    cand = rng.uniform([0, 0], [Wx, Wy], size=(n_try, 2))
    for c in cand:
        if len(pts) == 0 or np.min(np.sum((pts - c) ** 2, axis=1)) >= r * r:
            pts = np.vstack([pts, c])
    return pts


def incident(edges, n):
    inc = [[] for _ in range(n)]
    for e, (i, j) in enumerate(edges):
        inc[i].append(e); inc[j].append(e)
    return inc


def angle_prune(P, edges, theta0):
    edges = [tuple(e) for e in edges]
    while True:
        inc = incident(edges, len(P)); bad = set()
        for i in range(len(P)):
            if len(inc[i]) < 2: continue
            ang = []
            for e in inc[i]:
                j = edges[e][0] + edges[e][1] - i; d = P[j] - P[i]
                ang.append((np.arctan2(d[1], d[0]), e, np.hypot(*d)))
            ang.sort()
            for s in range(len(ang)):
                a1, e1, l1 = ang[s]; a2, e2, l2 = ang[(s + 1) % len(ang)]
                gap = (a2 - a1) % (2 * np.pi)
                if gap < theta0: bad.add(e1 if l1 > l2 else e2)
        if not bad: return edges
        edges = [e for k, e in enumerate(edges) if k not in bad]


def max_gap(P, i, nbrs):
    ang = np.sort([np.arctan2(*(P[j] - P[i])[::-1]) for j in nbrs])
    if len(ang) < 2: return 2 * np.pi
    return np.max(np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]])))


def random_graph(W, seed, r=0.8, theta0=np.deg2rad(40), p_rm=0.35):
    rng = np.random.default_rng(seed)
    P = poisson_disc(W + 2.4, W + 2.4, r, rng) - 1.2
    tri = Delaunay(P)
    E = set()
    for s in tri.simplices:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            E.add((min(s[a], s[b]), max(s[a], s[b])))
    edges = angle_prune(P, sorted(E), theta0)
    # random removal keeping valence >= 3 and angular gaps <= 170 deg
    order = rng.permutation(len(edges)); alive = np.ones(len(edges), bool)
    nb = [set() for _ in range(len(P))]
    for i, j in edges: nb[i].add(j); nb[j].add(i)
    for k in order:
        if rng.uniform() > p_rm: continue
        i, j = edges[k]
        if len(nb[i]) <= 3 or len(nb[j]) <= 3: continue
        if max_gap(P, i, nb[i] - {j}) > np.deg2rad(170) or max_gap(P, j, nb[j] - {i}) > np.deg2rad(170): continue
        alive[k] = False; nb[i].discard(j); nb[j].discard(i)
    return P, [e for k, e in enumerate(edges) if alive[k]]


def honeycomb_graph(W, ell=1.0):
    """Regular honeycomb (valence 3, 120 deg) with edge length ell covering [-1.5, W+1.5]^2."""
    P, idx, edges = [], {}, []
    a1 = np.array([1.5 * ell, np.sqrt(3) / 2 * ell]); a2 = np.array([0.0, np.sqrt(3) * ell])
    nmax = int(W / ell) + 6
    for i in range(-nmax, nmax):
        for j in range(-nmax, nmax):
            base = i * a1 + j * a2
            for s, off in enumerate([np.zeros(2), np.array([ell, 0.0])]):
                x = base + off
                if -1.6 <= x[0] <= W + 1.6 and -1.6 <= x[1] <= W + 1.6:
                    idx[(i, j, s)] = len(P); P.append(x)
    P = np.array(P)
    for (i, j, s), n in idx.items():
        if s == 0:
            for key in [(i, j, 1), (i - 1, j, 1), (i - 1, j + 1, 1)]:
                if key in idx: edges.append((min(n, idx[key]), max(n, idx[key])))
    return P, sorted(set(edges))


def clip_segment(p, q, W):
    """p inside, q outside: return crossing point with the window boundary and side ('L','R','B','T')."""
    d = q - p; tbest, side = np.inf, None
    for t, s in [((0 - p[0]) / d[0] if d[0] < 0 else np.inf, 'L'), ((W - p[0]) / d[0] if d[0] > 0 else np.inf, 'R'),
                 ((0 - p[1]) / d[1] if d[1] < 0 else np.inf, 'B'), ((W - p[1]) / d[1] if d[1] > 0 else np.inf, 'T')]:
        if t < tbest: tbest, side = t, s
    return p + tbest * d, side


def build_network(P, edges, W, eps, min_stub=8.0, prox=3.0):
    """Clip to the window, create terminal stubs, prune, keep the main component."""
    inside = (P[:, 0] > 0) & (P[:, 0] < W) & (P[:, 1] > 0) & (P[:, 1] < W)
    members, stubs = [], []
    for i, j in edges:
        if inside[i] and inside[j]: members.append((i, j))
        elif inside[i] != inside[j]:
            a, b = (i, j) if inside[i] else (j, i)
            c, side = clip_segment(P[a], P[b], W)
            if np.linalg.norm(c - P[a]) >= min_stub * eps: stubs.append((a, c, side))
    while True:
        changed = False
        # proximity: a node closer than prox*eps (+ half widths) to a non-incident strip -> drop that strip
        S0 = np.array([P[i] for i, j in members] + [P[a] for a, c, _ in stubs])
        S1 = np.array([P[j] for i, j in members] + [c for a, c, _ in stubs])
        own = np.array([(i, j) for i, j in members] + [(a, -1) for a, _, _ in stubs])
        drop_m, drop_s = set(), set()
        nodes = sorted(set([i for e in members for i in e] + [a for a, _, _ in stubs]))
        D = S1 - S0; DD = np.sum(D * D, axis=1)
        for n in nodes:
            t = np.clip(np.sum((P[n] - S0) * D, axis=1) / DD, 0, 1)
            dist = np.linalg.norm(P[n] - (S0 + t[:, None] * D), axis=1)
            for k in np.nonzero((dist < prox * eps) & (own[:, 0] != n) & (own[:, 1] != n))[0]:
                (drop_m if k < len(members) else drop_s).add(k if k < len(members) else k - len(members))
        if drop_m or drop_s:
            members = [m for k, m in enumerate(members) if k not in drop_m]
            stubs = [s for k, s in enumerate(stubs) if k not in drop_s]; changed = True
        # prune valence <= 1
        val = {}
        for i, j in members: val[i] = val.get(i, 0) + 1; val[j] = val.get(j, 0) + 1
        for a, _, _ in stubs: val[a] = val.get(a, 0) + 1
        dead = {n for n, v in val.items() if v <= 1}
        if dead:
            members = [(i, j) for i, j in members if i not in dead and j not in dead]
            stubs = [s for s in stubs if s[0] not in dead]; changed = True
        if not changed: break
    # main connected component
    nodes = sorted(set([i for e in members for i in e] + [a for a, _, _ in stubs]))
    loc = {n: k for k, n in enumerate(nodes)}
    G = coo_matrix((np.ones(len(members)), ([loc[i] for i, _ in members], [loc[j] for _, j in members])),
                   shape=(len(nodes), len(nodes)))
    nc, lab = connected_components(G, directed=False)
    best = np.argmax(np.bincount(lab))
    keep = {n for n in nodes if lab[loc[n]] == best}
    members = [(i, j) for i, j in members if i in keep]
    stubs = [s for s in stubs if s[0] in keep]
    nodes = sorted(keep); ren = {n: k for k, n in enumerate(nodes)}
    net = dict(X=P[nodes], members=[(ren[i], ren[j]) for i, j in members],
               stubs=[(ren[a], c, s) for a, c, s in stubs], eps=eps, W=W)
    attach_geometry(net)
    return net


def r0_for(dirs_ang, eps, fillet=0.3):
    """Smallest arm radius r0 >= 0.5 eps such that all connecting edges of the core have length >= fillet*eps."""
    th = np.diff(np.concatenate([dirs_ang, [dirs_ang[0] + 2 * np.pi]]))
    def minchord(r0):
        rho = np.hypot(r0, eps / 2); beta = np.arctan(eps / (2 * r0))
        return np.min(2 * rho * np.sin(np.maximum(th - 2 * beta, 0) / 2)) if len(th) > 1 else np.inf
    lo, hi = 0.5 * eps, 0.5 * eps
    if minchord(lo) >= fillet * eps: return lo
    while minchord(hi) < fillet * eps: hi *= 1.5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if minchord(mid) >= fillet * eps else (mid, hi)
    return hi


def attach_geometry(net):
    X, eps = net['X'], net['eps']
    arms = [[] for _ in range(len(X))]          # (angle, kind, index, end) ; kind 'm' or 's'
    for e, (i, j) in enumerate(net['members']):
        d = X[j] - X[i]; arms[i].append((np.arctan2(d[1], d[0]), 'm', e, 0))
        arms[j].append((np.arctan2(-d[1], -d[0]), 'm', e, 1))
    for s, (a, c, side) in enumerate(net['stubs']):
        d = c - X[a]; arms[a].append((np.arctan2(d[1], d[0]), 's', s, 0))
    for a in arms: a.sort()
    net['arms'] = arms
    net['r0'] = np.array([r0_for(np.array([t[0] for t in a]), eps) for a in arms])

def lengths(net, a):
    X, eps, r0 = net['X'], net['eps'], net['r0']
    lm = np.array([np.linalg.norm(X[j] - X[i]) - r0[i] - r0[j] - 2 * a * eps for i, j in net['members']])
    ls = np.array([np.linalg.norm(c - X[i]) - r0[i] - a * eps for i, c, _ in net['stubs']])
    assert lm.min() > 0 and ls.min() > 0, (lm.min(), ls.min())
    return lm, ls


def dirichlet(net, case):
    hi, lo = {'X': ('L', 'R'), 'Y': ('B', 'T')}[case]
    return {s: (1.0 if side == hi else 0.0) for s, (_, _, side) in enumerate(net['stubs']) if side in (hi, lo)}


def skeleton_bounds(net, pat, case):
    X, eps, arms = net['X'], net['eps'], net['arms']
    lm, ls = lengths(net, pat['a']); uD = dirichlet(net, case)
    # ------------------ primal: traces lambda_{j,k} ------------------
    off = np.cumsum([0] + [len(a) for a in arms]); N = off[-1]
    slot = {}
    for j, a in enumerate(arms):
        for kk, (_, kind, idx, end) in enumerate(a): slot[(kind, idx, end)] = off[j] + kk
    r, c, v = [], [], []; rhs = np.zeros(N); const = 0.0
    for j in range(len(X)):
        d = len(arms[j]); ii = np.arange(off[j], off[j] + d)
        r += list(np.repeat(ii, d)); c += list(np.tile(ii, d)); v += list(pat['Jp'][j].ravel())
    for e in range(len(net['members'])):
        g = eps / lm[e]; p, q = slot[('m', e, 0)], slot[('m', e, 1)]
        r += [p, q, p, q]; c += [p, q, q, p]; v += [g, g, -g, -g]
    for s, u in uD.items():
        g = eps / ls[s]; p = slot[('s', s, 0)]
        r.append(p); c.append(p); v.append(g); rhs[p] += g * u; const += g * u * u
    K = coo_matrix((v, (r, c)), shape=(N, N)).tocsc()
    lam = spsolve(K, rhs)
    # energies (explicit sums) and local primal energies
    Ep_pat = np.array([lam[off[j]:off[j + 1]] @ pat['Jp'][j] @ lam[off[j]:off[j + 1]] for j in range(len(X))])
    Ep_mem = np.array([eps / lm[e] * (lam[slot[('m', e, 0)]] - lam[slot[('m', e, 1)]]) ** 2 for e in range(len(lm))])
    Ep_stb = np.array([eps / ls[s] * (lam[slot[('s', s, 0)]] - u) ** 2 for s, u in uD.items()])
    E_plus = float(Ep_pat.sum() + Ep_mem.sum() + Ep_stb.sum())
    # ------------------ dual: member fluxes f_e (i->j), Dirichlet stub fluxes (node->end) ------------------
    nm = len(lm); sd = sorted(uD); sidx = {s: nm + k for k, s in enumerate(sd)}; nv = nm + len(sd)
    qd = np.concatenate([lm / eps, ls[sd] / eps]); lin = np.zeros(nv)
    for s in sd: lin[sidx[s]] = uD[s]
    rq, cq, vq = list(range(nv)), list(range(nv)), list(qd)
    rb, cb, vb = [], [], []; Pm_all = []
    for j in range(len(X)):
        d = len(arms[j]); Pm = np.zeros((d, nv))     # outward interface fluxes q = Pm f
        for kk, (_, kind, idx, end) in enumerate(arms[j]):
            if kind == 'm': Pm[kk, idx] = 1.0 if end == 0 else -1.0
            elif idx in sidx: Pm[kk, sidx[idx]] = 1.0
        nz = np.nonzero(np.any(Pm != 0, axis=0))[0]; Ps = Pm[:d - 1][:, nz]
        Qj = Ps.T @ pat['C'][j] @ Ps
        rq += list(np.repeat(nz, len(nz))); cq += list(np.tile(nz, len(nz))); vq += list(Qj.ravel())
        rb += [j] * len(nz); cb += list(nz); vb += list(Pm.sum(axis=0)[nz]); Pm_all.append((Pm, nz))
    Q = coo_matrix((vq, (rq, cq)), shape=(nv, nv)).tocsr()
    Bc = coo_matrix((vb, (rb, cb)), shape=(len(X), nv)).tocsr()
    KKT = bmat([[Q, Bc.T], [Bc, None]]).tocsc()
    sol = spsolve(KKT, np.concatenate([lin, np.zeros(len(X))])); f = sol[:nv]
    bal = np.abs(Bc @ f).max() / np.abs(f).max()
    E_minus = float(2 * lin @ f - f @ (Q @ f))
    # ------------------ local indicators eta^2 = ||sigma - grad v||^2 ------------------
    eta_j = np.zeros(len(X))
    for j in range(len(X)):
        Pm, nz = Pm_all[j]; q = Pm @ f; lj = lam[off[j]:off[j + 1]]
        eta_j[j] = lj @ pat['Jp'][j] @ lj + q[:-1] @ pat['C'][j] @ q[:-1] - 2 * lj @ q
    eta_m = np.array([lm[e] / eps * (f[e] - eps * (lam[slot[('m', e, 1)]] - lam[slot[('m', e, 0)]]) / lm[e]) ** 2
                      for e in range(nm)])
    eta_s = np.array([ls[s] / eps * (f[sidx[s]] - eps * (u - lam[slot[('s', s, 0)]]) / ls[s]) ** 2 for s, u in uD.items()])
    return dict(E_minus=E_minus, E_plus=E_plus, balance_defect=float(bal), eta_j=eta_j,
                eta_sum=float(eta_j.sum() + eta_m.sum() + eta_s.sum()), eta_members=float(eta_m.sum() + eta_s.sum()),
                _fluxes=f, _Pm=[Pm for Pm, _ in Pm_all])


def kirchhoff(net, case, delta=0.0):
    """Graph model: node potentials, member conductance eps / l_eff, l_eff = centre-to-centre length
    minus delta*eps per junction end."""
    X, eps = net['X'], net['eps']; uD = dirichlet(net, case); n = len(X)
    r, c, v = [], [], []; rhs = np.zeros(n); const = 0.0
    for i, j in net['members']:
        g = eps / (np.linalg.norm(X[j] - X[i]) - 2 * delta * eps)
        r += [i, j, i, j]; c += [i, j, j, i]; v += [g, g, -g, -g]
    for s, u in uD.items():
        i, cpt, _ = net['stubs'][s]; g = eps / (np.linalg.norm(cpt - X[i]) - delta * eps)
        r.append(i); c.append(i); v.append(g); rhs[i] += g * u; const += g * u * u
    K = coo_matrix((v, (r, c)), shape=(n, n)).tocsc(); x = spsolve(K, rhs)
    return float(const - rhs @ x)



def describe(net):
    val = np.array([len(a) for a in net['arms']])
    angs = []
    for a in net['arms']:
        t = np.array([s[0] for s in a]); angs += list(np.diff(np.concatenate([t, [t[0] + 2 * np.pi]])))
    L = [np.linalg.norm(net['X'][j] - net['X'][i]) for i, j in net['members']]
    sides = [s for _, _, s in net['stubs']]
    return dict(junctions=len(net['X']), members=len(net['members']), terminals=len(net['stubs']),
                valence_hist={int(v): int((val == v).sum()) for v in np.unique(val)},
                min_angle_deg=float(np.rad2deg(min(angs))), length_range=[float(min(L)), float(max(L))],
                eps=net['eps'], slenderness=float(np.median(L) / net['eps']),
                terminals_per_side={s: sides.count(s) for s in 'LRBT'})



# ----------------------------------------------------------------------------------------------
# conforming patch problems
# ----------------------------------------------------------------------------------------------
def patch_outline(x, angs, r0, eps, a):
    """CCW boundary of the patch (core + arms of length a*eps): segments (start, end, kind) with
    kind = arm index for interfaces and -1 for walls; ring points (re-entrant corners)."""
    dirs = [np.array([np.cos(t), np.sin(t)]) for t in angs]
    V = []
    for d in dirs:
        n = rot(d)
        V.append((x + r0 * d - eps / 2 * n, x + r0 * d + eps / 2 * n))
    segs = []
    for k, d in enumerate(dirs):
        n = rot(d)
        lm = x + (r0 + a * eps) * d - eps / 2 * n
        lp = x + (r0 + a * eps) * d + eps / 2 * n
        nxt = V[(k + 1) % len(dirs)][0]
        segs += [(V[k][0], lm, -1), (lm, lp, k), (lp, V[k][1], -1), (V[k][1], nxt, -1)]
    ring = [p for pair in V for p in pair]
    return segs, ring, dirs


def patch_matrices(args):
    """J (d x d) and C ((d-1) x (d-1)) of the conforming patch problems, div residual bounds."""
    x, angs, r0, eps, a, k, maxh_rel, levels = args
    segs, ring, dirs = patch_outline(x, angs, r0, eps, a)
    p = fem.PolygonPatch2D(segs, k, k, maxh_rel * eps, [(q, q) for q in ring], levels,
                           radius=maxh_rel * eps)
    J = p.upper()
    C, div_l1 = p.lower()
    return J, C, div_l1, p.ndof_upper + p.ndof_lower


def compute_patches(net, a, k, maxh_rel, levels, pool=None):
    X, eps = net['X'], net['eps']
    jobs = [(X[j], np.array([t[0] for t in net['arms'][j]]), net['r0'][j], eps, a, k, maxh_rel,
             levels) for j in range(len(X))]
    res = pool.map(patch_matrices, jobs, chunksize=4) if pool else [patch_matrices(jb) for jb in jobs]
    return dict(Jp=[r[0] for r in res], C=[r[1] for r in res], div_l1=[r[2] for r in res],
                dofs=int(sum(r[3] for r in res)), a=a, k=k)


def bounds_with_correction(net, pat, case):
    """skeleton_bounds plus the rigorous correction of E^- for the (rounding-level) divergence
    residual of the patch fluxes: E >= E^-(sigma) - 2 max|g| ||div sigma||_{L1}."""
    r = skeleton_bounds(net, pat, case)
    corr = 0.0
    arms = net['arms']
    f = r.pop('_fluxes')
    for j in range(len(net['X'])):
        q = r['_Pm'][j] @ f
        corr += float(np.abs(q[:-1]) @ pat['div_l1'][j])
    r.pop('_Pm')
    r['div_correction'] = 2.0 * corr  # max|g| = 1
    r['E_minus'] -= r['div_correction']
    return r
