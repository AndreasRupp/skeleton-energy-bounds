"""Box meshes, HyperHDG calls and the Legendre basis used by HyperHDG.

A BoxMesh is a conforming mesh of axis-aligned boxes cut from a tensorial background grid. It is
written as a HyperHDG .geo file (all faces of type 0, so that every face trace is an unknown of
the condensed LDG-H system); HyperHDG assembles the condensed matrix and returns the local LDG-H
solutions, see hhdg_driver.cxx.

Conventions of HyperHDG (verified in tests/test_conventions.py):
  - the 2^d corners of a box are listed lexicographically, the first coordinate running fastest;
  - face 2*i + s of a box is the face xi_i = s (s = 0, 1) in reference coordinates;
  - shape functions are tensor products of the Legendre polynomials orthonormal on [0, 1],
    the first coordinate running fastest; face functions use the remaining coordinates in
    increasing order;
  - the local coefficient vector holds q_1, ..., q_d, u, each with (k+1)^d coefficients.
"""

import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
HYPERHDG = ROOT / "external" / "HyperHDG"
BUILD = ROOT / "build"
MESHES = ROOT / "meshes"


# --------------------------------------------------------------------------------------------
# Legendre polynomials orthonormal on [0, 1]
# --------------------------------------------------------------------------------------------
def legendre(n_max, t):
    """Values L_0..L_n_max at points t (array), L_n(t) = sqrt(2n+1) P_n(2t-1)."""
    t = np.asarray(t, dtype=float)
    x = 2.0 * t - 1.0
    P = np.zeros((n_max + 1,) + t.shape)
    P[0] = 1.0
    if n_max >= 1:
        P[1] = x
    for n in range(1, n_max):
        P[n + 1] = ((2 * n + 1) * x * P[n] - n * P[n - 1]) / (n + 1)
    scale = np.sqrt(2 * np.arange(n_max + 1) + 1.0).reshape((-1,) + (1,) * t.ndim)
    return P * scale


def legendre_derivative(n_max, t):
    """Derivatives d/dt of L_0..L_n_max (orthonormal on [0,1]) at points t."""
    t = np.asarray(t, dtype=float)
    x = 2.0 * t - 1.0
    P = np.zeros((n_max + 2,) + t.shape)
    dP = np.zeros((n_max + 1,) + t.shape)
    P[0] = 1.0
    if n_max >= 1:
        P[1] = x
    for n in range(1, n_max):
        P[n + 1] = ((2 * n + 1) * x * P[n] - n * P[n - 1]) / (n + 1)
    for n in range(1, n_max + 1):
        dP[n] = n * P[n - 1] + x * dP[n - 1]
    scale = np.sqrt(2 * np.arange(n_max + 1) + 1.0).reshape((-1,) + (1,) * t.ndim)
    return 2.0 * dP * scale


def gauss_legendre_01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def gauss_lobatto_01(n):
    """n >= 2 Gauss-Lobatto points on [0, 1]."""
    if n == 2:
        return np.array([0.0, 1.0])
    # interior points: roots of P'_{n-1}
    c = np.zeros(n)
    c[-1] = 1.0
    interior = np.polynomial.legendre.legroots(np.polynomial.legendre.legder(c))
    x = np.concatenate([[-1.0], np.sort(interior), [1.0]])
    return 0.5 * (x + 1.0)


# --------------------------------------------------------------------------------------------
# Box meshes
# --------------------------------------------------------------------------------------------
class BoxMesh:
    """Conforming mesh of boxes: the cells of a tensorial grid whose centres satisfy inside().

    Attributes
      d            dimension
      lo, hi       (n_el, d) lower and upper corners
      faces        (n_el, 2d) face ids, face 2i+s at xi_i = s
      face_center  (n_faces, d), face_dir (n_faces,), face_area (n_faces,)
      face_owner   (n_faces, 2) element ids (-1 if boundary), face_boundary (n_faces,) bool
    """

    def __init__(self, breakpoints, inside):
        self.d = d = len(breakpoints)
        self.breakpoints = [np.asarray(b, dtype=float) for b in breakpoints]
        n = [len(b) - 1 for b in self.breakpoints]
        grids = np.meshgrid(*[np.arange(m) for m in n], indexing="ij")
        idx = np.stack([g.ravel(order="F") for g in grids], axis=1)  # first index fastest
        centers = np.stack(
            [0.5 * (self.breakpoints[i][idx[:, i]] + self.breakpoints[i][idx[:, i] + 1])
             for i in range(d)], axis=1)
        keep = inside(centers)
        idx = idx[keep]
        self.cell_index = idx
        self.lo = np.stack([self.breakpoints[i][idx[:, i]] for i in range(d)], axis=1)
        self.hi = np.stack([self.breakpoints[i][idx[:, i] + 1] for i in range(d)], axis=1)
        self.n_el = len(idx)

        # faces: key (direction, integer grid position along direction, cell index in others)
        face_ids = {}
        faces = np.empty((self.n_el, 2 * d), dtype=np.int64)
        owner = []
        for e in range(self.n_el):
            for i in range(d):
                for s in (0, 1):
                    key = (i,) + tuple(idx[e, j] + (s if j == i else 0) for j in range(d))
                    f = face_ids.get(key)
                    if f is None:
                        f = len(face_ids)
                        face_ids[key] = f
                        owner.append([e, -1])
                    else:
                        owner[f][1] = e
                    faces[e, 2 * i + s] = f
        self.faces = faces
        self.n_faces = len(face_ids)
        self.face_owner = np.array(owner, dtype=np.int64)
        self.face_boundary = self.face_owner[:, 1] < 0
        keys = np.empty((self.n_faces, d + 1), dtype=np.int64)
        for key, f in face_ids.items():
            keys[f] = key
        self.face_dir = keys[:, 0]
        center = np.empty((self.n_faces, d))
        area = np.ones(self.n_faces)
        for j in range(d):
            b = self.breakpoints[j]
            pos = keys[:, j + 1]
            on = self.face_dir == j
            center[on, j] = b[pos[on]]
            off = ~on
            center[off, j] = 0.5 * (b[pos[off]] + b[np.minimum(pos[off] + 1, len(b) - 1)])
            area[off] *= b[np.minimum(pos[off] + 1, len(b) - 1)] - b[pos[off]]
        self.face_center = center
        self.face_area = area

    @property
    def volume(self):
        return np.prod(self.hi - self.lo, axis=1)

    # ----------------------------------------------------------------------------------------
    def write_geo(self, path):
        d = self.d
        # unique corner points
        corners = []
        for c in range(2 ** d):
            bits = [(c >> i) & 1 for i in range(d)]  # first coordinate fastest
            corners.append(np.where(np.array(bits, dtype=bool), self.hi, self.lo))
        corners = np.stack(corners, axis=1)  # (n_el, 2^d, d)
        flat = corners.reshape(-1, d)
        key = np.round(flat * 1e9).astype(np.int64)
        uniq, inverse = np.unique(key, axis=0, return_inverse=True)
        inverse = inverse.reshape(self.n_el, 2 ** d)
        points = np.empty((len(uniq), d))
        points[inverse.ravel()] = flat
        lines = [
            "# Box mesh written by preprint_numerics/src/hhdg.py",
            f"Space_Dim     = {d};",
            f"HyperEdge_Dim = {d};",
            f"N_Points      = {len(points)};",
            f"N_HyperNodes  = {self.n_faces};",
            f"N_HyperEdges  = {self.n_el};",
            "POINTS:",
        ]
        lines += [" ".join(f"{v:.17g}" for v in p) for p in points]
        lines.append("HYPERNODES_OF_HYPEREDGES:")
        lines += [" ".join(str(v) for v in row) for row in self.faces]
        lines.append("TYPES_OF_HYPERFACES:")
        zeros = " ".join(["0"] * (2 * d))
        lines += [zeros] * self.n_el
        lines.append("POINTS_OF_HYPEREDGES:")
        lines += [" ".join(str(v) for v in row) for row in inverse]
        Path(path).write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------------
# HyperHDG driver
# --------------------------------------------------------------------------------------------
def driver(d, k):
    BUILD.mkdir(parents=True, exist_ok=True)
    exe = BUILD / f"hhdg_driver_d{d}_k{k}"
    src = ROOT / "src" / "hhdg_driver.cxx"
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        H = HYPERHDG
        # compiler from $CXX (default clang++ on macOS, g++ elsewhere); LAPACK from Accelerate
        # on macOS, from liblapack/libblas elsewhere
        cxx = os.environ.get("CXX", "clang++" if sys.platform == "darwin" else "g++")
        lapack = ["-framework", "Accelerate"] if sys.platform == "darwin" else ["-llapack", "-lblas"]
        cmd = [cxx, "-std=c++20", "-O2", "-DNDEBUG", f"-DDIM={d}", f"-DDEG={k}",
               f"-I{H}/include", f"-I{H}",
               f"-I{H}/submodules/tensor_product_polynomials.git/include",
               f"-I{H}/submodules/tensor_product_chain_complex.git/include",
               str(src), *lapack, "-o", str(exe)]
        subprocess.run(cmd, check=True)
    return exe


class HDGSystem:
    """Condensed LDG-H system of a BoxMesh, assembled by HyperHDG."""

    def __init__(self, mesh, k, name, workdir=None):
        self.mesh, self.k, self.d = mesh, k, mesh.d
        self.workdir = Path(workdir or MESHES)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.geo = self.workdir / f"{name}.geo"
        mesh.write_geo(self.geo)
        self.exe = driver(self.d, k)
        prefix = self.workdir / name
        subprocess.run([str(self.exe), "assemble", str(self.geo), str(prefix)], check=True,
                       stdout=subprocess.DEVNULL)
        coo = Path(str(prefix) + ".coo")
        raw = coo.read_bytes()
        coo.unlink()  # intermediate file (can be large); the matrix is kept in memory
        n_dofs, n_ent = struct.unpack("QQ", raw[:16])
        off = 16
        rows = np.frombuffer(raw, np.uint32, n_ent, off); off += 4 * n_ent
        cols = np.frombuffer(raw, np.uint32, n_ent, off); off += 4 * n_ent
        vals = np.frombuffer(raw, np.float64, n_ent, off)
        self.n_dofs = int(n_dofs)
        self.K = sp.coo_matrix((vals, (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
        self.K.sum_duplicates()
        self.ndpn = (k + 1) ** (self.d - 1)  # dofs per face
        n_loc = 2 * self.d * self.ndpn
        block = n_loc * n_loc
        # local dofs of every hyperedge, in HyperHDG's order (face-major)
        self.edge_dofs = np.asarray(rows).reshape(mesh.n_el, block)[:, :n_loc].astype(np.int64)
        # dofs of every face (face ids of the mesh)
        self.face_dofs = np.empty((mesh.n_faces, self.ndpn), dtype=np.int64)
        for f_loc in range(2 * self.d):
            self.face_dofs[mesh.faces[:, f_loc]] = \
                self.edge_dofs[:, f_loc * self.ndpn:(f_loc + 1) * self.ndpn]
        self.name = name

    def local_solutions(self, traces):
        """Local LDG-H coefficients (n_rhs, n_el, d+1, (k+1)^d) for traces (n_rhs, n_dofs)."""
        traces = np.atleast_2d(np.asarray(traces, dtype=float))
        tin = self.workdir / f"{self.name}_traces.bin"
        tout = self.workdir / f"{self.name}_local.bin"
        with open(tin, "wb") as fh:
            fh.write(struct.pack("QQ", traces.shape[0], traces.shape[1]))
            fh.write(np.ascontiguousarray(traces).tobytes())
        subprocess.run([str(self.exe), "local", str(self.geo), str(tin), str(tout)], check=True)
        raw = tout.read_bytes()
        n_rhs, n_el, n_ld = struct.unpack("QQQ", raw[:24])
        c = np.frombuffer(raw, np.float64, n_rhs * n_el * n_ld, 24)
        os.remove(tin)
        os.remove(tout)
        return c.reshape(n_rhs, n_el, self.d + 1, (self.k + 1) ** self.d).copy()
