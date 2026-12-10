# Numerical experiments for "Skeleton Approximation and Energy Bounds for Thin Networks"

Code for the numerical experiments of the article by M. Dwivedi and A. Rupp: guaranteed two-sided
energy bounds for network models of thin structures, computed with two independent backends:

* **conforming finite elements** (NGSolve): exactly the discrete spaces of Section 2.4 of the
  article, continuous `P_k` potentials and divergence-free `RT_m` fluxes (experiments `fe1`-`fe4`,
  reported in Section 4);
* **hybrid discretization** (HyperHDG, LDG-H) followed by a reconstruction of admissible fields
  (experiments `ex1`-`ex4`, Section 4.6); they serve as independent references.

Both feed the same skeleton problems (`src/networks.py`, `src/random_networks.py`); by Theorem 3.1
every computed bound is guaranteed, up to floating-point rounding.

## Installation

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # numpy, scipy, matplotlib, ngsolve
scripts/get_hyperhdg.sh                                              # HyperHDG, only for ex1-ex4
```

The HyperHDG driver (`src/hhdg_driver.cxx`) is compiled on first use with a C++20 compiler and
LAPACK (Accelerate on macOS); no CMake or Cython is needed.

## Reproducing the results

```sh
PYTHON=.venv/bin/python ./run_all.sh
```

runs the tests, all experiments, and writes the results (JSON, LaTeX tables, `summary.json`) to
`results/` and the figures to `figures/`. All runs are single-threaded (`OMP_NUM_THREADS=1`); the
complete set takes a few hours on one core, and the largest 3D patches need up to 6 GB of memory.
Individual experiments can be run separately, e.g. `.venv/bin/python experiments/fe1_junctions_2d.py`.

| Script | Content |
|---|---|
| `experiments/fe1_junctions_2d.py` | 2D L, T and X junctions, `k = m = 6`: bounds, efficiency, decay in the arm length |
| `experiments/fe2_discrete_2d.py` | T junction on quasi-uniform meshes, `m = k = 1..4` and `m = k-1`: robustness of the discrete bounds |
| `experiments/fe3_random_2d.py` | random planar networks with 70-908 different junctions, `P_2`/`RT_2` |
| `experiments/fe4_junctions_3d.py` | 3D corner, T and six-member cross: A (isotropic meshes), B (robustness, `k = m = 1..3`), C (graded meshes, decay) |
| `experiments/ex1`-`ex4` | the same questions with LDG-H (HyperHDG) and reconstructed admissible fields, incl. networks with up to 1024 junctions |
| `experiments/make_figures.py`, `make_tables_fe.py`, `summary.py` | figures, LaTeX tables and key numbers |

## Layout

| Path | Content |
|---|---|
| `src/fem.py`, `src/fem_patchlib.py` | conforming backend (NGSolve): patch matrices `J`, `C`, meshes, full-domain brackets |
| `src/hhdg_driver.cxx`, `src/hhdg.py`, `src/fields.py`, `src/patch.py`, `src/patchlib.py` | hybrid backend (HyperHDG): condensed LDG-H systems, reconstruction of admissible fields |
| `src/networks.py`, `src/random_networks.py` | networks, skeleton problems, Kirchhoff graph model |
| `tests/` | HyperHDG conventions; exactness on straight bars and enclosure checks for both backends |
| `scripts/get_hyperhdg.sh` | fetches HyperHDG at the commit used (`4112ebd`); alternatively a git submodule in `external/HyperHDG` |

## Citing

Please cite the article (see `CITATION.cff`). The hybrid backend uses HyperHDG
(A. Rupp, M. Gahn, G. Kanschat, ESAIM: M2AN 56 (2022), doi:10.1051/m2an/2022011); the conforming
backend uses NGSolve and Netgen (J. Schöberl, Comput. Vis. Sci. 1 (1997); ASC Report 30/2014).

## Licence

See `LICENSE`.
