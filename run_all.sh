#!/bin/sh
# Reproduce all results and figures. Single-threaded runs; about 3-4 h on one fast core
# (FE3 uses a process pool, see its first argument). Requires the Python packages of
# requirements.txt and HyperHDG in external/ (scripts/get_hyperhdg.sh).
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY=${PYTHON:-python3}
# tests
$PY tests/test_conventions.py
$PY tests/test_patch_exact.py
$PY tests/test_tjunction.py
$PY tests/test_fem.py
$PY tests/test_fem2d.py
# hybrid discretization (HyperHDG): Experiments 1-4
$PY experiments/ex1_junctions_2d.py
$PY experiments/ex2_discrete_2d.py
$PY experiments/ex3_manhattan_2d.py
$PY experiments/ex4_junctions_3d.py
# conforming finite elements (NGSolve): FE1-FE4
$PY experiments/fe1_junctions_2d.py
$PY experiments/fe2_discrete_2d.py
$PY experiments/fe3_random_2d.py 4
$PY experiments/fe4_junctions_3d.py A
$PY experiments/fe4_junctions_3d.py B
# figures, tables, summary
$PY experiments/make_figures.py
$PY experiments/summary.py
