// HyperHDG driver for the skeleton bounds of thin networks.
//
// The mesh of one junction patch (or of a whole network) is a set of axis-aligned boxes, read
// from a HyperHDG .geo file whose faces are all of type 0. HyperHDG's LDG-H local solver
// (LocalSolver::Diffusion, unit diffusion, no source) then gives
//   - the condensed (trace-to-flux) matrix K of the patch, in which every face trace is free, and
//   - for given face traces lambda, the local LDG-H solutions (flux q_h and potential u_h) in the
//     tensorial orthonormal Legendre basis of each box.
// Boundary conditions (constant traces on interfaces and Dirichlet faces, prescribed normal
// fluxes) are imposed on K by the Python scripts, which also reconstruct admissible fields.
//
// Usage:
//   hhdg_driver_d<D>_k<K> assemble <mesh.geo> <out_prefix>
//       writes <out_prefix>.coo (uint64 n_dofs, uint64 n_entries, then uint32 rows, uint32 cols,
//       float64 values; the entries of hyperedge e are the block e * n_loc^2 .. (e+1) * n_loc^2,
//       column-major, so rows[e * n_loc^2 + i] is the i-th local dof of hyperedge e)
//   hhdg_driver_d<D>_k<K> local <mesh.geo> <traces.bin> <out.bin>
//       traces.bin: uint64 n_rhs, uint64 n_dofs, float64 [n_rhs][n_dofs]
//       out.bin:    uint64 n_rhs, uint64 n_edges, uint64 n_loc_dofs,
//                   float64 [n_rhs][n_edges][n_loc_dofs] (coefficients of q_1..q_d, u)
#include <HyperHDG/geometry/file.hxx>
#include <HyperHDG/global_loop/generic.hxx>
#include <HyperHDG/local_solver/diffusion_ldgh.hxx>
#include <HyperHDG/node_descriptor/file.hxx>
#include <HyperHDG/topology/file.hxx>

#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifndef DIM
#define DIM 2
#endif
#ifndef DEG
#define DEG 2
#endif

// Unit diffusion, no source, no boundary types: every face is a trace unknown.
template <unsigned int space_dimT, typename param_float_t = double>
struct SkeletonParameters
{
  static constexpr std::array<unsigned int, 0U> dirichlet_nodes{};
  static constexpr std::array<unsigned int, 0U> neumann_nodes{};
  static constexpr bool constant_coefficients = true;
  static param_float_t diffusion_coeff(const Point<space_dimT, param_float_t>&,
                                       const param_float_t = 0.)
  {
    return 1.;
  }
  static param_float_t inverse_diffusion_coeff(const Point<space_dimT, param_float_t>&,
                                               const param_float_t = 0.)
  {
    return 1.;
  }
  static param_float_t right_hand_side(const Point<space_dimT, param_float_t>&,
                                       const param_float_t = 0.)
  {
    return 0.;
  }
  static param_float_t dirichlet_value(const Point<space_dimT, param_float_t>&,
                                       const param_float_t = 0.)
  {
    return 0.;
  }
  static param_float_t neumann_value(const Point<space_dimT, param_float_t>&,
                                     const param_float_t = 0.)
  {
    return 0.;
  }
  static param_float_t analytic_result(const Point<space_dimT, param_float_t>&,
                                       const param_float_t = 0.)
  {
    return 0.;
  }
};

template <unsigned int space_dimT, typename param_float_t = double>
using Params = SkeletonParameters<space_dimT, param_float_t>;

using Solver = LocalSolver::Diffusion<DIM, DEG, 2 * DEG + 2, Params, double>;
using Loop = GlobalLoop::Generic<Topology::File<DIM, DIM>,
                                 Geometry::File<DIM, DIM>,
                                 NodeDescriptor::File<DIM, DIM>,
                                 Solver>;

static constexpr unsigned int n_loc = Loop::n_loc;
static constexpr unsigned int n_loc_dofs = (DIM + 1) * Solver::n_glob_dofs_per_node() * (DEG + 1);

template <class T>
static void write_vec(std::ofstream& out, const std::vector<T>& v)
{
  out.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * sizeof(T)));
}

static int assemble(const std::string& geo, const std::string& prefix)
{
  Loop hdg(geo, 1.);  // tau = 1
  const std::size_t n = hdg.n_triplets(false);
  std::vector<std::uint32_t> rows(n), cols(n);
  std::vector<double> vals(n);
  hdg.assemble(Loop::Args(), false, rows, cols, vals);
  std::ofstream out(prefix + ".coo", std::ios::binary);
  const std::uint64_t header[2] = {(std::uint64_t)hdg.size_of_system(), (std::uint64_t)n};
  out.write(reinterpret_cast<const char*>(header), sizeof(header));
  write_vec(out, rows);
  write_vec(out, cols);
  write_vec(out, vals);
  std::cout << "dofs " << hdg.size_of_system() << " edges " << hdg.n_hyEdges() << " n_loc "
            << n_loc << " n_loc_dofs " << n_loc_dofs << std::endl;
  return 0;
}

static int local(const std::string& geo, const std::string& traces, const std::string& outname)
{
  // Iterate over HyperHDG's hypergraph directly: every local LDG-H matrix is assembled and
  // factorized once (LocalOperator::Factored) and applied to the traces of all right-hand sides.
  // Dofs of hypernode n are n * n_glob_dofs_per_node() + j (checked in tests/).
  Solver solver(1.);
  Loop::HyperGraphT graph(geo);
  std::ifstream in(traces, std::ios::binary);
  std::uint64_t header[2];
  in.read(reinterpret_cast<char*>(header), sizeof(header));
  const std::uint64_t n_rhs = header[0], n_dofs = header[1];
  if (n_dofs != graph.n_global_dofs())
  {
    std::cerr << "trace vector has wrong size" << std::endl;
    return 1;
  }
  std::vector<double> x(n_rhs * n_dofs);
  in.read(reinterpret_cast<char*>(x.data()), (std::streamsize)(x.size() * sizeof(double)));
  const std::uint64_t n_edges = graph.n_hyEdges();
  constexpr unsigned int ndpn = Solver::n_glob_dofs_per_node();
  std::vector<double> coeffs(n_rhs * n_edges * n_loc_dofs);
  const Loop::Args args;
  for (std::uint64_t e = 0; e < n_edges; ++e)
  {
    auto edge = graph[(unsigned int)e];
    const auto nodes = edge.topology.get_hyNode_indices();
    const auto op = LocalOperator::Factored::make(solver, edge, GlobalLoop::Stiffness{}, args);
    for (std::uint64_t r = 0; r < n_rhs; ++r)
    {
      SmallVec<n_loc, double> lambda;
      for (unsigned int f = 0; f < 2 * DIM; ++f)
        for (unsigned int j = 0; j < ndpn; ++j)
          lambda[f * ndpn + j] = x[r * n_dofs + (std::uint64_t)nodes[f] * ndpn + j];
      const SmallVec<n_loc_dofs, double> c = op.local_solution(solver, edge, lambda, args);
      for (unsigned int i = 0; i < n_loc_dofs; ++i)
        coeffs[(r * n_edges + e) * n_loc_dofs + i] = c[i];
    }
  }
  std::ofstream out(outname, std::ios::binary);
  const std::uint64_t out_header[3] = {n_rhs, n_edges, (std::uint64_t)n_loc_dofs};
  out.write(reinterpret_cast<const char*>(out_header), sizeof(out_header));
  write_vec(out, coeffs);
  return 0;
}

int main(int argc, char** argv)
{
  if (argc >= 4 && std::string(argv[1]) == "assemble")
    return assemble(argv[2], argv[3]);
  if (argc >= 5 && std::string(argv[1]) == "local")
    return local(argv[2], argv[3], argv[4]);
  std::cerr << "usage: " << argv[0] << " assemble <geo> <prefix> | local <geo> <traces> <out>"
            << std::endl;
  return 2;
}
