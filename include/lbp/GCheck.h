// GCheck.h — the engine's certified search restricted to a fixed graph.
//
// Question: is there a multiset of at most T paths of G (each a pattern with counts <= cap) covering the demands d̄?
// (At σ = 0 every such cover is exact and every path full, so the covering form equals the arc-flow IP's equality form.)
// Depth-first branch-and-price on G only: the restricted master over the paths of G priced by the exact DAG
// pass, Ryan-Foster pair rows and count rows. A node closes only by a certified bound
// ceil(LB) > T (Farley with the exact pricing pass) or a verified Farkas certificate; an integral LP solution with <= T
// paths is a cover (verdict feasible). No MIP anywhere.
//   infeasible  every node closed with a certificate: no cover with <= T paths (the claim of a graph-IP closure holds)
//   feasible    a cover with <= T paths of G (bins): a graph-IP closure claiming infeasibility was wrong
//   limit       the time limit
//   unresolved  a node could be neither closed nor branched on (integral without a certificate, or no fractional row)
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lbp/ColGen.h"
#include "lbp/GraphPricer.h"
#include "lbp/Instance.h"

namespace lbp::bp {

struct GCheckResult {
  std::string verdict = "limit";
  long nodes = 0, bound_closures = 0, farkas_closures = 0, max_depth = 0, cg_iters = 0;
  double t = 0;
  std::vector<std::vector<int32_t>> bins;   // feasible: the cover
};

GCheckResult gcheck(const Instance &, std::shared_ptr<const cg::KeptGraph> G, const std::vector<int64_t> &rhs, const std::vector<int64_t> &cap,
                    int64_t T, double timeLimit, const cg::CgOptions &base);

// the dump of one graph-IP closure: instance path, rhs, cap, T, graph file next to it (PATH.graph)
bool gcheckSave(const std::string &path, const std::string &instancePath, const std::vector<int64_t> &rhs, const std::vector<int64_t> &cap,
                int64_t T, const cg::KeptGraph &G);
bool gcheckLoad(const std::string &path, std::string &instancePath, std::vector<int64_t> &rhs, std::vector<int64_t> &cap, int64_t &T,
                cg::KeptGraph &G);

}  // namespace lbp::bp
