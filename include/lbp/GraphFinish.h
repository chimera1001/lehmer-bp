// GraphFinish.h — the graph enumeration finish.
//
// A node (or the root) is given by its residual demands d̄, caps and the number of bins T = UB - 1 - fixed an improving
// solution may use. Π is a list of members, processed in order on the same layered graph (kernels/graphknap; each member
// filters the graph the previous ones kept, which keeps a subset of the arc-wise intersection of and still
// every pattern of E(Π)):
//   σ-mode   π = w / M1 with the integer budget σ = M1 (UB - 1 - fixed) - residual load (Theorem 6): keep an arc iff some
// path through it has load >= M1 - σ (exact integers, two bitset passes);
//   value    a dual-feasible π >= 0 over the items (the Farley-scaled RMP duals), β = T - LB(π) where LB includes the
//            node's branching rows; a pattern of E has π·a >= 1 - β - P+ (P+ = the positive row-dual parts), so the
// integer test of with p_i = floor(2^30 π_i) and thr = floor(2^30 (1 - β - P+)) - N_max keeps a
//            superset of the arcs of every pattern of E(π) (rows and Ryan-Foster rules relaxed).
// The intersection stops once the kept item arcs are <= target. The arc-flow IP (Valério de Carvalho's
// model over the kept arcs; HiGHS MIP, presolve on): integer flows on the compressed arcs, conservation at every vertex,
// Σ_{arcs of type i} k x_e >= d̄_i (= d̄_i when equality, the σ = 0 mode of Theorem 6), source flow <= T, objective =
// source flow. The IP runs in a forked child process killed at its deadline + 1 s (HiGHS overruns its time limit inside
// long root LPs). Infeasible: the subtree contains no improving solution. A feasible flow decomposes into at most T paths
// (bins; over-coverage is not trimmed here). The node's branching rows are relaxed, so every IP solution is a packing.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "lbp/GraphPricer.h"
#include "lbp/Instance.h"
#include "lbp/LpBackend.h"

namespace lbp::bp {

struct GfMember {
  std::string name;              // sigma | rmp | ...
  bool load = false;             // σ-mode
  int64_t sigma = 0, m1 = 0;     // σ-mode: keep iff load >= m1 - sigma
  std::vector<double> pi;        // value mode (n, clipped at 0)
  double beta = 0, rowPlus = 0;  // value mode
  // exact integer value mode: keep iff the best path through the arc has
  // p_int·a >= thr_int (no scaling slack; Fixing.h builds p_int and thr_int)
  std::vector<int64_t> p_int;
  int64_t thr_int = 0;
};

struct GfInput {
  std::vector<int64_t> rhs, cap;   // residual demands, caps (n)
  int64_t T = 0;                   // bins allowed
  bool equality = false;           // coverage rows '=' (σ = 0)
  std::vector<GfMember> members;
  long target = 200000;            // stop the intersection at kept item arcs <= target
  double time = 60;                // kernel time, all members together (s)
  double ip_time = 60;             // IP time limit (s)
  long ip_max_arcs = 2000000;      // no IP above this many compressed arcs (verdict ip-size; HiGHS needs ~0.5 KB per arc:
                                   // 13 GB at 2.8e7 arcs, AI-1002 root)
  int64_t mem_bytes = 0;           // kernel memory cap per call (0 = 8 GiB)
  bool run_ip = true;
  // HiGHS MIP presolve up to this many compressed arcs (33 GB peak RSS with presolve on 1.3e6 arcs, AI-402 root;
  // 2.8 GB without; the rule for the enumeration IP is the same, 20 000 columns); < 0: never, huge: always
  long presolve_max_arcs = 20000;
  std::string ip_lp = "highs";     // backend of the arc-flow IP (HiGHS)
  // the IP runs only when the intersected graph has <= target kept item arcs (verdict skip-target);
  // the per-member sizes are in GfResult::stats / sizes()
  bool ip_only_at_target = true;
  // continue on the calling thread's current graph (kept by an earlier graphFinish call on the same instance and caps):
  // the members of this call filter it further; reuse_item_arcs / reuse_arcs_full = that call's counts
  bool reuse_graph = false;
  int64_t reuse_item_arcs = 0, reuse_arcs_full = 0;
  // apply every member even when the graph is already <= target
  bool force_members = false;
  // after the members (and the empty test): "ip" (above) | "lp": compress, the coverage test, then the arc-flow LP (the
  // relaxation of the IP, in-process HiGHS, lp_time s, only up to lp_max_arcs compressed arcs) and its flow decomposed
  // into paths (GfResult::paths / path_w, at most lp_max_paths) | "none": members only
  std::string stage = "ip";
  double lp_time = 60;
  long lp_max_arcs = 3000000;
  long lp_max_paths = 20000;
};


struct GfMemberStat {
  std::string name, status;        // ok | cap | limit | error | skipped
  int64_t item_arcs = -1;          // kept item arcs after this member
  double t = 0;
};

struct GfResult {
  std::string status = "error";    // ok | cap | limit | error (the graph)
  std::string verdict = "skip";    // infeasible | optimal | limit-inc | limit | skip-target | ip-size | empty | skip
                                   // | coverage (a type with d̄ > 0 cannot be covered by T bins of kept arcs: no improving solution)
                                   // | stage lp: lp-infeasible (the arc-flow LP with source flow <= T has no solution: no improving
                                   //   solution) | lp-ok | lp-limit | lp-size
  std::vector<GfMemberStat> stats;
  int64_t arcs_full = 0, item_arcs = -1, vertices = 0, carcs = 0;
  double t_graph = 0, t_ip = 0;
  bool killed = false;             // the IP's child process was killed at its deadline
  std::string sizes() const;       // "full:N;<member>:<kept item arcs>;..." (the log of revision (2))
  std::vector<std::vector<int32_t>> bins;   // the IP's flow decomposition (dense)
  double obj = -1;
  std::vector<std::vector<int32_t>> paths;  // stage lp: the LP flow decomposed into paths (patterns, dense) and their flows
  std::vector<double> path_w;
  double lp_obj = -1;
  double t_lp = 0;
};

GfResult graphFinish(const Instance &, const GfInput &);

// the calling thread's current graph (left by graphFinish / fixRounds with these caps) as a KeptGraph (one
// load-mode pass with threshold 0 compresses it); false on a kernel limit (memory, time) or an inconsistent graph
bool extractGraph(const Instance &, const std::vector<int64_t> &cap, int64_t memBytes, double time, cg::KeptGraph &G);

// the arc-flow model of graphFinish over given compressed
// arcs (vertex ids topological, source 0, terminal nv - 1); I: rhs, T, equality, times, presolve, lp_max_paths
GfResult graphArcFlow(const Instance &, const GfInput &I, const std::vector<cg::KeptGraph::Arc> &arcs, int64_t nv, bool lpStage);

// tests: the calling thread's current graph keeps arc (i, u, k) (layer i = type i; the graph of the last graphFinish call)
bool graphKept(const Instance &, int i, int64_t u, int64_t k);

// P1: a MIP (every column integer) in a forked child killed at limit + 1 s (the protocol of the arc-flow IP): rows (sense,
// rhs), columns (sparse over the rows, cost, upper bound). Returns the backend's status (Optimal / Limit with a feasible point in x;
// Infeasible; Error, also when killed: killed = true)
lp::Status forkedMip(int nrows, const std::vector<char> &sense, const std::vector<double> &rhs, const std::vector<lp::SparseCol> &cols,
                     const std::vector<double> &cost, const std::vector<double> &ubs, bool presolve, double limit, std::vector<double> &x,
                     bool &killed);

}  // namespace lbp::bp
