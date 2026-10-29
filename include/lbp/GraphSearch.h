// GraphSearch.h — the proof search on a kept graph G.
//
// Every function works on the paths of G only (relative dual feasibility): a dual π >= 0 is G-feasible
// when π·a <= 1 for every path a of G (with the node's caps), and the reduced-cost test of Corollary 5 / with F, B
// the longest paths within G removes arcs that are on no path of an improving solution.
//
//  certifyGraph   p = floor(2^b y) (b = 52, lowered so that every path value stays below 2^59), U = max path p·a over G (one
// longest-path pass, exact), den = max(2^b, U): π_F = p / den is G-feasible exactly; D = Σ p_i d̄_i
//                 and thr = D - (T - 1) den: an improving pattern has π_F·a >= 1 - β, i.e. p·a >= thr (exact integers).
// filterGraph keep an arc iff F(tail) + val(e) + B(head) >= thr (F, B in G with the profits p): relative to G.
//  graphCoverage  a type with d̄ > 0 and no usable arc, or T k_max < d̄: no improving solution uses only paths of G.
// fixingLpGraph the fixing LP (D_S) of with the dual constraints of the paths of G only:
//                 column generation of (P_S) with the DAG pricer (exact at 52 bits: the pricing pass is the certificate) or
//                 the compact potential LP (fixlp = compact): max Σ_{a∈S} g_a (1 - π·a) s.t. f(source) = 0,
//                 f(head) >= f(tail) + p_e(π) on every arc, f(terminal) <= 1, d̄·π >= T - margin·ε, π >= 0.
// arcTest the exact arc test of for a list of item arcs: one LP in (π, f, b) over G built once, the
//                 objective changed per arc (warm start); θ* > 1e-9 -> the LP's π is certified (certifyGraph) and the arc is
//                 removed iff the exact integer test removes it.
//  arcFlowGraph   the arc-flow LP (in process) or IP (forked, killed at its deadline) over G: verdicts as graphFinish.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lbp/GraphFinish.h"
#include "lbp/GraphPricer.h"
#include "lbp/Instance.h"
#include "lbp/Pricer.h"

namespace lbp::bp {

struct GraphCert {
  bool ok = false;
  std::vector<int64_t> p;
  int bits = 52;
  int64_t U = 0, den = 0, thr = 0;
  long double dpi = 0;   // d̄·π_F
  double beta = 0;       // T - d̄·π_F
  std::vector<double> piF;
};
GraphCert certifyGraph(const cg::KeptGraph &, const std::vector<int64_t> &cap, const std::vector<int64_t> &rhs, const std::vector<double> &y,
                       int64_t T);

// the arcs of G kept by the integer test (profits p, threshold thr, caps); removed = item arcs removed
cg::KeptGraph filterGraph(const cg::KeptGraph &, const std::vector<int64_t> &p, const std::vector<int64_t> &cap, int64_t thr,
                          int64_t *removed = nullptr);
// the same with a real dual y (dual feasible over the node's paths of G), β and the positive row-dual part folded in:
// p = floor(2^30 y), thr = floor(2^30 (1 - β - rowPlus)) - N_max (a superset)
cg::KeptGraph filterGraphReal(const Instance &, const cg::KeptGraph &, const std::vector<double> &y, double beta, double rowPlus,
                              const std::vector<int64_t> &cap, int64_t *removed = nullptr);
// false: some type with d̄ > 0 cannot be covered by T paths of G (no improving solution over G)
bool graphCoverage(const cg::KeptGraph &, const std::vector<int64_t> &rhs, const std::vector<int64_t> &cap, int64_t T, bool equality);
// item-arc flows of a fractional solution over paths of G (each path walked through G); flow[e] for the arcs of G
std::vector<double> arcFlows(const cg::KeptGraph &, const std::vector<std::vector<int32_t>> &paths, const std::vector<double> &w);

struct GFixLpInput {
  std::vector<int64_t> rhs, cap;
  int64_t T = 0;
  double eps = 1e-6, margin = 0.5;
  std::vector<std::vector<int32_t>> S;   // support (paths of G) and weights
  std::vector<double> g;
  std::vector<std::vector<int32_t>> *cols = nullptr;   // initial / kept (P_S) columns (CG form)
  size_t max_cols_keep = 20000;
  bool compact = false;
  double deadline = 0;                   // steady clock
  long max_iters = 100000;
  int max_polish = 200;
  cg::PricerOptions po;
};
struct GFixLpResult {
  std::string status = "error";          // ok | limit | infeasible-dual | error
  bool stopped = false;                  // the column generation stopped at its deadline (not converged)
  GraphCert cert;
  double obj = 0, rc_max = 0, rc_mean = 0;
  long iters = 0, cols_added = 0, pricing_calls = 0;
  double t = 0, t_pricing = 0;
};
GFixLpResult fixingLpGraph(const Instance &, std::shared_ptr<const cg::KeptGraph>, const GFixLpInput &);

struct ArcTestResult {
  std::string status = "error";          // ok | limit | error
  int tested = 0, removable = 0;         // arcs tested; arcs with certified removal
  std::vector<double> theta;             // θ* per tested arc (-inf: LP not solved)
  std::vector<GraphCert> certs;          // per removable arc: the certified dual
  double t = 0;
  long lp_iters = 0;
};
// arcs: indices into G.arcs (item arcs)
// ipm: HiGHS interior point without crossover per arc (the exact certificate makes an inexact π acceptable); else the simplex,
// warm-started across the arcs (objective changes only)
ArcTestResult arcTest(const cg::KeptGraph &, const std::vector<int64_t> &rhs, const std::vector<int64_t> &cap, int64_t T,
                      const std::vector<int32_t> &arcs, double deadline, double perLpTime, bool ipm = true);

// the arc-flow model over G: stage "lp" (in process; GfResult: lp-infeasible | lp-ok with paths / path_w | lp-limit) or "ip"
// (forked: infeasible | optimal | limit-inc | limit, bins); coverage first (verdict coverage)
GfResult arcFlowGraph(const Instance &, const cg::KeptGraph &, const std::vector<int64_t> &rhs, const std::vector<int64_t> &cap, int64_t T,
                      bool equality, const std::string &stage, double time, long presolveMax = 20000, long maxPaths = 20000);

// subset-row cuts (u = 1/2) violated by a fractional solution: complete enumeration of the triples of types in
// the fractional support (types of the columns with fractional value), lhs = Σ_a x_a floor(½ Σ_{i∈S} a_i), rhs =
// floor(½ Σ_{i∈S} d̄_i); a triple is evaluated exactly only when the upper bound Σ_pairs P_ij + Σ_i H_i exceeds rhs
// (P_ij = Σ x_a [a_i >= 1][a_j >= 1], H_i = Σ x_a floor(a_i / 2); floor((x+y+z)/2) <= floor(x/2)+floor(y/2)+floor(z/2)+pairs).
// Returns at most maxCuts cuts with violation > tol, most violated first, none already in `existing`.
struct SepCut {
  cg::SrRow cut;
  double viol = 0;
};
struct SepStats {
  long types = 0, triples = 0, evaluated = 0, violated = 0;
  long sets45 = 0, violated4 = 0, violated5 = 0;   // sets of size 4 / 5 evaluated, violated cuts by size
  long long work45 = 0;                            // N1: candidate 4 / 5-sets generated by the complete pass
  bool capped45 = false;                           // N1: the complete pass stopped at its work cap
  bool timeout = false;
  double t = 0;
};
std::vector<SepCut> separateTriples(const std::vector<std::pair<std::vector<int32_t>, double>> &sol, const std::vector<int64_t> &rhs, int maxCuts,
                                    const std::vector<cg::SrRow> &existing, double deadline, double tol = 1e-6, SepStats *st = nullptr);
// the triples above plus rank-1 cuts of size 4 (u = (⅔, ⅓, ⅓, ⅓), every rotation) and 5 (u = ⅓ each) over the
// fractional support's types: lhs = Σ_a x_a floor(u·a_S), rhs = floor(u·d̄_S). The 4- and 5-sets are enumerated around each
// anchor type t among its `nbr` strongest co-occurring types (weight Σ x_a over the fractional columns holding both): a cut is
// found when one of its types shares a fractional column with each of the others (a heuristic restriction — the triples stay a
// complete enumeration). sizes = 3 (triples only) | 345. At most maxCuts cuts, most violated first, none already in `existing`.
// N1 (complete45 > 0): after that pass, every 4- / 5-set made of an anchor and types that share a fractional column with it
// (the anchor's whole co-occurrence neighbourhood, strongest first), each set generated once — by its first member (in support order)
// that co-occurs with all the others — and skipped when the first pass evaluated it; at most complete45 candidate sets per call
// (SepStats::capped45). The union is a superset of the first pass's cuts.
std::vector<SepCut> separateRank1(const std::vector<std::pair<std::vector<int32_t>, double>> &sol, const std::vector<int64_t> &rhs, int maxCuts,
                                  const std::vector<cg::SrRow> &existing, double deadline, int sizes = 345, double tol = 1e-6, SepStats *st = nullptr,
                                  int nbr = 12, long long complete45 = 0);

}  // namespace lbp::bp
