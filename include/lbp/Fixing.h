// Fixing.h — sub-optimal-dual arc fixing.
//
// fixingLP solves the fixing LP of for a support S with weights g at the target T:
//   (D_S)  max_{π >= 0} Σ_{a∈S} g_a (1 - π·a)   s.t.  π·a <= 1 for every pattern a of the node, d̄·π >= T - ε
// as the master-like LP (P_S) by column generation:
//   (P_S)  min Σ_a λ_a - (T - ε') μ   s.t.  A λ - d̄ μ >= -g_S,  λ, μ >= 0        (g_S = Σ_{a∈S} g_a a)
// (the extra column μ = (-d̄, cost -(T - ε')); μ <= 10^6 keeps the RMP bounded, an active bound means (D_S) is infeasible).
// Pricing is the node's exact pricer (cg::NodePricer without branching rows: bouknap split + combo, harvesting) over the
// node's pattern set {a <= cap, w·a <= c}, at the Wentges point α·centre + (1 - α)·π (mispricing falls back to π); the
// centre starts at the given point (the node's Farley-scaled duals) and moves to the best certified (D_S)-feasible point.
// ε' = margin·ε (default ε/2): the LP's duals have d̄·π = T - ε' at the optimum, and the certificate below costs a little of
// that margin. The final duals are certified exactly (Corollary 5 in integers): p_i = floor(2^b π_i) (b = 52, lowered so
// that Σ_i m_i p_i < 2^59 for the graph kernel), U = max_{a <= cap} p·a by an exact integer DP over the capacity,
// den = max(2^b, U); π_F = p / den is dual feasible for every pattern (π_F·a = p·a / den <= 1), d̄·π_F = D / den with
// D = Σ_i p_i d̄_i, and the budget is β = T - D / den. Accepted iff d̄·π_F >= T - ε; otherwise `infeasible-dual`.
// Arc fixing with π_F is exact in integers (without the N_max slack): an improving pattern has
// π_F·a >= 1 - β, i.e. p·a >= D - (T - 1) den = thr.
//
// fixRounds is the iteration of: G ← the members of `base` (σ-graph, RMP dual, cut dual); then up to `rounds` times:
// π ← fixingLP(S); G ← G ∩ G(π); G empty or an item type not coverable → closed; |G| <= target → arc-flow
// IP (verdict); else S ← the paths of the arc-flow LP over G (its infeasibility closes the node), stop when |G| shrank by
// less than `shrink` in the round. Every pattern of an improving solution of the node survives every round (Corollary 5).
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "lbp/GraphFinish.h"
#include "lbp/Instance.h"
#include "lbp/Pricer.h"

namespace lbp::bp {

struct FixLpInput {
  std::vector<int64_t> rhs, cap;              // residual demands d̄ and pattern caps (n)
  int64_t T = 0;
  double eps = 1e-6, margin = 0.5;
  std::vector<std::vector<int32_t>> S;        // support (dense) and weights g > 0
  std::vector<double> g;
  std::vector<std::vector<int32_t>> *cols = nullptr;   // initial RMP columns; the generated ones are appended (optional)
  size_t max_cols_keep = 20000;               // cap on *cols growth
  std::vector<double> centre;                 // Wentges centre (n) or empty
  double alpha = 0.5;
  double deadline = 0;                        // steady clock (cg::steadyNow); 0 = none
  long max_iters = 100000;
  int max_polish = 200;                       // exact-pricing polish iterations after convergence (Fixing.cpp)
  cg::PricerOptions po;                       // exact pricer options (split, harvest, eps)
};

struct FixLpResult {
  std::string status = "error";               // ok (converged) | limit (time / iterations; the certified point of the last
                                              // RMP or the best centre) | infeasible-dual | error
  std::vector<double> pi;                     // π_F (n)
  std::vector<int64_t> p;                     // integer profits, den, D (D = Σ p_i d̄_i in __int128 as long double)
  int64_t den = 0;
  int bits = 52;
  int64_t thr = 0;                            // D - (T - 1) den: keep an arc iff a path through it has p·a >= thr
  long double dpi = 0;                        // d̄·π_F = D / den
  double beta = 0;                            // T - d̄·π_F
  double obj = 0;                             // (D_S) objective Σ g_a (1 - π_F·a)
  double z_ps = 0, lb_ps = -1e300;            // (P_S): last RMP value, best lower bound (certified (D_S) points)
  double rc_max = 0, rc_mean = 0;             // 1 - π_F·a over S (unweighted)
  double nubar = 0;                           // U / 2^b - 1
  long iters = 0, cols_added = 0, exact_calls = 0, misprices = 0, polish_calls = 0, polish_cols = 0;
  double t = 0, t_cert = 0;
};

FixLpResult fixingLP(const Instance &, const FixLpInput &);

// the exact certificate alone (tests, fixingLP): p = floor(2^bits max(0, y)) with bits = 52 lowered to keep Σ m_i p_i < 2^59,
// U = max_{a <= cap, w·a <= c} p·a (exact DP), den = max(2^bits, U). False on overflow.
struct Cert52 {
  std::vector<int64_t> p;
  int64_t den = 0, U = 0;
  int bits = 52;
  long double D = 0;                          // Σ p_i rhs_i
  int64_t thr = 0;                            // D - (T - 1) den (clamped to int64)
  bool ok = false;
};
Cert52 certify52(const Instance &, const std::vector<int64_t> &cap, const std::vector<int64_t> &rhs, const std::vector<double> &y, int64_t T,
                 std::vector<int32_t> *argmax = nullptr);

struct FixRoundLog {
  int round = 0;
  std::string kind = "fix";                   // fix | target
  int64_t arcs_before = -1, arcs_after = -1;  // kept item arcs
  double obj = 0, dpi = 0, beta = 0, rc_max = 0, rc_mean = 0;
  size_t s_size = 0;
  std::string lp_status, verdict;             // fixingLP status; the graph stage verdict after the round
  long lp_iters = 0;
  double t_fixlp = 0, t_graph = 0, t_lp = 0, t_ip = 0;
};

struct FixRoundsInput {
  GfInput base;                               // rhs, cap, T, equality, members (σ, rmp, cuts), time, ip / memory settings
  std::vector<std::vector<int32_t>> S;        // the current LP's support and its values λ
  std::vector<double> lambda;
  std::vector<std::vector<int32_t>> cols;     // the node LP's columns (initial (P_S) columns)
  std::vector<double> centre;
  std::string weights = "lambda";             // lambda | uniform
  double eps = 1e-6, margin = 0.5;
  int rounds = 20;
  double shrink = 0.01;
  long target = 200000;
  double fix_time = 30;                       // per fixingLP call (s)
  double lp_time = 60;                        // arc-flow LP (s)
  long lp_max_arcs = 3000000;
  double ip_time = 60;
  bool targeted = false;                      // ≤ targeted_arcs single-path (D_S) after each round's main LP
  int targeted_arcs = 50;
  double deadline = 0;                        // steady clock
  cg::PricerOptions po;
  std::function<void(const FixRoundLog &)> log;
  // fallback support when the arc-flow LP is too large or times out: candidates (e.g. the column pool) are offered to the
  // sink, the paths of the kept graph among them form an LP over the residual demands, whose support is the next S
  std::function<void(const std::function<void(const std::vector<int32_t> &)> &)> forEachCandidate;
};

struct FixRoundsResult {
  std::string verdict = "error";              // closed (empty | coverage | lp-infeasible: see `closed_by`) | ip-infeasible |
                                              // ip-packing | ip-limit | too-large | infeasible-dual | error (graph status)
  std::string closed_by;                      // empty | coverage | lp-infeasible | ip-infeasible | ip-optimal
  bool closed = false;
  int rounds = 0;
  int64_t arcs_members = -1, arcs_final = -1;
  std::string sizes;                          // the members' sizes ("full:N;sigma:..;rmp:..") + ";f1:N;f2:N;..."
  std::vector<std::vector<int32_t>> bins;     // the IP's packing (ip-packing / ip-optimal)
  std::string ip_verdict;
  double t_fixlp = 0, t_graph = 0, t_lp = 0, t_ip = 0;
  long fixlp_iters = 0;
};

FixRoundsResult fixRounds(const Instance &, const FixRoundsInput &);

// (alternation of the primal and the proof search at the root): the same procedure, resumable. The state
// keeps the support, the columns, the centre and the thread's current graph between calls (the graph lives in the
// calling thread's graphknap workspace: no other graph call may run on this thread in between, except the IP stage of
// fixRoundsIp). fixRoundsRun runs the members (first call) and then at most maxRounds rounds; st.finished is set when
// the procedure has ended (st.R.verdict as fixRounds; "limit" when the deadline ended it). With ipInline = false the IP is
// not run inside the rounds (the primal side runs it, fixRoundsIp).
struct FixRoundsState {
  bool started = false, finished = false;
  FixRoundsResult R;
  std::vector<std::vector<int32_t>> S, cols, lpPaths;
  std::vector<double> lam, centre, lpW;
  int64_t arcs = 0, arcsFull = 0;
  int round = 0;
  int64_t lastShrink = 0;   // arcs removed by the last round
  // the round in progress
  int phase = 0;            // 0 main LP, 1 targeted LPs, 2 graph stage
  int64_t before = 0;       // kept item arcs at the start of the round
  std::vector<size_t> tOrd;
  size_t tNext = 0;
  FixRoundLog L;
};
// maxUnits: units of work in this call (fixRounds: unlimited)
void fixRoundsRun(const Instance &, const FixRoundsInput &, FixRoundsState &, int maxUnits, bool ipInline = true);
// the arc-flow IP on the state's current graph (the thread's graph): verdict as runIp of fixRounds (ip-infeasible / ip-packing
// (bins) / ip-limit / coverage / error); st is not changed except R.t_ip and R.ip_verdict
FixRoundsResult fixRoundsIp(const Instance &, const FixRoundsInput &, FixRoundsState &, double ipTime);

}  // namespace lbp::bp
