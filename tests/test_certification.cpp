// test_task28.cpp — the certification of the bounds and closures: the stabilization centre of child nodes, the signs of
// the multipliers at which a bound is evaluated, graph-IP verdicts and the independent check of the perfect-packing tools.
//  centre   childCentre (BranchPrice.h) by row identity: the parent's items, branching rows and cuts at their own slots, 0 for the new
//           row and new cuts; the earlier resize put the parent's first cut dual into the new row's slot and zeroed the cut slots
//  minimal  c = 10, A (4, demand 2), B (6, demand 2), one cut with parent dual -0.5; the ">=" child z_A1 >= 1 with T = 2: with the earlier
//           centre and centre_fix = off its column generation prunes (bound 2.25 > T) although 2 {A, B} is feasible; with centre_fix =
//           on (the centre by row identity, and also the earlier centre clipped to the row signs) it is not pruned, its LP converges to
//           2 with the integral solution 2 {A, B}, a packing with 2 bins (checked bin by bin)
//  random   2000 sigma = 0 instances (n <= 8 types, c <= 30, a planted perfect packing of k bins, UB = k + 1, T = k): a family of
//           complementary pairs (the minimal example's structure) and random ones whose root LP is fractional and violates a rank-1
//           cut; 2-4 rank-1 cuts at the root (the most violated), node cut rounds, forced pair / count branching to depth 4 (a
//           fractional row at its floor, else a random row and split), restricted masters, the safeguard's iteration cap of 1-3 at
//           random; driven through the solver's column generation (runColGen, the default preset's node options) and its child
//           centre: at every node whose integer optimum (brute force: a perfect packing within the caps satisfying the node's rows) is
//           T, the certified bound satisfies LB_Lagr <= T + 1e-9 and ceil(LB) <= T, and no Farkas closure happens; with centre_fix =
//           off (the earlier centre, no clipping) the same harness finds violations (it exercises the path), and with on the
//           wrong-sign counter stays 0
//  gip      gip_check: sigma = 0 non-IRUP instances (the 15-item kernel x s plus ANI-like triplets, c = 27 s) solved by the engine preset
//           without the root cut loop, dives and restarts, so that the root's graph IP decides them: with gip_check = on (default) no
//           closure rests on a HiGHS status (no mip certificate; the IP's verdicts are confirmed by gcheck) and the optimum is L1 + 1;
//           with off some root is closed with certificate mip
//  xgate    xcheck_gate: sigma = 0 instances decided by the perfect-packing tools (the default preset; kernels with and without a
//           planted perfect packing) with the in-run xcheck forced to fail (test_xcheck_corrupt): with xcheck_gate = on (default) no run
//           reports optimal (status xcheck-fail, LB without the tools' claim); with off one does; without the corruption both report
//           the optimum
// Argument: scale factor (default 1). TEST28_ONLY=name runs one test.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "lbp/BranchPrice.h"
#include "lbp/ColGen.h"
#include "lbp/ColumnPool.h"
#include "lbp/Instance.h"

using namespace lbp;
using cg::PairRow;
using cg::SrRow;

static long fails = 0, checks = 0;
#define FAIL(...) do { std::fprintf(stderr, "FAIL " __VA_ARGS__); std::fputc('\n', stderr); ++fails; } while (0)

static std::mt19937_64 rng(2828);
static int64_t uni(int64_t lo, int64_t hi) { return lo + (int64_t) (rng() % (uint64_t) (hi - lo + 1)); }

// the released construction: the parent's duals resized to [items | rows] (truncating every cut dual but
// the first, which lands in the new row's slot), then padded with zeros to [.. | cuts]
static std::vector<double> releasedCentre(size_t n, const std::vector<double> &pd, size_t m, size_t nc) {
  std::vector<double> c = pd;
  c.resize(n + m, 0.0);
  if (nc > 0) c.resize(n + m + nc, 0.0);
  return c;
}

// the default preset's CG options of a σ = 0 decision node (BranchPrice nodeCg + the σ = 0 preset rule + decision stop)
static cg::CgOptions nodeOptions(bool fix) {
  bp::BpOptions o;
  for (const char *kv : {"preset=default", "slack_mode=full", "slack_budget=on"})
    if (!o.set(std::string(kv).substr(0, std::string(kv).find('=')), std::string(kv).substr(std::string(kv).find('=') + 1))) FAIL("option %s", kv);
  cg::CgOptions c = o.cg;
  c.node_stop = "decision";
  c.decision_iters = 1000;   // safeguard v20 before the first node
  c.time_limit = 60;
  c.threads = 1;
  c.deterministic = true;
  c.check_every = 0;
  c.centre_fix = fix;
  return c;
}

static Instance makeInstance(const std::vector<int64_t> &w, const std::vector<int64_t> &d, int64_t C) {
  Instance in;
  in.name = "t28";
  in.c = C;
  in.w = w;
  in.d = d;
  return in;
}

// ---------------------------------------------------------------- centre
static void testCentre() {
  // parent: 2 items, one branching row, two cuts; child: the parent's row + a new row, the parent's cuts in the other order + a new cut
  const size_t n = 2;
  PairRow r0;
  r0.i = 0; r0.j = 1; r0.sense = 'L'; r0.rhs = 1;
  PairRow r1;
  r1.i = 0; r1.j = 0; r1.k = 1; r1.sense = 'G'; r1.rhs = 1;
  SrRow c0, c1, c2;
  c0.S = {0, 1};
  c1.S = {0, 1}; c1.q = 3;
  c2.S = {0, 1}; c2.u = {2, 1}; c2.q = 3;
  const std::vector<double> pd = {0.6, 0.9, -0.2, -0.5, -0.3};   // [items | r0 | c0 c1]
  const std::vector<double> c = bp::childCentre(n, pd, {r0}, {c0, c1}, {r0, r1}, {c1, c0, c2});
  const std::vector<double> want = {0.6, 0.9, -0.2, 0.0, -0.3, -0.5, 0.0};
  ++checks;
  if (c != want) FAIL("centre: childCentre by identity");
  // a row whose identity differs from the parent's at its slot gets 0
  PairRow r0b = r0;
  r0b.sense = 'G';
  const std::vector<double> c3 = bp::childCentre(n, pd, {r0}, {c0, c1}, {r0b, r1}, {});
  ++checks;
  if (c3 != std::vector<double>({0.6, 0.9, 0.0, 0.0})) FAIL("centre: identity check of the branching rows");
  // the released resize: the first cut dual lands in the new row's slot; the truncation drops the other cut duals (the cut slots get 0)
  const std::vector<double> rel = releasedCentre(n, pd, 2, 3);
  ++checks;
  if (rel != std::vector<double>({0.6, 0.9, -0.2, -0.5, 0.0, 0.0, 0.0})) FAIL("centre: the earlier resize (the misplaced cut dual) not reproduced");
  // without cuts both constructions agree (default's σ > 0 trees: no behaviour change)
  const std::vector<double> pd2 = {0.6, 0.9, -0.2};
  ++checks;
  if (bp::childCentre(n, pd2, {r0}, {}, {r0, r1}, {}) != releasedCentre(n, pd2, 2, 0)) FAIL("centre: no-cut case differs from the released one");
}

// ---------------------------------------------------------------- minimal example
static void testMinimal() {
  const Instance in = makeInstance({6, 4}, {2, 2}, 10);   // types by non-increasing weight: B (6) = 0, A (4) = 1
  PairRow zA;   // the ">=" child's count row z_A1 >= 1
  zA.i = 1; zA.j = 1; zA.k = 1; zA.sense = 'G'; zA.rhs = 1;
  SrRow cut;    // floor((a_B + a_A) / 2) <= floor((2 + 2) / 2) = 2: valid for every exact-coverage solution
  cut.S = {0, 1};
  cut.rhs = 2;
  const std::vector<double> pd = {0.9, 0.6, -0.5};   // the parent's duals [B A | cut]: {A, B} has value 0.9 + 0.6 - 0.5 = 1
  const std::vector<double> released = releasedCentre(2, pd, 1, 1);   // [0.9 0.6 | -0.5 (row) | 0 (cut)]
  const std::vector<double> fixedC = bp::childCentre(2, pd, {}, {cut}, {zA}, {cut});   // [0.9 0.6 | 0 | -0.5]
  ++checks;
  if (fixedC != std::vector<double>({0.9, 0.6, 0.0, -0.5})) FAIL("minimal: child centre");
  struct Arm { const char *name; bool fix; const std::vector<double> *centre; bool expectPruned; };
  const Arm arms[] = {{"off-released", false, &released, true}, {"on-released", true, &released, false}, {"on-fixed", true, &fixedC, false}};
  for (const Arm &a : arms) {
    cg::ColumnPool pool(in);
    cg::NodeSpec sp;
    sp.rhs = {2, 2};
    sp.cap = {1, 2};
    sp.pairs = {zA};
    sp.cuts = {cut};
    sp.ub = 3;   // T = 2
    sp.m1 = 10;
    sp.sigma = 0;
    sp.fixedBins = 0;
    sp.split = true;
    sp.tree_node = true;
    sp.cols = {pool.insert({1, 1}).first};
    sp.centre = *a.centre;
    cg::InitData D;
    D.l1 = 2;
    D.l2 = 0;
    D.ub = 3;
    const cg::CgResult R = cg::runColGen(in, D, nodeOptions(a.fix), pool, &sp);
    ++checks;
    const bool pruned = R.status == "pruned" || R.lb >= 3;
    std::printf("minimal %-13s status %-10s z %.6f LB_Lagr %.6f lb %lld sign_bad %ld\n", a.name, R.status.c_str(), R.z_rmp, R.farley,
                (long long) R.lb, R.sign_bad);
    if (pruned != a.expectPruned) FAIL("minimal %s: pruned %d, expected %d (status %s, LB %.6f)", a.name, pruned, a.expectPruned, R.status.c_str(), R.farley);
    if (a.fix && R.sign_bad != 0) FAIL("minimal %s: %ld wrong-signed bound evaluations with centre_fix on", a.name, R.sign_bad);
    if (!a.fix && R.sign_bad == 0) FAIL("minimal %s: the wrong-signed evaluation was not counted", a.name);
    if (!a.expectPruned) {
      // the node's LP: 2 {A, B}, integral, a packing with 2 bins
      std::vector<std::vector<int32_t>> bins;
      bool integral = true;
      for (const auto &l : R.lambda) {
        integral &= std::fabs(l.second - std::round(l.second)) <= 1e-6;
        for (long t = 0; t < std::lround(l.second); ++t) bins.push_back(pool.dense(static_cast<size_t>(l.first)));
      }
      ++checks;
      if (!(integral && bins.size() == 2 && bp::validSolution(in, bins) && std::fabs(R.z_rmp - 2) < 1e-9))
        FAIL("minimal %s: the child is not solved with 2 bins (z %.6f, %zu bins, integral %d)", a.name, R.z_rmp, bins.size(), integral);
    }
  }
}

// ---------------------------------------------------------------- random brute force
static std::vector<SrRow> separate(const Instance &in, const cg::ColumnPool &pool, const cg::CgResult &R, int want, int *violated = nullptr);

struct Node28 {
  std::vector<PairRow> rows;
  std::vector<SrRow> cuts;     // the node's cut rows (rhs on the demands)
  std::vector<double> duals;
  std::vector<PairRow> lpRows;
  std::vector<SrRow> lpCuts;
  std::vector<int> cols;
};

struct Harness {
  const Instance &in;
  int64_t k = 0;               // planted bins: W = k c, T = k
  std::vector<std::vector<int32_t>> full;   // the full patterns within the caps
  std::vector<SrRow> cuts;     // the forced root cuts (rhs on the demands)
  bool nodeCuts = true;        // a cut round at nodes with a fractional LP (as split_cuts = tree): violated cuts appended, CG re-run
  cg::CgOptions co;
  cg::ColumnPool pool;
  long nodes = 0, feasibleNodes = 0, violations = 0, signBad = 0, farkas = 0, pruned = 0, wrongFarkas = 0, exposed = 0;
  double worst = 0;            // largest LB_Lagr - T at a node with a solution
  Harness(const Instance &i, int64_t kk, bool fix) : in(i), k(kk), co(nodeOptions(fix)), pool(i) {}

  static int64_t rowValue(const PairRow &r, const std::vector<int32_t> &a) { return cg::rowHits(r, a) ? 1 : 0; }
  // a perfect packing within the full patterns that satisfies rows (anchor = the lowest remaining type; bins with the same anchor in
  // non-decreasing pattern order)
  bool feasible(const std::vector<PairRow> &rows) const {
    std::vector<int64_t> rem(in.d.begin(), in.d.end());
    std::vector<int64_t> rv(rows.size(), 0);
    return dfs(rows, rem, rv, -1, 0);
  }
  bool dfs(const std::vector<PairRow> &rows, std::vector<int64_t> &rem, std::vector<int64_t> &rv, int anchorPrev, size_t from) const {
    size_t i = 0;
    while (i < rem.size() && rem[i] == 0) ++i;
    if (i == rem.size()) {
      for (size_t r = 0; r < rows.size(); ++r)
        if (rows[r].sense == 'L' ? rv[r] > static_cast<int64_t>(std::llround(rows[r].rhs)) : rv[r] < static_cast<int64_t>(std::llround(rows[r].rhs))) return false;
      return true;
    }
    const size_t start = static_cast<int>(i) == anchorPrev ? from : 0;
    for (size_t p = start; p < full.size(); ++p) {
      const auto &a = full[p];
      if (a[i] == 0) continue;
      bool fits = true;
      for (size_t t = 0; t < rem.size(); ++t) fits &= a[t] <= rem[t];
      if (!fits) continue;
      bool over = false;   // an 'L' row already above its rhs
      for (size_t r = 0; r < rows.size(); ++r) {
        rv[r] += rowValue(rows[r], a);
        over |= rows[r].sense == 'L' && rv[r] > static_cast<int64_t>(std::llround(rows[r].rhs));
      }
      for (size_t t = 0; t < rem.size(); ++t) rem[t] -= a[t];
      const bool ok = !over && dfs(rows, rem, rv, static_cast<int>(i), p);
      for (size_t t = 0; t < rem.size(); ++t) rem[t] += a[t];
      for (size_t r = 0; r < rows.size(); ++r) rv[r] -= rowValue(rows[r], a);
      if (ok) return true;
    }
    return false;
  }

  // the root LP without rows or cuts, converged (the default node options with optimal stops; no incumbent)
  cg::CgResult rootLp(const Node28 &nd) {
    const size_t n = in.n();
    cg::NodeSpec sp;
    sp.rhs = in.d;
    sp.cap.resize(n);
    for (size_t i = 0; i < n; ++i) sp.cap[i] = std::min(in.d[i], in.c / in.w[i]);
    sp.ub = -1;
    sp.m1 = in.c;
    sp.sigma = 0;
    sp.split = true;
    sp.tree_node = true;
    sp.cols = nd.cols;
    cg::CgOptions o = co;
    o.node_stop = "optimal";
    o.early_stop = false;
    o.gap_tol = 1e-12;
    cg::InitData D;
    D.l1 = D.l2 = 0;
    D.ub = -1;
    return cg::runColGen(in, D, o, pool, &sp);
  }

  cg::NodeSpec spec(const Node28 &nd) const {
    const size_t n = in.n();
    cg::NodeSpec sp;
    sp.rhs = in.d;
    sp.cap.resize(n);
    for (size_t i = 0; i < n; ++i) sp.cap[i] = std::min(in.d[i], in.c / in.w[i]);
    sp.pairs = nd.rows;
    sp.cuts = nd.cuts;
    sp.ub = k + 1;
    sp.m1 = in.c;
    sp.sigma = 0;
    sp.fixedBins = 0;
    sp.split = true;
    sp.tree_node = true;
    sp.cols = nd.cols;
    return sp;
  }
  cg::CgResult run(const cg::NodeSpec &sp) {
    cg::InitData D;
    D.l1 = k;
    D.l2 = 0;
    D.ub = k + 1;
    cg::CgOptions o = co;
    o.decision_iters = uni(1, 3) == 1 ? 1000 : uni(1, 3);   // the v20 safeguard's iteration cap, small: restricted masters above T
    return cg::runColGen(in, D, o, pool, &sp);
  }
  // the checks of one CG result at a node: returns true if the node is closed (pruned / Farkas)
  bool check(const Node28 &nd, const cg::CgResult &R, bool feas) {
    ++nodes;
    signBad += R.sign_bad;
    const bool prunedHere = R.status == "pruned" || R.lb >= k + 1;
    pruned += prunedHere;
    farkas += R.lp_infeasible;
    if (feas) {
      ++feasibleNodes;
      worst = std::max(worst, R.farley - static_cast<double>(k));
      if (R.farley > static_cast<double>(k) + 1e-9 || R.lb > k) {
        ++violations;
        if (std::getenv("T28_DEBUG")) std::fprintf(stderr, "violation: T %lld LB %.9f lb %lld status %s rows %zu cuts %zu\n", (long long) k, R.farley,
                                                  (long long) R.lb, R.status.c_str(), nd.rows.size(), nd.cuts.size());
      }
      if (R.lp_infeasible) ++wrongFarkas;
    }
    return prunedHere || R.lp_infeasible;
  }

  void explore(Node28 &nd, int depth, const Node28 *parent) {
    const size_t n = in.n();
    cg::NodeSpec sp = spec(nd);
    if (parent) {   // the solver's child centre (centre_fix on) or the released construction (off)
      sp.centre = co.centre_fix ? bp::childCentre(n, parent->duals, parent->lpRows, parent->lpCuts, nd.rows, nd.cuts)
                                : releasedCentre(n, parent->duals, nd.rows.size(), nd.cuts.size());
      // power: the parent had a negative first-cut dual and this is a ">=" child (the released centre's wrong sign)
      const size_t f = n + parent->lpRows.size();
      if (!parent->lpCuts.empty() && f < parent->duals.size() && parent->duals[f] < 0 && !nd.rows.empty() && nd.rows.back().sense == 'G') ++exposed;
    }
    cg::CgResult R = run(sp);
    const bool feas = feasible(nd.rows);
    if (check(nd, R, feas)) return;
    bool frac = false;
    for (const auto &l : R.lambda) frac |= std::fabs(l.second - std::round(l.second)) > 1e-6;
    if (nodeCuts && frac && depth < 4) {   // the node cut round: the centre over [items | rows | old cuts] then 0 for the new cuts (aligned)
      int viol = 0;
      std::vector<SrRow> sep = separate(in, pool, R, 2, &viol);
      Node28 nc = nd;
      for (int t = 0; t < viol && t < 2; ++t) {
        bool dup = false;
        for (const auto &c : nc.cuts) dup |= c.S == sep[(size_t) t].S && c.q == sep[(size_t) t].q && c.u == sep[(size_t) t].u;
        if (!dup) nc.cuts.push_back(sep[(size_t) t]);
      }
      if (nc.cuts.size() > nd.cuts.size()) {
        nc.cols.clear();
        for (const auto &l : R.lambda) nc.cols.push_back(l.first);
        cg::NodeSpec sp2 = spec(nc);
        sp2.centre = R.duals;
        sp2.centre.resize(n + nd.rows.size() + nd.cuts.size(), 0.0);
        sp2.centre.resize(n + nd.rows.size() + nc.cuts.size(), 0.0);
        cg::CgResult R2 = run(sp2);
        if (check(nc, R2, feas)) return;
        nd.cuts = nc.cuts;
        R = std::move(R2);
      }
    }
    if (depth == 4 || R.lambda.empty()) return;
    // the branching row: the most fractional y_ij / z_ik of the node's LP, else a random row and split
    std::map<std::pair<int, int>, double> y, z;
    for (const auto &l : R.lambda) {
      const auto a = pool.dense(static_cast<size_t>(l.first));
      for (size_t i = 0; i < n; ++i) {
        if (!a[i]) continue;
        for (size_t j = i + 1; j < n; ++j) if (a[j]) y[{(int) i, (int) j}] += l.second;
        if (in.d[i] > 1) for (int kk = 1; kk <= a[i]; ++kk) z[{(int) i, kk}] += l.second;
      }
    }
    PairRow row;
    double val = -1, bestF = 1e-6;
    for (int pass = 0; pass < 2; ++pass)
      for (const auto &e : pass == 0 ? y : z) {
        const double f = std::min(e.second - std::floor(e.second), std::ceil(e.second) - e.second);
        if (f > bestF) {
          bestF = f;
          val = e.second;
          row = PairRow();
          if (pass == 0) { row.i = e.first.first; row.j = e.first.second; }
          else { row.i = row.j = e.first.first; row.k = e.first.second; }
        }
      }
    int64_t split = 0;
    // with probability ½ a count row z_i1 on a type i of the first cut with d_i >= 2, split at 0 (its ">=" child z_i1 >= 1 keeps every
    // solution with i in two bins at slack >= 1: the toy's structure, where a wrong-signed multiplier on that row inflates the bound)
    if (!nd.cuts.empty() && uni(0, 1) == 0) {
      std::vector<int> cand;
      for (int t : nd.cuts[0].S) if (in.d[(size_t) t] >= 2) cand.push_back(t);
      if (!cand.empty()) {
        row = PairRow();
        row.i = row.j = cand[(size_t) uni(0, (int64_t) cand.size() - 1)];
        row.k = 1;
        val = 0;
        split = 0;
      }
    }
    if (val >= 0 && row.k == 1 && row.i == row.j && split == 0 && val == 0) {
      // the biased row above
    } else if (val >= 0) split = static_cast<int64_t>(std::floor(val));
    else {   // a random row with an integer range of at least 2 values
      for (int tries = 0; tries < 50; ++tries) {
        row = PairRow();
        int64_t maxv = 0;
        if (uni(0, 1) == 0 && n >= 2) {
          row.i = static_cast<int>(uni(0, (int64_t) n - 2));
          row.j = static_cast<int>(uni(row.i + 1, (int64_t) n - 1));
          maxv = std::min(in.d[(size_t) row.i], in.d[(size_t) row.j]);
        } else {
          row.i = row.j = static_cast<int>(uni(0, (int64_t) n - 1));
          row.k = static_cast<int>(uni(1, std::max<int64_t>(1, sp.cap[(size_t) row.i])));
          maxv = in.d[(size_t) row.i] / row.k;
        }
        if (maxv >= 1) { split = uni(0, maxv - 1); val = 0; break; }
      }
      if (val < 0) return;
    }
    for (int side = 0; side < 2; ++side) {
      Node28 ch;
      ch.rows = nd.rows;
      ch.cuts = nd.cuts;
      PairRow r = row;
      r.sense = side == 0 ? 'G' : 'L';
      r.rhs = static_cast<double>(side == 0 ? split + 1 : split);
      ch.rows.push_back(r);
      for (const auto &l : R.lambda) ch.cols.push_back(l.first);   // a restricted master: the parent's LP support
      Node28 me = nd;
      me.duals = R.duals;
      me.lpRows = R.lpRows;
      me.lpCuts = R.lpCuts;
      explore(ch, depth + 1, &me);
    }
  }
};

// the toy family: 1-3 complementary pairs (A_j, B_j), w_A + w_B = c, both of demand 2-3 (the minimal example is one pair), plus 0-2 filler
// bins of random items; the first cut is then put on {A_1, B_1}
static bool toyInstance(Instance &in, int64_t &k) {
  const int64_t C = uni(12, 30);
  const int pairs = static_cast<int>(uni(1, 3));
  std::vector<int64_t> items;
  std::set<int64_t> used;
  k = 0;
  for (int j = 0; j < pairs; ++j) {
    const int64_t a = uni(1, C - 1);
    if (2 * a == C || used.count(a) || used.count(C - a)) return false;
    used.insert(a);
    used.insert(C - a);
    const int64_t dd = uni(2, 3);
    for (int64_t t = 0; t < dd; ++t) { items.push_back(a); items.push_back(C - a); ++k; }
  }
  const int fill = static_cast<int>(uni(0, 2));
  for (int f = 0; f < fill; ++f) {
    int64_t rem = C;
    while (rem > 0) { const int64_t x = std::min(rem, uni(1, C - 1)); items.push_back(x); rem -= x; }
    ++k;
  }
  std::map<int64_t, int64_t, std::greater<int64_t>> cnt;
  for (int64_t x : items) ++cnt[x];
  if (cnt.size() > 8) return false;
  std::vector<int64_t> w, d;
  for (const auto &kv : cnt) { w.push_back(kv.first); d.push_back(kv.second); }
  in = makeInstance(w, d, C);
  return true;
}

// a random σ = 0 instance with a planted perfect packing of k bins, at most 8 types; false: retry
static bool randomInstance(Instance &in, int64_t &k) {
  const int64_t C = uni(12, 30);
  k = uni(3, 8);
  std::vector<int64_t> pool;
  const int nw = static_cast<int>(uni(4, 7));
  for (int t = 0; t < nw; ++t) pool.push_back(uni(1, C - 1));
  std::vector<int64_t> items;
  for (int64_t b = 0; b < k; ++b) {
    int64_t rem = C;
    while (rem > 0) {
      std::vector<int64_t> ok;
      for (int64_t x : pool) if (x <= rem && (x == rem || rem - x >= 1)) ok.push_back(x);
      const int64_t x = ok.empty() || uni(0, 5) == 0 ? rem : ok[(size_t) uni(0, (int64_t) ok.size() - 1)];
      items.push_back(x);
      rem -= x;
    }
  }
  std::map<int64_t, int64_t, std::greater<int64_t>> cnt;
  for (int64_t x : items) ++cnt[x];
  if (cnt.size() > 8 || cnt.size() < 2) return false;
  std::vector<int64_t> w, d;
  for (const auto &kv : cnt) { w.push_back(kv.first); d.push_back(kv.second); }
  in = makeInstance(w, d, C);
  return true;
}

static void enumFull(const Instance &in, size_t t, int64_t load, std::vector<int32_t> &a, std::vector<std::vector<int32_t>> &out) {
  if (t == in.n()) { if (load == in.c) out.push_back(a); return; }
  const int64_t mx = std::min(in.d[t], (in.c - load) / in.w[t]);
  for (int64_t x = 0; x <= mx; ++x) {
    a[t] = static_cast<int32_t>(x);
    enumFull(in, t + 1, load + x * in.w[t], a, out);
  }
  a[t] = 0;
}

// the rank-1 cuts over |S| = 2..min(5, n) with u = ½ (q = 2) or ⅓ (q = 3), most violated by the LP solution first; random ones when
// fewer than `want` are violated
static std::vector<SrRow> separate(const Instance &in, const cg::ColumnPool &pool, const cg::CgResult &R, int want, int *violated) {
  const size_t n = in.n();
  std::vector<int64_t> dd(in.d.begin(), in.d.end());
  std::vector<std::pair<double, SrRow>> cand, other;
  for (uint32_t mask = 1; mask < (1u << n); ++mask) {
    const int sz = __builtin_popcount(mask);
    if (sz < 2 || sz > 5) continue;
    for (int q = 2; q <= 3; ++q) {
      SrRow r;
      for (size_t i = 0; i < n; ++i) if (mask >> i & 1u) r.S.push_back(static_cast<int>(i));
      r.q = q;
      r.rhs = static_cast<double>(cg::srFloor(r, dd));
      double lhs = 0;
      for (const auto &l : R.lambda) lhs += l.second * static_cast<double>(cg::srCoef(r, pool.dense(static_cast<size_t>(l.first))));
      (lhs > r.rhs + 1e-6 ? cand : other).emplace_back(lhs - r.rhs, r);
    }
  }
  std::stable_sort(cand.begin(), cand.end(), [](const auto &x, const auto &y) { return x.first > y.first; });
  if (violated) *violated = static_cast<int>(cand.size());
  std::vector<SrRow> out;
  for (const auto &c : cand) if (static_cast<int>(out.size()) < want) out.push_back(c.second);
  while (static_cast<int>(out.size()) < want && !other.empty()) {
    const size_t j = static_cast<size_t>(uni(0, (int64_t) other.size() - 1));
    out.push_back(other[j].second);
    other.erase(other.begin() + static_cast<long>(j));
  }
  return out;
}

static void testRandom(int iters) {
  long tot[2][7] = {{0}};
  double worst[2] = {0, 0};
  long instWithViol[2] = {0, 0};
  int done = 0;
  long tried = 0, toyUsed = 0;
  uint64_t seed = 0;
  while (done < iters) {
    Instance in;
    int64_t k = 0;
    const bool toy = uni(0, 1) == 0;
    if (!(toy ? toyInstance(in, k) : randomInstance(in, k))) continue;
    const size_t n = in.n();
    seed = rng();
    if (!toy) {   // only instances whose root LP (the same columns as below) is fractional and violates a rank-1 cut: the roots where the solver adds cuts
      rng.seed(seed);
      Harness P(in, k, true);
      std::vector<int32_t> a(n, 0);
      enumFull(in, 0, 0, a, P.full);
      Node28 pre;
      for (const auto &p : P.full) if (uni(0, 1)) pre.cols.push_back(P.pool.insert(p).first);
      if (pre.cols.empty()) pre.cols.push_back(P.pool.insert(P.full[0]).first);
      const cg::CgResult R0 = P.rootLp(pre);
      int viol = 0;
      separate(in, P.pool, R0, 4, &viol);
      ++tried;
      if (viol == 0) { rng.seed(seed ^ 0x5bd1e995ULL); continue; }
    }
    for (int arm = 0; arm < 2; ++arm) {   // 0: centre_fix on, 1: off (the released behaviour)
      rng.seed(seed);   // the same forced branching in both arms where the LPs agree
      Harness H(in, k, arm == 0);
      std::vector<int32_t> a(n, 0);
      enumFull(in, 0, 0, a, H.full);
      // the root without cuts (columns: a random half of the full patterns), then the forced root cuts as the solver separates them:
      // the rank-1 cuts floor(Σ_S u a) <= floor(Σ_S u d) (u = ½ or ⅓, |S| = 2..5; valid for exact coverage) most violated by its LP
      // solution (2-4 of them; random ones when none is violated), then the tree from the root with the cuts
      Node28 pre;
      for (const auto &p : H.full) if (uni(0, 1)) pre.cols.push_back(H.pool.insert(p).first);
      if (pre.cols.empty()) pre.cols.push_back(H.pool.insert(H.full[0]).first);
      const cg::CgResult R0 = H.rootLp(pre);
      H.cuts = separate(in, H.pool, R0, static_cast<int>(uni(2, 4)));
      if (toy) {   // the first cut on the first pair {A_1, B_1} (the largest A's pair is found by weight: A_1 = the first type whose complement exists)
        SrRow r;
        for (size_t i = 0; i < n && r.S.empty(); ++i)
          for (size_t j = i + 1; j < n; ++j)
            if (in.w[i] + in.w[j] == in.c && in.d[i] >= 2 && in.d[j] >= 2) { r.S = {static_cast<int>(i), static_cast<int>(j)}; break; }
        if (!r.S.empty()) {
          std::vector<int64_t> dd(in.d.begin(), in.d.end());
          r.rhs = static_cast<double>(cg::srFloor(r, dd));
          H.cuts.insert(H.cuts.begin(), r);
        }
      }
      Node28 root;
      root.cuts = H.cuts;
      for (const auto &l : R0.lambda) if (uni(0, 2) == 0) root.cols.push_back(l.first);   // a restricted master: a third of the root LP's support
      if (root.cols.empty() && !R0.lambda.empty()) root.cols.push_back(R0.lambda[0].first);
      Node28 rootParent;
      rootParent.duals = R0.duals;
      rootParent.lpRows = R0.lpRows;
      rootParent.lpCuts = R0.lpCuts;
      H.explore(root, 0, &rootParent);
      tot[arm][0] += H.nodes;
      tot[arm][1] += H.feasibleNodes;
      tot[arm][2] += H.violations;
      tot[arm][3] += H.signBad;
      tot[arm][4] += H.pruned;
      tot[arm][5] += H.wrongFarkas;
      tot[arm][6] += H.exposed;
      worst[arm] = std::max(worst[arm], H.worst);
      instWithViol[arm] += H.violations > 0;
    }
    rng.seed(seed ^ 0x9e3779b97f4a7c15ULL);
    ++done;
    toyUsed += toy;
  }
  std::printf("random: %d instances used: %ld of the toy family, %ld random ones (of %ld generated: those whose root LP is fractional and "
              "violates a rank-1 cut)\n", done, toyUsed, done - toyUsed, tried);
  for (int arm = 0; arm < 2; ++arm)
    std::printf("random centre_fix=%s: %d instances, %ld nodes, %ld with an integer solution, %ld violations (%ld instances), worst LB - T %.6g, "
                "wrong-signed evaluations %ld, pruned %ld, Farkas at a feasible node %ld, \">=\" children of a parent with a negative first-cut dual %ld\n",
                arm == 0 ? "on " : "off", done, tot[arm][0], tot[arm][1], tot[arm][2], instWithViol[arm], worst[arm], tot[arm][3], tot[arm][4], tot[arm][5],
                tot[arm][6]);
  checks += 4;
  if (tot[0][2] != 0) FAIL("random: %ld nodes with an integer solution were given a bound above T with centre_fix on", tot[0][2]);
  if (tot[0][3] != 0) FAIL("random: %ld wrong-signed bound evaluations with centre_fix on", tot[0][3]);
  if (tot[0][5] != 0 || tot[1][5] != 0) FAIL("random: a Farkas closure at a node with an integer solution");
  if (tot[1][2] == 0) FAIL("random: centre_fix off found no violation (the test does not exercise the path)");
}

// ---------------------------------------------------------------- gip_check
static std::vector<int64_t> kernel(int64_t s) {   // the 15-item non-IRUP kernel x s, c = 27 s (test_backdoor)
  std::vector<int64_t> k = {21};
  for (int r = 0; r < 3; ++r) k.push_back(10);
  for (int r = 0; r < 5; ++r) k.push_back(9);
  for (int r = 0; r < 3; ++r) k.push_back(7);
  for (int r = 0; r < 3; ++r) k.push_back(6);
  for (auto &w : k) w *= s;
  return k;
}
static bool subsetSum(const std::vector<int64_t> &ws, int64_t t) {
  std::vector<char> r((size_t) t + 1, 0);
  r[0] = 1;
  for (int64_t w : ws)
    for (int64_t v = t; v >= w; --v) r[(size_t) v] |= r[(size_t) (v - w)];
  return r[(size_t) t];
}
static void addTriplets(std::vector<int64_t> &ws, int64_t c, int h) {   // 's generator rule (ANI-like; test_backdoor)
  for (int k = 0; k < h; ++k)
    for (int tr = 0; tr < 2000; ++tr) {
      const int64_t a = uni(c / 2 + 1, 3 * c / 4), r = c - a;
      if (r < 2) continue;
      const int64_t b = uni(std::max<int64_t>(1, r / 4), std::max<int64_t>(1, r - r / 4)), cc = r - b;
      if (cc <= 0) continue;
      std::set<int64_t> have(ws.begin(), ws.end());
      if (have.count(a) || have.count(b) || have.count(cc) || b == cc || a == b || a == cc || subsetSum(ws, r)) continue;
      ws.push_back(a);
      ws.push_back(b);
      ws.push_back(cc);
      break;
    }
}

static void testGip(int iters) {
  long mipOff = 0, mipOn = 0, gcOn = 0, solvedOn = 0, wrong = 0, runs = 0;
  for (int it = 0; it < iters; ++it) {
    const int64_t sc = uni(1, 3), C = 27 * sc;
    std::vector<int64_t> ws = kernel(sc);
    addTriplets(ws, C, static_cast<int>(uni(0, 6)));
    std::map<int64_t, int64_t, std::greater<int64_t>> cnt;
    for (int64_t x : ws) ++cnt[x];
    Instance in;
    in.name = "t28gip";
    in.c = C;
    for (const auto &kv : cnt) { in.w.push_back(kv.first); in.d.push_back(kv.second); }
    const int64_t L1 = (in.totalWeight() + C - 1) / C;   // W = L1 C (full kernel bins and triplets); no perfect packing: z* = L1 + 1
    for (int arm = 0; arm < 2; ++arm) {
      bp::BpOptions o;
      o.time_limit = 60;
      o.threads = 1;
      o.deterministic = true;
      for (const char *kv : {"preset=engine", "split_cuts=off", "dive=off", "root_restarts=0"}) {
        const std::string t = kv;
        if (!o.set(t.substr(0, t.find('=')), t.substr(t.find('=') + 1))) FAIL("gip: option %s", kv);
      }
      if (!o.set("gip_check", arm == 0 ? "on" : "off")) FAIL("gip: option gip_check");
      const bp::BpResult R = bp::solve(in, o);
      ++runs;
      const bool mip = R.root_cert == "mip" || R.cert_mip > 0;
      if (arm == 0) {
        mipOn += mip;
        gcOn += R.root_cert == "gcheck";
        if (R.status == "optimal") {
          ++solvedOn;
          if (R.ub != L1 + 1) { ++wrong; FAIL("gip: %s solved with %lld bins, expected L1 + 1 = %lld", in.name.c_str(), (long long) R.ub, (long long) (L1 + 1)); }
        }
      } else {
        mipOff += mip;
      }
    }
  }
  std::printf("gip: %d instances; gip_check on: %ld solved (optimum L1 + 1 on all), %ld root closures confirmed by gcheck, %ld closures with "
              "certificate mip; off: %ld closures with certificate mip\n", iters, solvedOn, gcOn, mipOn, mipOff);
  checks += 3;
  if (mipOn != 0) FAIL("gip: %ld closures rest on a HiGHS status with gip_check on", mipOn);
  if (mipOff == 0) FAIL("gip: gip_check off produced no mip closure (the test does not exercise the path)");
  if (wrong) FAIL("gip: %ld wrong optima", wrong);
}

static void testXgate(int iters) {
  long optOnCorrupt = 0, optOffCorrupt = 0, optClean = 0, toolsRuns = 0, wrong = 0;
  for (int it = 0; it < iters; ++it) {
    const int64_t sc = uni(1, 3), C = 27 * sc;
    std::vector<int64_t> ws = kernel(sc);
    addTriplets(ws, C, static_cast<int>(uni(0, 6)));
    if (uni(0, 1)) {   // a planted perfect packing: replace the kernel by full bins of two or three items (AI-like: z* = L1)
      ws.clear();
      const int bins = static_cast<int>(uni(4, 9));
      for (int b = 0; b < bins; ++b) {
        const int64_t a = uni(C / 2 + 1, 3 * C / 4);
        if (uni(0, 1)) { ws.push_back(a); ws.push_back(C - a); }
        else { const int64_t r = C - a, x = uni(1, std::max<int64_t>(1, r - 1)); ws.push_back(a); ws.push_back(x); if (r - x > 0) ws.push_back(r - x); else ws.back() = r; }
      }
    }
    std::map<int64_t, int64_t, std::greater<int64_t>> cnt;
    for (int64_t x : ws) ++cnt[x];
    Instance in;
    in.name = "t28x";
    in.c = C;
    for (const auto &kv : cnt) { in.w.push_back(kv.first); in.d.push_back(kv.second); }
    int64_t ref = -1;
    for (int arm = 0; arm < 3; ++arm) {   // 0: clean, 1: corrupt + gate on, 2: corrupt + gate off
      bp::BpOptions o;
      o.time_limit = 60;
      o.threads = 1;
      o.deterministic = true;
      if (!o.set("preset", "default")) FAIL("xgate: preset");
      if (arm > 0 && !o.set("test_xcheck_corrupt", "on")) FAIL("xgate: option");
      if (arm == 2 && !o.set("xcheck_gate", "off")) FAIL("xgate: option");
      const bp::BpResult R = bp::solve(in, o);
      const auto f = R.x21.find("xred_status");
      const bool tools = f != R.x21.end() && f->second == "ran";
      if (arm == 0) {
        toolsRuns += tools;
        if (R.status == "optimal") { ++optClean; ref = R.ub; }
        if (!tools) break;   // σ != 0 after FFD / BFD and the portfolio: the tools did not run (nothing to test)
        continue;
      }
      if (arm == 1) {
        optOnCorrupt += R.status == "optimal";
        // the LB is the tools-free bound max(L1, L2, ceil(W / M1)) (<= the optimum), not the tools' claim
        int64_t m1 = 0;
        {
          std::vector<char> r((size_t) C + 1, 0);   // the largest pattern load (bounded subset sum)
          r[0] = 1;
          for (size_t t = 0; t < in.n(); ++t)
            for (int64_t k = 0; k < in.d[t]; ++k)
              for (int64_t v = C; v >= in.w[t]; --v) r[(size_t) v] |= r[(size_t) (v - in.w[t])];
          for (int64_t v = C; v >= 0 && !m1; --v) if (r[(size_t) v]) m1 = v;
        }
        const int64_t W = in.totalWeight(), free0 = std::max<int64_t>({R.init.l1, R.init.l2, (W + m1 - 1) / m1});
        if (R.status == "xcheck-fail" && (R.lb != free0 || (ref > 0 && R.lb > ref))) {
          ++wrong;
          FAIL("xgate: LB %lld after a failed xcheck, expected the tools-free bound %lld (optimum %lld)", (long long) R.lb, (long long) free0, (long long) ref);
        }
      }
      if (arm == 2) optOffCorrupt += R.status == "optimal" && R.root_closed_by.rfind("xred", 0) == 0;
    }
  }
  std::printf("xgate: %d instances, %ld with the tools run; clean: %ld optimal; xcheck forced to fail: gate on %ld optimal, gate off %ld optimal "
              "by a tools closure\n", iters, toolsRuns, optClean, optOnCorrupt, optOffCorrupt);
  checks += 3;
  if (optOnCorrupt != 0) FAIL("xgate: %ld runs reported optimal with a failed xcheck and xcheck_gate on", optOnCorrupt);
  if (optOffCorrupt == 0) FAIL("xgate: xcheck_gate off reported no optimum from a tools closure with a failed xcheck (the test does not exercise the path)");
  if (wrong) FAIL("xgate: %ld runs", wrong);
}

int main(int argc, char **argv) {
  const double scale = argc > 1 ? std::atof(argv[1]) : 1.0;
  const char *only = std::getenv("TEST28_ONLY");
  auto want = [&](const char *t) { return !only || !std::strcmp(only, t); };
  if (want("centre")) testCentre();
  if (want("minimal")) testMinimal();
  if (want("random")) testRandom(std::max(1, static_cast<int>(2000 * scale)));
  if (want("gip")) testGip(std::max(4, static_cast<int>(40 * scale)));
  if (want("xgate")) testXgate(std::max(4, static_cast<int>(40 * scale)));
  std::printf("test_task28: %ld checks, %ld failures\n", checks, fails);
  return fails ? 1 : 0;
}
