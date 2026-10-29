// test_lp_backend.cpp — LpBackend (HiGHS): 50 random RMP-shaped LPs; duals satisfy c - A^T pi = rc and
// are >= 0 on 'G' rows; warm start after adding one column; setColUb, setRhs,
// addRow on existing columns, removeColumns, clone. Prints the mean re-solve time
// after adding one column. solveInteger: an odd-cycle cover whose LP relaxation is
// fractional (z_LP = k/2, z_IP = (k+1)/2) must return the integer optimum and an integral point on every
// backend, and the model must be an LP again afterwards (HiGHS ignored integrality with solver = simplex).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "lbp/LpBackend.h"
#include "testutil.h"

using namespace lbp::lp;

struct Lp {
  int m;
  std::vector<double> d;
  std::vector<SparseCol> cols;
};

static Lp randomLp(std::mt19937_64 &g) {
  Lp L;
  L.m = 5 + (int) (g() % 40);
  for (int i = 0; i < L.m; ++i) L.d.push_back(1 + (double) (g() % 5));
  int n = L.m + (int) (g() % 80);
  for (int j = 0; j < n; ++j) {
    SparseCol c;
    if (j < L.m) { c.idx = {j}; c.val = {1.0}; }   // singletons keep it feasible
    else
      for (int i = 0; i < L.m; ++i)
        if (g() % 4 == 0) { c.idx.push_back(i); c.val.push_back((double) (1 + g() % 3)); }
    if (c.idx.empty()) { c.idx = {(int) (g() % L.m)}; c.val = {2.0}; }
    L.cols.push_back(c);
  }
  return L;
}

static void build(LpBackend &B, const Lp &L, size_t ncols) {
  for (int i = 0; i < L.m; ++i) B.addRow({}, 'G', L.d[i]);
  for (size_t j = 0; j < ncols; ++j) B.addColumn(L.cols[j], 1.0, 1e30);
}

static void checkDuals(LpBackend &B, const Lp &L, size_t ncols) {
  const auto &y = B.duals(), &rc = B.reducedCosts();
  for (double v : y) CHECK(v >= -1e-9);
  for (size_t j = 0; j < ncols; ++j) {
    double r = 1.0;
    for (size_t k = 0; k < L.cols[j].idx.size(); ++k) r -= y[L.cols[j].idx[k]] * L.cols[j].val[k];
    CHECK(std::fabs(r - rc[j]) < 1e-7);
    CHECK(rc[j] > -1e-7);   // optimal: no negative reduced cost
  }
}

static void testInteger(const char *name) {
  for (int k = 3; k <= 9; k += 2) {
    auto B = makeBackend(name);
    if (!B) return;
    for (int i = 0; i < k; ++i) B->addRow({}, 'G', 1.0);
    std::vector<int> ic;
    for (int j = 0; j < k; ++j) ic.push_back(B->addColumn({{j, (j + 1) % k}, {1.0, 1.0}}, 1.0, 1.0));
    CHECK(B->solve(false) == Status::Optimal);
    CHECK(std::fabs(B->objective() - 0.5 * k) < 1e-9);
    CHECK(B->solveInteger(ic, 1000, 10) == Status::Optimal);
    CHECK(std::fabs(B->objective() - 0.5 * (k + 1)) < 1e-9);
    for (int j = 0; j < k; ++j) CHECK(std::fabs(B->primal()[(size_t) j] - std::round(B->primal()[(size_t) j])) < 1e-9);
    CHECK(B->solve(false) == Status::Optimal);   // the LP again
    CHECK(std::fabs(B->objective() - 0.5 * k) < 1e-9);
  }
  std::printf("solveInteger %s: odd-cycle covers k = 3..9 integral\n", name);
}

int main() {
  auto H = makeBackend("highs");
  const decltype(H) G;
  if (!H) { std::printf("highs not built\n"); return 1; }
  testInteger("highs");
  std::mt19937_64 g(2026);
  double tWarm[2] = {0, 0};
  int nWarm = 0;
  for (int t = 0; t < 50; ++t) {
    Lp L = randomLp(g);
    std::vector<std::unique_ptr<LpBackend>> Bs;
    Bs.push_back(makeBackend("highs"));
    std::vector<double> z;
    for (size_t b = 0; b < Bs.size(); ++b) {
      LpBackend &B = *Bs[b];
      build(B, L, L.cols.size() - 1);
      CHECK(B.solve(false) == Status::Optimal);
      checkDuals(B, L, L.cols.size() - 1);
      auto t0 = std::chrono::steady_clock::now();
      B.addColumn(L.cols.back(), 1.0, 1e30);
      CHECK(B.solve(true) == Status::Optimal);
      tWarm[b] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      checkDuals(B, L, L.cols.size());
      z.push_back(B.objective());
      // forbid the first non-singleton column, change a demand, add a row on existing columns
      B.setColUb(L.m, 0.0);
      B.setRhs(0, L.d[0] + 1);
      SparseRow r;
      for (int j = 0; j < B.numCols(); j += 3) { r.idx.push_back(j); r.val.push_back(1.0); }
      B.addRow(r, 'L', 1e6);
      CHECK(B.solve(true) == Status::Optimal);
      z.push_back(B.objective());
      auto C = B.clone();
      CHECK(C->solve(false) == Status::Optimal);
      CHECK(std::fabs(C->objective() - B.objective()) < 1e-9 * std::max(1.0, B.objective()));
      int before = B.numCols();
      std::vector<int> del;   // non-singleton columns only (singletons keep the LP feasible)
      for (int j = before - 1; j > L.m && (int) del.size() < 2; --j) del.insert(del.begin(), j);
      B.removeColumns(del);
      CHECK(B.numCols() == before - (int) del.size());
      CHECK(B.solve(true) == Status::Optimal);
      z.push_back(B.objective());
    }
    ++nWarm;
    if (Bs.size() == 2)
      for (size_t k = 0; k < 3; ++k) {
        double a = z[k], b = z[3 + k];
        if (std::fabs(a - b) > 1e-9 * std::max(1.0, std::fabs(a))) {
          std::fprintf(stderr, "LP %d step %zu: %.12g vs %.12g\n", t, k, a, b);
          CHECK(false);
        }
      }
  }
  std::printf("50 random RMPs: mean re-solve after one added column: highs %.2e s\n", tWarm[0] / nWarm);
  TEST_MAIN_END();
}
