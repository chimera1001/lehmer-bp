// test_bounds.cpp — instance model and bounds.
//  - loadInstance on every BPPLIB file: aggregation (no duplicate weights, non-increasing,
//    D and W preserved), class detection (counts per class), known optima lookup;
//  - Lehmer duals pi^(s) are dual feasible (pi·a <= 1 for every pattern, enumerated) on
//    300 tiny instances, for every engine (bitset, ssknap, bouknap, bouknap-scaled forced
//    by dp_budget = 0); LB(s) <= ceil(z_LP) (explicit LP); the scaled engine is never
//    stronger than the exact one; bestLehmerDual maximizes d·pi over the grid.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <random>
#include <set>

#include "lbp/Bounds.h"
#include "lbp/LpBackend.h"
#include "lbp/Readers.h"
#include "testutil.h"

using namespace lbp;

static void allFiles() {
  KnownOptima K;
  std::string err;
  CHECK(K.load(std::string(LBP_REPO_DIR) + "/paper/known_optima.csv", &err));
  std::map<std::string, int> cls;
  int files = 0, merged = 0, withOpt = 0;
  for (auto &e : std::filesystem::recursive_directory_iterator(std::string(LBP_BENCH_DIR) + "/BPP_Benchmarks")) {
    if (!e.is_regular_file() || e.path().extension() != ".txt") continue;
    Instance raw, in;
    CHECK(readCsp(e.path().string(), raw, &err));
    CHECK(loadInstance(e.path().string(), in, &err, &K));
    ++files;
    cls[in.cls]++;
    if (in.n() < raw.n()) ++merged;
    CHECK(!in.cls.empty());
    CHECK(in.totalDemand() == raw.totalDemand());
    CHECK(in.totalWeight() == raw.totalWeight());
    for (size_t i = 1; i < in.n(); ++i) CHECK(in.w[i] < in.w[i - 1]);
    const KnownOptimum *k = K.find(in.name);
    CHECK(k != nullptr);
    if (in.opt > 0) ++withOpt;
  }
  std::printf("files %d, aggregated (duplicate weights merged) %d, with a published optimum %d; classes:", files, merged, withOpt);
  for (auto &kv : cls) std::printf(" %s=%d", kv.first.c_str(), kv.second);
  std::printf("\n");
  CHECK(files == 6195);
  const std::map<std::string, int> expect = {{"Falkenauer U", 80}, {"Falkenauer T", 80}, {"Scholl 1", 720}, {"Scholl 2", 480},
                                             {"Scholl 3", 10}, {"Waescher", 17}, {"Schwerin 1", 100}, {"Schwerin 2", 100},
                                             {"Hard28", 28}, {"Random", 3840}, {"GI", 240}, {"ANI", 250}, {"AI", 250}};
  CHECK(cls == expect);
}

static std::mt19937_64 rng(1010);
static int64_t uni(int64_t lo, int64_t hi) { return lo + (int64_t) (rng() % (uint64_t) (hi - lo + 1)); }

static void tinyDuals(int count) {
  int checks = 0;
  for (int k = 0; k < count; ++k) {
    Instance in;
    in.c = uni(10, 60);
    int n = (int) uni(1, 6);
    for (int i = 0; i < n; ++i) { in.w.push_back(uni(1, in.c)); in.d.push_back(uni(1, 4)); }
    aggregate(in);
    std::vector<std::vector<int>> P;
    std::vector<int> a(in.n(), 0);
    std::function<void(size_t, int64_t)> rec = [&](size_t j, int64_t left) {
      if (j == in.n()) { P.push_back(a); return; }
      for (int64_t t = 0; t <= in.d[j] && t * in.w[j] <= left; ++t) { a[j] = (int) t; rec(j + 1, left - t * in.w[j]); }
      a[j] = 0;
    };
    rec(0, in.c);
    auto B = lp::makeBackend("highs");
    for (size_t i = 0; i < in.n(); ++i) B->addRow({}, 'G', (double) in.d[i]);
    for (const auto &q : P) {
      lp::SparseCol c;
      for (size_t i = 0; i < in.n(); ++i) if (q[i]) { c.idx.push_back((int) i); c.val.push_back(q[i]); }
      if (!c.idx.empty()) B->addColumn(c, 1.0, 1e30);
    }
    CHECK(B->solve(false) == lp::Status::Optimal);
    const int64_t ceilz = (int64_t) std::ceil(B->objective() - 1e-9);
    for (double s : {1.0, 1.5, 2.0, 3.0, 4.0, 6.0})
      for (double budget : {3e8, 0.0}) {
        bounds::LehmerLB L = bounds::lehmerBound(in, s, budget);
        CHECK(L.status == "ok");
        std::vector<double> pi = bounds::lehmerDual(in, L);
        for (const auto &q : P) {
          double v = 0;
          for (size_t i = 0; i < in.n(); ++i) v += q[i] * pi[i];
          if (v > 1 + 1e-12) { std::fprintf(stderr, "s=%g %s: pi·a = %.15g\n", s, L.engine.c_str(), v); CHECK(false); break; }
        }
        CHECK(L.lb <= ceilz);
        if (budget == 0) {
          bounds::LehmerLB E = bounds::lehmerBound(in, s, 3e8);
          CHECK(L.ratio <= E.ratio * (1 + 1e-8));   // ssknap keeps a 1e-9 safety factor
          if (s == 1) CHECK(L.engine == "bitset");
          else if (s == 1.5) CHECK(L.engine == "bouknap-scaled");
          else CHECK(L.engine == "bouknap");
        }
        ++checks;
      }
    bounds::StartDual S = bounds::bestLehmerDual(in);
    for (double s : {1.0, 1.5, 2.0, 3.0, 4.0, 6.0}) CHECK(bounds::lehmerBound(in, s).ratio <= S.dpi * (1 + 1e-9));
  }
  std::printf("tiny instances: %d, %d (s, engine) dual-feasibility checks\n", count, checks);
}

int main() {
  allFiles();
  tinyDuals(300);
  TEST_MAIN_END();
}
