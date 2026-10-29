// GCheck.cpp — the certified search restricted to a fixed graph.
#include "lbp/GCheck.h"

#include <cmath>
#include <cstdio>
#include <map>

#include "lbp/ColumnPool.h"
#include "lbp/Pricer.h"

namespace lbp::bp {

namespace {

struct GNode {
  std::vector<cg::PairRow> pairs;
  std::vector<int> cols;     // the parent's LP columns (warm start)
  long depth = 0;
};

bool coverOk(const Instance &in, const cg::KeptGraph &G, const std::vector<std::vector<int32_t>> &bins, const std::vector<int64_t> &rhs,
             const std::vector<int64_t> &cap, int64_t T) {
  if (static_cast<int64_t>(bins.size()) > T) return false;
  std::vector<int64_t> cov(in.n(), 0);
  for (const auto &b : bins) {
    if (!G.hasPath(b)) return false;
    int64_t w = 0;
    for (size_t i = 0; i < in.n(); ++i) {
      if (b[i] > cap[i]) return false;
      cov[i] += b[i];
      w += static_cast<int64_t>(b[i]) * in.w[i];
    }
    if (w > in.c) return false;
  }
  for (size_t i = 0; i < in.n(); ++i)
    if (cov[i] < rhs[i]) return false;
  return true;
}

}  // namespace

GCheckResult gcheck(const Instance &in, std::shared_ptr<const cg::KeptGraph> G, const std::vector<int64_t> &rhs, const std::vector<int64_t> &cap,
                    int64_t T, double timeLimit, const cg::CgOptions &base) {
  const double t0 = cg::steadyNow();
  GCheckResult R;
  auto left = [&] { return timeLimit - (cg::steadyNow() - t0); };
  auto done = [&](const char *v) { R.verdict = v; R.t = cg::steadyNow() - t0; return R; };
  const size_t n = in.n();
  bool anyDemand = false;
  for (size_t i = 0; i < n; ++i) anyDemand |= rhs[i] > 0;
  if (!anyDemand) return done(T >= 0 ? "feasible" : "infeasible");
  if (T <= 0) return done("infeasible");
  if (!G || G->empty()) return done("infeasible");   // demand > 0 and no path: an integer test
  cg::ColumnPool pool(in);
  cg::InitData D;
  D.ub = T + 1;
  std::vector<GNode> stack(1);
  long unresolved = 0;
  while (!stack.empty()) {
    if (left() <= 0) return done("limit");
    GNode nd = std::move(stack.back());
    stack.pop_back();
    ++R.nodes;
    R.max_depth = std::max(R.max_depth, nd.depth);
    cg::NodeSpec sp;
    sp.rhs = rhs;
    sp.cap = cap;
    sp.pairs = nd.pairs;
    sp.ub = T + 1;
    sp.fixedBins = 0;
    sp.exchanges = false;
    sp.graph = G;
    sp.cols = nd.cols;
    cg::CgOptions co = base;
    co.time_limit = std::max(0.01, left());
    co.threads = 1;
    co.log = 0;
    co.farkas = true;
    const cg::CgResult cr = cg::runColGen(in, D, co, pool, &sp);
    R.cg_iters += cr.iters;
    if (cr.status == "timeout") return done("limit");
    if (cr.status.rfind("lp-", 0) == 0 || cr.status == "error") return done("unresolved");
    if (cr.lb >= T + 1) { ++R.bound_closures; continue; }        // certified bound (exact DAG pricing)
    if (cr.lp_infeasible) { ++R.farkas_closures; continue; }      // verified Farkas certificate
    if (cr.lambda.empty()) { ++unresolved; continue; }
    bool integral = true;
    for (const auto &l : cr.lambda) integral &= std::fabs(l.second - std::round(l.second)) <= 1e-6;
    if (integral && !cr.art_left) {
      std::vector<std::vector<int32_t>> bins;
      for (const auto &l : cr.lambda)
        for (long t = 0; t < std::lround(l.second); ++t) bins.push_back(pool.dense(static_cast<size_t>(l.first)));
      if (coverOk(in, *G, bins, rhs, cap, T)) { R.bins = std::move(bins); return done("feasible"); }
      ++unresolved;   // integral with more than T paths but a bound <= T: not certified either way
      continue;
    }
    // branching rows: the most fractional pair y_ij, else the most fractional count z_ik (types with d̄ > 1)
    std::map<std::pair<int, int>, double> y, z;
    for (const auto &l : cr.lambda) {
      const auto &E = pool[static_cast<size_t>(l.first)].entries;
      for (size_t a = 0; a < E.size(); ++a) {
        for (size_t b = a + 1; b < E.size(); ++b) y[{E[a].first, E[b].first}] += l.second;
        if (rhs[static_cast<size_t>(E[a].first)] > 1)
          for (int k = 1; k <= E[a].second; ++k) z[{E[a].first, k}] += l.second;
      }
    }
    auto mostFrac = [](const std::map<std::pair<int, int>, double> &M, std::pair<int, int> &arg, double &val) {
      double best = 1e-6;
      arg = {-1, -1};
      for (const auto &e : M) {
        const double f = e.second - std::floor(e.second), v = std::min(f, 1 - f);
        if (v > best + 1e-12) { best = v; arg = e.first; val = e.second; }
      }
    };
    std::pair<int, int> bp, bz;
    double yb = 0, zb = 0;
    mostFrac(y, bp, yb);
    mostFrac(z, bz, zb);
    cg::PairRow row;
    double val = 0;
    if (bp.first >= 0) { row.i = bp.first; row.j = bp.second; val = yb; }
    else if (bz.first >= 0) { row.i = row.j = bz.first; row.k = bz.second; val = zb; }
    else { ++unresolved; continue; }   // λ fractional with every pair and count row integral (no column branching here)
    GNode L = nd, Gc = nd;
    L.depth = Gc.depth = nd.depth + 1;
    L.cols = Gc.cols = cr.lpCols;
    cg::PairRow rl = row, rg = row;
    rl.sense = 'L';
    rl.rhs = std::floor(val);
    rg.sense = 'G';
    rg.rhs = std::ceil(val);
    L.pairs.push_back(rl);
    Gc.pairs.push_back(rg);
    stack.push_back(std::move(L));
    stack.push_back(std::move(Gc));
  }
  return done(unresolved > 0 ? "unresolved" : "infeasible");
}

bool gcheckSave(const std::string &path, const std::string &instancePath, const std::vector<int64_t> &rhs, const std::vector<int64_t> &cap,
                int64_t T, const cg::KeptGraph &G) {
  FILE *f = std::fopen(path.c_str(), "w");
  if (!f) return false;
  std::fprintf(f, "gcheck 1\n%s\n%zu %lld\n", instancePath.c_str(), rhs.size(), (long long) T);
  for (size_t i = 0; i < rhs.size(); ++i) std::fprintf(f, "%lld %lld\n", (long long) rhs[i], (long long) (i < cap.size() ? cap[i] : 0));
  const bool ok = std::fclose(f) == 0;
  return ok && G.saveFile(path + ".graph");
}

bool gcheckLoad(const std::string &path, std::string &instancePath, std::vector<int64_t> &rhs, std::vector<int64_t> &cap, int64_t &T,
                cg::KeptGraph &G) {
  FILE *f = std::fopen(path.c_str(), "r");
  if (!f) return false;
  char line[4096] = {0};
  int ver = 0;
  size_t n = 0;
  long long t = 0;
  char tag[16] = {0};
  bool ok = std::fgets(line, sizeof line, f) && std::sscanf(line, "%15s %d", tag, &ver) == 2 && std::string(tag) == "gcheck";
  std::string ip;
  if (ok && std::fgets(line, sizeof line, f)) {   // the instance path (may contain spaces)
    ip = line;
    while (!ip.empty() && (ip.back() == '\n' || ip.back() == '\r')) ip.pop_back();
  } else {
    ok = false;
  }
  ok = ok && std::fscanf(f, "%zu %lld", &n, &t) == 2;
  rhs.assign(n, 0);
  cap.assign(n, 0);
  for (size_t i = 0; i < n && ok; ++i) {
    long long a = 0, b = 0;
    ok = std::fscanf(f, "%lld %lld", &a, &b) == 2;
    rhs[i] = a;
    cap[i] = b;
  }
  std::fclose(f);
  instancePath = ip;
  T = t;
  return ok && G.loadFile(path + ".graph");
}

}  // namespace lbp::bp
