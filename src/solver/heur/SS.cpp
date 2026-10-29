// SS.cpp — suddency heuristics SS-s and the portfolio.
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <numeric>
#include <cstdio>
#include <set>

#include "lbp/Heuristics.h"
#include "lbp/Kernels.h"

namespace lbp::heur {
namespace {

__extension__ typedef __int128 i128;

double nowSec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// integer w^s for s in {1,2,3}; false if it does not fit in int64
bool intPower(int64_t w, double s, int64_t &out) {
  i128 v = w;
  for (int k = 1; k < static_cast<int>(s); ++k) v *= w;
  if (v > (i128) INT64_MAX) return false;
  out = static_cast<int64_t>(v);
  return true;
}

}  // namespace

double ssPlusOrder(int64_t c) {
  const double cc = std::max<double>(3.0, static_cast<double>(c));
  return 1.0 + 1.0 / (4.0 * cc * std::log(cc));
}

SsResult ssHeuristic(const Instance &in, const SsOptions &opt) {
  SsResult R;
  const double t0 = nowSec();
  if (!opt.plus && std::isinf(opt.s)) {
    R.engine = "ffd";
    R.packing = ffd(in);
    R.seconds = nowSec() - t0;
    return R;
  }
  const size_t n = in.n();
  const int64_t c = in.c, half = (c + 1) / 2;
  const bool small = requiredKsConfig(in) == KsConfig::Small;
  const double s = opt.plus ? ssPlusOrder(c) : opt.s;
  double cost = 0;
  for (size_t i = 0; i < n; ++i) cost += std::floor(std::log2(static_cast<double>(in.d[i]))) + 1;
  cost *= static_cast<double>(c);
  const bool integral = !opt.plus && (s == 1 || s == 2 || s == 3);
  if (!opt.plus && s == 1) {
    // bitset rows: one per type, c/64 + 1 words each
    const double bytes = static_cast<double>(n) * (static_cast<double>(c / 64) + 1) * 8;
    R.engine = bytes <= 4.0 * (1u << 30) ? "bitset" : "bouknap";
  } else if (opt.plus) {
    R.engine = cost <= opt.dp_budget ? "ssknap" : "bouknap-lex";
  } else if (!integral && (c >= opt.large_c || cost > opt.dp_budget)) {
    R.engine = "bouknap-scaled";
  } else if (cost <= opt.dp_budget) {
    R.engine = "ssknap";
  } else {
    R.engine = "bouknap";
  }

  std::vector<size_t> order(n);   // types by non-increasing weight
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return in.w[a] > in.w[b]; });
  std::vector<int64_t> dbar = in.d;
  int64_t left = in.totalDemand();
  std::vector<int64_t> kw, km, kp, kx;
  std::vector<double> kpd;
  std::vector<size_t> kid;
  const double deadline = opt.time_limit > 0 ? t0 + opt.time_limit : 0;
  // bouknap-lex: p_i = w_i M + floor(K w_i ln w_i); the load dominates because K * T <= K c ln c < M
  int64_t lexM = 0;
  double lexK = 0;
  if (R.engine == "bouknap-lex") {
    const double cd = static_cast<double>(std::max<int64_t>(c, 3));
    const double m1 = std::ldexp(1.0, 62) / (cd * (cd + 1)), m2 = std::ldexp(1.0, 61) / (cd * (double) (n + 1));
    lexM = static_cast<int64_t>(std::min(m1, m2));
    lexK = std::floor(static_cast<double>(lexM - 1) / (cd * std::log(cd) + 1));
    if (lexM < 2) { R.status = "n/a"; R.seconds = nowSec() - t0; return R; }
  }

  while (left > 0) {
    if (deadline > 0 && nowSec() > deadline) { R.status = "timeout"; break; }
    // seed
    long seed = -1;
    for (size_t i : order) {
      if (dbar[i] == 0) continue;
      if (opt.seed == Seed::Largest) { seed = static_cast<long>(i); }
      else if (opt.seed == Seed::LargeItems && in.w[i] >= half) { seed = static_cast<long>(i); }
      break;   // only the largest residual type is a candidate
    }
    int64_t cap = c;
    if (seed >= 0) { cap -= in.w[seed]; dbar[seed]--; }
    // knapsack over the residual types that fit
    kw.clear(); km.clear(); kp.clear(); kpd.clear(); kid.clear();
    double wmax = 0;
    for (size_t i : order) if (dbar[i] > 0 && in.w[i] <= cap) { wmax = std::max(wmax, (double) in.w[i]); }
    for (size_t i : order) {
      if (dbar[i] == 0 || in.w[i] > cap) continue;
      kw.push_back(in.w[i]); km.push_back(dbar[i]); kid.push_back(i);
      // scale-free profits: (w / wmax)^s (keeps the largest item at 1)
      const double rel = std::exp(s * (std::log((double) in.w[i]) - std::log(wmax)));
      kpd.push_back(rel);
      if (R.engine == "bouknap") {
        int64_t q;
        if (!intPower(in.w[i], s, q)) { R.status = "n/a"; break; }
        kp.push_back(q);
      } else if (R.engine == "bouknap-scaled") {
        kp.push_back(std::max<int64_t>(1, static_cast<int64_t>(std::floor(std::ldexp(rel, 30)))));
      } else if (R.engine == "bouknap-lex") {
        const double wd = static_cast<double>(in.w[i]);
        kp.push_back(in.w[i] * lexM + static_cast<int64_t>(std::floor(lexK * wd * std::log(wd))));
      }
    }
    if (R.status != "ok") break;
    std::vector<int32_t> bin(n, 0);
    if (seed >= 0) { bin[seed] = 1; }
    if (!kw.empty()) {
      const int k = static_cast<int>(kw.size());
      kx.assign(k, 0);
      int st;
      if (R.engine == "ssknap") {
        double z;
        int64_t load;
        st = small ? kern::ssknapSolveSmall(k, cap, kw.data(), km.data(), kpd.data(), kx.data(), &z, &load)
                   : kern::ssknapSolveLarge(k, cap, kw.data(), km.data(), kpd.data(), kx.data(), &z, &load);
      } else if (R.engine == "bitset") {
        int64_t load;
        st = small ? kern::ssknapSubsetSumBestSmall(k, cap, kw.data(), km.data(), kx.data(), &load)
                   : kern::ssknapSubsetSumBestLarge(k, cap, kw.data(), km.data(), kx.data(), &load);
      } else {
        kern::BouknapOut o;
        kern::Limits lim;
        if (small) kern::bouknapSolveSmall(k, cap, kp.data(), kw.data(), km.data(), 0, 0, false, 0, lim, o);
        else kern::bouknapSolveLarge(k, cap, kp.data(), kw.data(), km.data(), 0, 0, false, 0, lim, o);
        st = o.status;
        if (st == kern::kOk) for (int j = 0; j < k; ++j) kx[j] = o.x[j];
      }
      R.kernel_calls++;
      if (st != kern::kOk) { R.status = st == kern::kOverflow ? "n/a" : "error"; break; }
      for (int j = 0; j < k; ++j) { bin[kid[j]] += static_cast<int32_t>(kx[j]); dbar[kid[j]] -= kx[j]; }
    }
    int64_t cnt = 0;
    for (size_t i = 0; i < n; ++i) cnt += bin[i];
    if (cnt == 0) { R.status = "error"; break; }   // cannot happen: every residual item fits alone
    left -= cnt;
    R.packing.bins.push_back(std::move(bin));
  }
  R.seconds = nowSec() - t0;
  return R;
}

std::vector<Variant> defaultVariants() {
  auto ss = [](const char *name, double s, Seed sd) {
    Variant v;
    v.name = name;
    v.opt.s = s;
    v.opt.seed = sd;
    return v;
  };
  std::vector<Variant> V = {ss("SS-1", 1, Seed::None),         ss("SS-1.5", 1.5, Seed::None),
                            ss("SS-2", 2, Seed::None),         ss("MBS'-1.5", 1.5, Seed::Largest),
                            ss("MBS'-2", 2, Seed::Largest),    ss("subset-sum-n", 1, Seed::LargeItems)};
  Variant f;
  f.kind = Variant::FFD; f.name = "FFD"; V.push_back(f);
  f.kind = Variant::BFD; f.name = "BFD"; V.push_back(f);
  return V;
}

std::vector<Variant> measuredVariants() {
  // drop rule on the full benchmark:
  // SS-2 costs 58.8 % of the portfolio time and its removal raises the UB on no instance -> dropped
  std::vector<Variant> V;
  for (auto &v : defaultVariants())
    if (v.name != "SS-2") V.push_back(v);
  return V;
}

std::vector<Variant> variantsByName(const std::string &name) {
  if (name == "fit") {   // FFD and BFD only
    std::vector<Variant> V;
    for (auto &v : defaultVariants())
      if (v.kind != Variant::SS) V.push_back(v);
    return V;
  }
  return name == "full" ? defaultVariants() : measuredVariants();
}

namespace {
void runVariant(const Instance &in, const Variant &v, double time_limit_each, SsResult &out) {
  if (v.kind == Variant::SS) {
    SsOptions o = v.opt;
    if (time_limit_each > 0) o.time_limit = time_limit_each;
    out = ssHeuristic(in, o);
  } else {
    const double t0 = nowSec();
    out.engine = v.kind == Variant::FFD ? "ffd" : "bfd";
    out.packing = v.kind == Variant::FFD ? ffd(in) : bfd(in);
    out.seconds = nowSec() - t0;
  }
}
// stage-2 order of the staged portfolio: cheapest first by the S2 per-variant totals over the
// 6 195 instances
int stage2Rank(const std::string &name) {
  static const char *const order[] = {"MBS'-1.5", "MBS'-2", "SS-1", "SS-1.5", "SS-2"};
  for (int k = 0; k < 5; ++k)
    if (name == order[k]) return k;
  return 5;
}
}  // namespace

Portfolio runPortfolio(const Instance &in, const std::vector<Variant> &V, double time_limit_each, int threads, int64_t stopAt,
                       bool staged) {
  Portfolio P;
  P.runs.resize(V.size());
  for (const auto &v : V) P.names.push_back(v.name);
  omp_set_dynamic(0);
  auto best = [&] {
    int64_t u = -1;
    for (const auto &r : P.runs)
      if (r.status == "ok" && !r.packing.bins.empty() && (u < 0 || r.packing.nbins() < u)) u = r.packing.nbins();
    return u;
  };
  // unstaged order (V) with the stop at UB = stopAt kept (one thread: one variant at a time; more threads:
  // all of them in parallel, as unstaged)
  const bool stopOnly = stopAt > 0 && !staged && threads <= 1;
  if (stopOnly) {
    for (size_t j = 0; j < V.size(); ++j) { P.runs[j].status = "skipped"; P.runs[j].seconds = -1; }
    for (size_t j = 0; j < V.size(); ++j) {
      P.runs[j].status = "ok";
      P.runs[j].seconds = 0;
      runVariant(in, V[j], time_limit_each, P.runs[j]);
      if (best() == stopAt) break;
    }
  }
  std::vector<long> first, second;
  for (long j = 0; j < static_cast<long>(V.size()) && !stopOnly; ++j) {
    const bool s1 = V[j].kind != Variant::SS || V[j].name == "subset-sum-n";
    (stopAt > 0 && staged && !s1 ? second : first).push_back(j);
  }
  // unstaged: every variant (the expensive SS runs first in V, dynamic schedule); staged: FFD, BFD, subset-sum-n
#pragma omp parallel for num_threads(std::max(1, threads)) schedule(dynamic, 1)
  for (long q = 0; q < static_cast<long>(first.size()); ++q) runVariant(in, V[first[q]], time_limit_each, P.runs[first[q]]);
  if (!second.empty()) {
    std::stable_sort(second.begin(), second.end(), [&](long a, long b) { return stage2Rank(V[a].name) < stage2Rank(V[b].name); });
    for (long j : second) { P.runs[j].status = "skipped"; P.runs[j].seconds = -1; }
    if (best() != stopAt) {
      if (threads <= 1) {   // cheapest first, stop at UB = stopAt (deterministic order)
        for (long j : second) {
          P.runs[j].status = "ok";
          P.runs[j].seconds = 0;
          runVariant(in, V[j], time_limit_each, P.runs[j]);
          if (best() == stopAt) break;
        }
      } else {
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (long q = 0; q < static_cast<long>(second.size()); ++q) {
          P.runs[second[q]].status = "ok";
          P.runs[second[q]].seconds = 0;
          runVariant(in, V[second[q]], time_limit_each, P.runs[second[q]]);
        }
      }
    }
  }
  std::set<std::vector<int32_t>> pats;
  for (size_t j = 0; j < P.runs.size(); ++j) {
    const auto &r = P.runs[j];
    if (r.status != "ok") continue;
    if (P.ub < 0 || r.packing.nbins() < P.ub) { P.ub = r.packing.nbins(); P.best = static_cast<int>(j); }
    for (const auto &b : r.packing.bins) pats.insert(b);
  }
  P.patterns.assign(pats.begin(), pats.end());
  return P;
}

Portfolio portfolio(const Instance &in, double time_limit_each, int threads) {
  return runPortfolio(in, defaultVariants(), time_limit_each, threads);
}

Portfolio portfolio(const Instance &in, const std::vector<double> &ss, const std::vector<Seed> &seeds,
                    double time_limit_each, int threads) {
  std::vector<Variant> V;
  for (double s : ss)
    for (Seed sd : seeds) {
      if (std::isinf(s) && sd != Seed::None) continue;   // SS-inf = FFD for every seed rule
      Variant v;
      v.opt.s = s;
      v.opt.seed = sd;
      char b[48];
      std::snprintf(b, sizeof b, "%s-%g", sd == Seed::None ? "SS" : sd == Seed::Largest ? "MBS'" : "SSN", s);
      v.name = b;
      V.push_back(v);
    }
  return runPortfolio(in, V, time_limit_each, threads);
}

}  // namespace lbp::heur
