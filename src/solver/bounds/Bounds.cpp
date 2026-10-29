// Bounds.cpp — L1, Martello–Toth L2, Lehmer bound LB(s).
#include <algorithm>
#include <cmath>
#include <numeric>

#include "lbp/Bounds.h"
#include "lbp/Kernels.h"

namespace lbp::bounds {
namespace {
__extension__ typedef __int128 i128;
}

int64_t L1(const Instance &in) {
  i128 W = 0;
  for (size_t i = 0; i < in.n(); ++i) W += (i128) in.w[i] * in.d[i];
  return static_cast<int64_t>((W + in.c - 1) / in.c);
}

int64_t L2(const Instance &in) {
  const int64_t c = in.c;
  std::vector<int64_t> alphas{0};
  for (size_t i = 0; i < in.n(); ++i)
    if (2 * in.w[i] <= c) alphas.push_back(in.w[i]);
  std::sort(alphas.begin(), alphas.end());
  alphas.erase(std::unique(alphas.begin(), alphas.end()), alphas.end());
  int64_t best = 0;
  for (int64_t a : alphas) {
    i128 n1 = 0, n2 = 0, s2 = 0, s3 = 0;
    for (size_t i = 0; i < in.n(); ++i) {
      const int64_t w = in.w[i], d = in.d[i];
      if (w > c - a) n1 += d;                       // J1
      else if (2 * w > c) { n2 += d; s2 += (i128) d * w; }   // J2: c - a >= w > c/2
      else if (w >= a) s3 += (i128) d * w;          // J3: c/2 >= w >= a
    }
    i128 rest = s3 - (n2 * c - s2), extra = rest > 0 ? (rest + c - 1) / c : 0;
    best = std::max(best, static_cast<int64_t>(n1 + n2 + extra));
  }
  return best;
}

LehmerLB lehmerBound(const Instance &in, double s, double dp_budget) {
  LehmerLB R;
  R.s = s;
  const size_t n = in.n();
  const int ni = static_cast<int>(n);
  const bool small = requiredKsConfig(in) == KsConfig::Small;
  const double wmax = static_cast<double>(*std::max_element(in.w.begin(), in.w.end()));
  double cost = 0;
  for (size_t i = 0; i < n; ++i) cost += std::floor(std::log2(static_cast<double>(in.d[i]))) + 1;
  cost *= static_cast<double>(in.c);
  std::vector<double> rel(n);   // (w/wmax)^s
  long double num = 0;
  for (size_t i = 0; i < n; ++i) {
    rel[i] = std::exp(s * (std::log((double) in.w[i]) - std::log(wmax)));
    num += (long double) in.d[i] * rel[i];
  }
  std::vector<int64_t> x(n);
  auto finishRatio = [&](long double Ms) {
    R.Ms = static_cast<double>(Ms);
    R.ratio = static_cast<double>(num / Ms);
    R.lb = static_cast<int64_t>(std::ceil(R.ratio * (1 - 1e-9)));
  };
  if (s == 1) {   // exact max load by bitsets
    R.engine = "bitset";
    int64_t load;
    int st = small ? kern::ssknapSubsetSumBestSmall(ni, in.c, in.w.data(), in.d.data(), x.data(), &load)
                   : kern::ssknapSubsetSumBestLarge(ni, in.c, in.w.data(), in.d.data(), x.data(), &load);
    if (st != kern::kOk || load <= 0) { R.status = "error"; return R; }
    i128 W = 0;
    for (size_t i = 0; i < n; ++i) W += (i128) in.w[i] * in.d[i];
    R.Ms = static_cast<double>(load) / wmax;
    R.ratio = static_cast<double>((long double) W / (long double) load);
    R.lb = static_cast<int64_t>((W + load - 1) / load);
    return R;
  }
  if (cost <= dp_budget) {
    R.engine = "ssknap";
    double z;
    int64_t load;
    int st = small ? kern::ssknapSolveSmall(ni, in.c, in.w.data(), in.d.data(), rel.data(), x.data(), &z, &load)
                   : kern::ssknapSolveLarge(ni, in.c, in.w.data(), in.d.data(), rel.data(), x.data(), &z, &load);
    if (st != kern::kOk || z <= 0) { R.status = "error"; return R; }
    finishRatio((long double) z * (1 + 1e-9L));
    return R;
  }
  kern::BouknapOut o;
  kern::Limits lim;
  std::vector<int64_t> p(n);
  bool exact = s == 2 || s == 3 || s == 4 || s == 6;
  for (size_t i = 0; i < n && exact; ++i) {
    i128 v = in.w[i];
    for (int k = 1; k < static_cast<int>(s); ++k) { v *= in.w[i]; if (v > (i128) (INT64_MAX >> 1)) { exact = false; break; } }
    if (exact) p[i] = static_cast<int64_t>(v);
  }
  if (exact) {
    if (small) kern::bouknapSolveSmall(ni, in.c, p.data(), in.w.data(), in.d.data(), 0, 0, false, 0, lim, o);
    else kern::bouknapSolveLarge(ni, in.c, p.data(), in.w.data(), in.d.data(), 0, 0, false, 0, lim, o);
    if (o.status == kern::kOk && o.z > 0) {
      R.engine = "bouknap";
      i128 numi = 0;
      for (size_t i = 0; i < n; ++i) numi += (i128) p[i] * in.d[i];
      R.Ms = static_cast<double>((long double) o.z / std::pow((long double) wmax, (long double) s));
      R.ratio = static_cast<double>((long double) numi / (long double) o.z);
      R.lb = static_cast<int64_t>((numi + o.z - 1) / o.z);
      return R;
    }
  }
  // scaled integer profits (scaling lemma): M_s <= (P* + N_max) / 2^30 in units of wmax^s;
  // one more N_max covers the rounding of (w/wmax)^s in double
  R.engine = "bouknap-scaled";
  for (size_t i = 0; i < n; ++i) p[i] = static_cast<int64_t>(std::floor(std::ldexp(rel[i], 30)));
  if (small) kern::bouknapSolveSmall(ni, in.c, p.data(), in.w.data(), in.d.data(), 0, 0, false, 0, lim, o);
  else kern::bouknapSolveLarge(ni, in.c, p.data(), in.w.data(), in.d.data(), 0, 0, false, 0, lim, o);
  if (o.status != kern::kOk) { R.status = "error"; return R; }
  finishRatio(std::ldexp((long double) (o.z + 2 * in.nMax()), -30));
  return R;
}

LehmerBounds lehmerBounds(const Instance &in, const std::vector<double> &grid, double dp_budget) {
  LehmerBounds B;
  for (double s : grid) {
    LehmerLB L = lehmerBound(in, s, dp_budget);
    if (L.status == "ok" && L.lb > B.lb) { B.lb = L.lb; B.best_s = s; }
    B.grid.push_back(L);
  }
  return B;
}

std::vector<double> lehmerDual(const Instance &in, const LehmerLB &L) {
  const double wmax = static_cast<double>(*std::max_element(in.w.begin(), in.w.end()));
  std::vector<double> pi(in.n(), 0.0);
  if (L.status != "ok" || L.Ms <= 0) return pi;
  for (size_t i = 0; i < in.n(); ++i)
    pi[i] = std::exp(L.s * (std::log((double) in.w[i]) - std::log(wmax))) / L.Ms * (1 - 1e-12);
  return pi;
}

StartDual bestLehmerDual(const Instance &in, const std::vector<double> &grid) {
  StartDual S;
  S.dpi = -1;
  for (double s : grid) {
    LehmerLB L = lehmerBound(in, s);
    if (L.status != "ok") continue;
    std::vector<double> pi = lehmerDual(in, L);
    double dpi = 0;
    for (size_t i = 0; i < in.n(); ++i) dpi += (double) in.d[i] * pi[i];
    if (dpi > S.dpi) { S.dpi = dpi; S.pi = pi; S.s = s; S.engine = L.engine; }
  }
  return S;
}

std::vector<double> wcDual(const Instance &in) {
  std::vector<double> pi(in.n());
  for (size_t i = 0; i < in.n(); ++i) pi[i] = (double) in.w[i] / (double) in.c;
  return pi;
}

}  // namespace lbp::bounds
