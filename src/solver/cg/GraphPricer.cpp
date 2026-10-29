// GraphPricer.cpp — see GraphPricer.h.
#include "lbp/GraphPricer.h"

#include <algorithm>
#include <limits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <queue>
#include <set>
#include <unordered_map>

namespace lbp::cg {
namespace {

// nuBar = (P* + err) / S - 1 rounded up (P* can exceed 2^53, where the double conversion rounds to nearest)
template <class E>
double nuUp(int64_t best, E err, double S) {
  const long double v = (static_cast<long double>(best) + static_cast<long double>(err)) / static_cast<long double>(S) - 1.0L;
  double d = static_cast<double>(v);
  if (static_cast<long double>(d) < v) d = std::nextafter(d, std::numeric_limits<double>::infinity());
  return d;
}


double nowSec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

// ================================================================ KeptGraph

bool KeptGraph::build(const Instance &in, std::vector<Arc> A, int32_t nvert) {
  const bool dbg = std::getenv("LBP_DEBUG_KG") != nullptr;
  auto fail = [&](const char *why, const Arc &a) {
    if (dbg) std::fprintf(stderr, "KeptGraph::build: %s (arc %d -> %d type %d k %d, nv %d)\n", why, a.tail, a.head, a.type, a.k, nvert);
    return false;
  };
  n = static_cast<int32_t>(in.n());
  c = in.c;
  if (nvert < 2) return false;
  layer.assign(static_cast<size_t>(nvert), -1);
  load.assign(static_cast<size_t>(nvert), -1);
  layer[0] = 0;
  load[0] = 0;
  layer[static_cast<size_t>(nvert - 1)] = n;
  for (const Arc &a : A) {
    if (a.tail < 0 || a.head <= a.tail || a.head >= nvert) return fail("ids", a);
    if (a.type < 0) continue;
    if (a.type >= n || a.k < 1) return fail("type", a);
    auto set = [&](int32_t v, int32_t l) {
      int32_t &x = layer[static_cast<size_t>(v)];
      if (x >= 0 && x != l) return false;
      x = l;
      return true;
    };
    if (!set(a.tail, a.type) || !set(a.head, a.type + 1)) return fail("layer", a);
  }
  std::stable_sort(A.begin(), A.end(), [](const Arc &x, const Arc &y) { return x.tail != y.tail ? x.tail < y.tail : x.head < y.head; });
  for (const Arc &a : A) {
    if (layer[static_cast<size_t>(a.tail)] < 0 || layer[static_cast<size_t>(a.head)] < 0) return fail("no layer", a);
    // an item arc goes up at least one layer; a skip arc into the terminal may start at layer n (it spans no type)
    if (layer[static_cast<size_t>(a.head)] < layer[static_cast<size_t>(a.tail)] + (a.type >= 0 ? 1 : 0)) return fail("layer order", a);
    const int64_t lt = load[static_cast<size_t>(a.tail)];
    if (lt < 0) continue;   // a tail never reached from the source (dropped by pruneMerge)
    if (a.head == nvert - 1) continue;
    const int64_t lh = lt + (a.type >= 0 ? static_cast<int64_t>(a.k) * in.w[static_cast<size_t>(a.type)] : 0);
    int64_t &x = load[static_cast<size_t>(a.head)];
    if (x >= 0 && x != lh) return fail("load", a);
    x = lh;
  }
  arcs = std::move(A);
  first.clear();
  pruneMerge();
  return true;
}

void KeptGraph::pruneMerge() {
  const int32_t NV = nv();
  // CSR of the current arc list (sorted by tail)
  std::stable_sort(arcs.begin(), arcs.end(), [](const Arc &x, const Arc &y) { return x.tail != y.tail ? x.tail < y.tail : x.head < y.head; });
  std::vector<char> fw(static_cast<size_t>(NV), 0), bw(static_cast<size_t>(NV), 0);
  fw[0] = 1;
  for (const Arc &a : arcs)
    if (fw[static_cast<size_t>(a.tail)]) fw[static_cast<size_t>(a.head)] = 1;
  bw[static_cast<size_t>(NV - 1)] = 1;
  for (size_t e = arcs.size(); e-- > 0;)
    if (bw[static_cast<size_t>(arcs[e].head)]) bw[static_cast<size_t>(arcs[e].tail)] = 1;
  std::vector<Arc> keep;
  keep.reserve(arcs.size());
  for (const Arc &a : arcs)
    if (fw[static_cast<size_t>(a.tail)] && bw[static_cast<size_t>(a.head)]) keep.push_back(a);
  // merge: a vertex (not source / terminal) whose only out arc is a skip arc ends its in arcs at that arc's head
  std::vector<int32_t> outCnt(static_cast<size_t>(NV), 0), skipHead(static_cast<size_t>(NV), -1);
  for (const Arc &a : keep) {
    ++outCnt[static_cast<size_t>(a.tail)];
    if (a.type < 0) skipHead[static_cast<size_t>(a.tail)] = a.head;
  }
  std::vector<int32_t> fin(static_cast<size_t>(NV));
  std::vector<char> merged(static_cast<size_t>(NV), 0);
  for (int32_t v = NV - 1; v >= 0; --v) {
    fin[static_cast<size_t>(v)] = v;
    if (v == 0 || v == NV - 1) continue;
    if (outCnt[static_cast<size_t>(v)] == 1 && skipHead[static_cast<size_t>(v)] >= 0) {
      merged[static_cast<size_t>(v)] = 1;
      fin[static_cast<size_t>(v)] = fin[static_cast<size_t>(skipHead[static_cast<size_t>(v)])];
    }
  }
  std::vector<int32_t> id(static_cast<size_t>(NV), -1);
  int32_t m = 0;
  for (int32_t v = 0; v < NV; ++v)
    if ((v == 0 || v == NV - 1 || (fw[static_cast<size_t>(v)] && bw[static_cast<size_t>(v)])) && !merged[static_cast<size_t>(v)]) id[static_cast<size_t>(v)] = m++;
  std::vector<int32_t> nl(static_cast<size_t>(m));
  std::vector<int64_t> nld(static_cast<size_t>(m));
  for (int32_t v = 0; v < NV; ++v)
    if (id[static_cast<size_t>(v)] >= 0) { nl[static_cast<size_t>(id[static_cast<size_t>(v)])] = layer[static_cast<size_t>(v)]; nld[static_cast<size_t>(id[static_cast<size_t>(v)])] = load[static_cast<size_t>(v)]; }
  std::vector<Arc> out;
  out.reserve(keep.size());
  itemArcs = 0;
  for (const Arc &a : keep) {
    if (merged[static_cast<size_t>(a.tail)]) continue;   // the merged vertex's skip arc
    Arc b = a;
    b.tail = id[static_cast<size_t>(a.tail)];
    b.head = id[static_cast<size_t>(fin[static_cast<size_t>(a.head)])];
    if (b.tail < 0 || b.head < 0) continue;
    out.push_back(b);
    if (b.type >= 0) ++itemArcs;
  }
  layer.swap(nl);
  load.swap(nld);
  std::stable_sort(out.begin(), out.end(), [](const Arc &x, const Arc &y) { return x.tail != y.tail ? x.tail < y.tail : x.head < y.head; });
  arcs.swap(out);
  first.assign(static_cast<size_t>(m) + 1, 0);
  for (const Arc &a : arcs) ++first[static_cast<size_t>(a.tail) + 1];
  for (int32_t v = 0; v < m; ++v) first[static_cast<size_t>(v) + 1] += first[static_cast<size_t>(v)];
}

bool KeptGraph::saveFile(const std::string &path) const {
  FILE *f = std::fopen(path.c_str(), "w");
  if (!f) return false;
  std::fprintf(f, "keptgraph 1\n%d %lld %d %zu %lld\n", n, (long long) c, nv(), arcs.size(), (long long) itemArcs);
  for (int32_t v = 0; v < nv(); ++v) std::fprintf(f, "%d %lld\n", layer[static_cast<size_t>(v)], (long long) load[static_cast<size_t>(v)]);
  for (const auto &a : arcs) std::fprintf(f, "%d %d %d %d\n", a.tail, a.head, a.type, a.k);
  return std::fclose(f) == 0;
}

bool KeptGraph::loadFile(const std::string &path) {
  FILE *f = std::fopen(path.c_str(), "r");
  if (!f) return false;
  char tag[32] = {0};
  int ver = 0, nn = 0, NV = 0;
  long long cc = 0, ia = 0;
  size_t na = 0;
  bool ok = std::fscanf(f, "%31s %d", tag, &ver) == 2 && std::string(tag) == "keptgraph" && ver == 1 &&
            std::fscanf(f, "%d %lld %d %zu %lld", &nn, &cc, &NV, &na, &ia) == 5 && NV >= 2;
  if (ok) {
    n = nn;
    c = cc;
    itemArcs = ia;
    layer.assign(static_cast<size_t>(NV), 0);
    load.assign(static_cast<size_t>(NV), 0);
    for (int32_t v = 0; v < NV && ok; ++v) {
      long long l = 0;
      ok = std::fscanf(f, "%d %lld", &layer[static_cast<size_t>(v)], &l) == 2;
      load[static_cast<size_t>(v)] = l;
    }
    arcs.assign(na, Arc());
    for (size_t e = 0; e < na && ok; ++e) ok = std::fscanf(f, "%d %d %d %d", &arcs[e].tail, &arcs[e].head, &arcs[e].type, &arcs[e].k) == 4;
  }
  std::fclose(f);
  if (!ok) return false;
  first.assign(static_cast<size_t>(NV) + 1, 0);   // CSR (arcs are sorted by tail)
  for (const auto &a : arcs) ++first[static_cast<size_t>(a.tail) + 1];
  for (int32_t v = 0; v < NV; ++v) first[static_cast<size_t>(v) + 1] += first[static_cast<size_t>(v)];
  return true;
}

KeptGraph KeptGraph::filter(const std::vector<char> &keep) const {
  KeptGraph G;
  G.n = n;
  G.c = c;
  G.layer = layer;
  G.load = load;
  G.arcs.reserve(arcs.size());
  for (size_t e = 0; e < arcs.size(); ++e)
    if (e < keep.size() && keep[e]) G.arcs.push_back(arcs[e]);
  G.pruneMerge();
  return G;
}

bool KeptGraph::hasPath(const std::vector<int32_t> &a) const {
  if (static_cast<int32_t>(a.size()) != n || arcs.empty()) return false;
  int32_t v = 0;
  while (v != term()) {
    const int32_t l = layer[static_cast<size_t>(v)];
    const int32_t want = l < n ? a[static_cast<size_t>(l)] : 0;
    int32_t nxt = -1;
    for (int32_t e = first[static_cast<size_t>(v)]; e < first[static_cast<size_t>(v) + 1]; ++e) {
      const Arc &x = arcs[static_cast<size_t>(e)];
      if ((want > 0 && x.type == l && x.k == want) || (want == 0 && x.type < 0)) { nxt = x.head; break; }
    }
    if (nxt < 0) return false;
    const int32_t lb = layer[static_cast<size_t>(nxt)];
    for (int32_t t = l + (want > 0 ? 1 : 0); t < lb; ++t)
      if (a[static_cast<size_t>(t)] != 0) return false;
    v = nxt;
  }
  return true;
}

bool KeptGraph::pathArcs(const std::vector<int32_t> &a, std::vector<int32_t> &out) const {
  out.clear();
  if (static_cast<int32_t>(a.size()) != n || arcs.empty()) return false;
  int32_t v = 0;
  while (v != term()) {
    const int32_t l = layer[static_cast<size_t>(v)];
    const int32_t want = l < n ? a[static_cast<size_t>(l)] : 0;
    int32_t ee = -1;
    for (int32_t e = first[static_cast<size_t>(v)]; e < first[static_cast<size_t>(v) + 1]; ++e) {
      const Arc &x = arcs[static_cast<size_t>(e)];
      if ((want > 0 && x.type == l && x.k == want) || (want == 0 && x.type < 0)) { ee = e; break; }
    }
    if (ee < 0) return false;
    const int32_t h = arcs[static_cast<size_t>(ee)].head;
    for (int32_t t = l + (want > 0 ? 1 : 0); t < layer[static_cast<size_t>(h)]; ++t)
      if (a[static_cast<size_t>(t)] != 0) return false;
    out.push_back(ee);
    v = h;
  }
  return true;
}

std::vector<int32_t> KeptGraph::pattern(const std::vector<int32_t> &arcIdx) const {
  std::vector<int32_t> a(static_cast<size_t>(n), 0);
  for (int32_t e : arcIdx) {
    const Arc &x = arcs[static_cast<size_t>(e)];
    if (x.type >= 0) a[static_cast<size_t>(x.type)] += x.k;
  }
  return a;
}

void KeptGraph::forEachPath(const std::function<void(const std::vector<int32_t> &)> &f, long limit) const {
  if (arcs.empty()) return;
  std::vector<int32_t> a(static_cast<size_t>(n), 0);
  long cnt = 0;
  std::function<void(int32_t)> rec = [&](int32_t v) {
    if (cnt >= limit) return;
    if (v == term()) { ++cnt; f(a); return; }
    for (int32_t e = first[static_cast<size_t>(v)]; e < first[static_cast<size_t>(v) + 1]; ++e) {
      const Arc &x = arcs[static_cast<size_t>(e)];
      if (x.type >= 0) a[static_cast<size_t>(x.type)] += x.k;
      rec(x.head);
      if (x.type >= 0) a[static_cast<size_t>(x.type)] -= x.k;
    }
  };
  rec(0);
}

size_t KeptGraph::bytes() const {
  return arcs.capacity() * sizeof(Arc) + first.capacity() * sizeof(int32_t) + layer.capacity() * sizeof(int32_t) + load.capacity() * sizeof(int64_t);
}

int64_t graphKDiverse(const KeptGraph &G, const std::vector<int64_t> &p, const std::vector<int64_t> &cap, int k, int64_t thr,
                      std::vector<std::vector<int32_t>> &out) {
  out.clear();
  const int32_t NV = G.nv();
  if (NV < 2 || G.arcs.empty()) return kGraphNeg;
  auto val = [&](const KeptGraph::Arc &x) -> int64_t { return x.type >= 0 ? static_cast<int64_t>(x.k) * p[static_cast<size_t>(x.type)] : 0; };
  auto ok = [&](const KeptGraph::Arc &x) { return x.type < 0 || cap.empty() || x.k <= cap[static_cast<size_t>(x.type)]; };
  std::vector<int64_t> F(static_cast<size_t>(NV), kGraphNeg), B(static_cast<size_t>(NV), kGraphNeg);
  std::vector<int32_t> pred(static_cast<size_t>(NV), -1), succ(static_cast<size_t>(NV), -1);
  F[0] = 0;
  for (int32_t v = 0; v < NV; ++v) {
    const int64_t fv = F[static_cast<size_t>(v)];
    if (fv == kGraphNeg) continue;
    for (int32_t e = G.first[static_cast<size_t>(v)]; e < G.first[static_cast<size_t>(v) + 1]; ++e) {
      const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(e)];
      if (!ok(x)) continue;
      const int64_t nvv = fv + val(x);
      if (nvv > F[static_cast<size_t>(x.head)]) { F[static_cast<size_t>(x.head)] = nvv; pred[static_cast<size_t>(x.head)] = e; }
    }
  }
  B[static_cast<size_t>(NV - 1)] = 0;
  for (int32_t v = NV - 2; v >= 0; --v) {
    int64_t b = kGraphNeg;
    int32_t be = -1;
    for (int32_t e = G.first[static_cast<size_t>(v)]; e < G.first[static_cast<size_t>(v) + 1]; ++e) {
      const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(e)];
      if (!ok(x) || B[static_cast<size_t>(x.head)] == kGraphNeg) continue;
      const int64_t c = B[static_cast<size_t>(x.head)] + val(x);
      if (c > b) { b = c; be = e; }
    }
    B[static_cast<size_t>(v)] = b;
    succ[static_cast<size_t>(v)] = be;
  }
  const int64_t best = F[static_cast<size_t>(NV - 1)];
  if (best == kGraphNeg || k <= 0) return best;
  std::vector<std::pair<int64_t, int32_t>> cand;
  for (int32_t v = 0; v < NV; ++v) {
    const int64_t f = F[static_cast<size_t>(v)], b = B[static_cast<size_t>(v)];
    if (f == kGraphNeg || b == kGraphNeg || f + b < thr) continue;
    cand.emplace_back(-(f + b), v);
  }
  const size_t M = std::min(cand.size(), static_cast<size_t>(std::max(64, 40 * k)));
  std::nth_element(cand.begin(), cand.begin() + static_cast<long>(M), cand.end());
  cand.resize(M);
  std::sort(cand.begin(), cand.end());
  std::set<std::vector<int32_t>> seen;
  for (const auto &c : cand) {
    if (static_cast<int>(out.size()) >= k) break;
    std::vector<int32_t> a(static_cast<size_t>(G.n), 0);
    for (int32_t v = c.second; v != 0;) {
      const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(pred[static_cast<size_t>(v)])];
      if (x.type >= 0) a[static_cast<size_t>(x.type)] += x.k;
      v = x.tail;
    }
    for (int32_t v = c.second; v != NV - 1;) {
      const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(succ[static_cast<size_t>(v)])];
      if (x.type >= 0) a[static_cast<size_t>(x.type)] += x.k;
      v = x.head;
    }
    if (seen.insert(a).second) out.push_back(std::move(a));
  }
  return best;
}

int64_t graphLongest(const KeptGraph &G, const std::vector<int64_t> &p, const std::vector<int64_t> &cap, std::vector<int64_t> *Fp,
                     std::vector<int64_t> *Bp, std::vector<int32_t> *argmax) {
  const int32_t NV = G.nv();
  if (NV < 2 || G.arcs.empty()) return kGraphNeg;
  std::vector<int64_t> Floc, Bloc;
  std::vector<int64_t> &F = Fp ? *Fp : Floc;
  F.assign(static_cast<size_t>(NV), kGraphNeg);
  std::vector<int32_t> pred(argmax ? static_cast<size_t>(NV) : 0, -1);
  F[0] = 0;
  auto val = [&](const KeptGraph::Arc &x) -> int64_t { return x.type >= 0 ? static_cast<int64_t>(x.k) * p[static_cast<size_t>(x.type)] : 0; };
  auto ok = [&](const KeptGraph::Arc &x) { return x.type < 0 || cap.empty() || x.k <= cap[static_cast<size_t>(x.type)]; };
  for (int32_t v = 0; v < NV; ++v) {
    const int64_t fv = F[static_cast<size_t>(v)];
    if (fv == kGraphNeg) continue;
    for (int32_t e = G.first[static_cast<size_t>(v)]; e < G.first[static_cast<size_t>(v) + 1]; ++e) {
      const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(e)];
      if (!ok(x)) continue;
      const int64_t nvv = fv + val(x);
      if (nvv > F[static_cast<size_t>(x.head)]) {
        F[static_cast<size_t>(x.head)] = nvv;
        if (argmax) pred[static_cast<size_t>(x.head)] = e;
      }
    }
  }
  if (Bp) {
    std::vector<int64_t> &B = *Bp;
    B.assign(static_cast<size_t>(NV), kGraphNeg);
    B[static_cast<size_t>(NV - 1)] = 0;
    for (int32_t v = NV - 2; v >= 0; --v) {
      int64_t b = kGraphNeg;
      for (int32_t e = G.first[static_cast<size_t>(v)]; e < G.first[static_cast<size_t>(v) + 1]; ++e) {
        const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(e)];
        if (!ok(x) || B[static_cast<size_t>(x.head)] == kGraphNeg) continue;
        b = std::max(b, B[static_cast<size_t>(x.head)] + val(x));
      }
      B[static_cast<size_t>(v)] = b;
    }
  }
  const int64_t best = F[static_cast<size_t>(NV - 1)];
  if (argmax) {
    argmax->assign(static_cast<size_t>(G.n), 0);
    if (best != kGraphNeg)
      for (int32_t v = NV - 1; v != 0;) {
        const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(pred[static_cast<size_t>(v)])];
        if (x.type >= 0) (*argmax)[static_cast<size_t>(x.type)] += x.k;
        v = x.tail;
      }
  }
  return best;
}

int64_t rcArcMask(const KeptGraph &G, const std::vector<uint64_t> *in, const std::vector<double> &pi, double rowPlus, double beta,
                  const std::vector<int64_t> &cap, int64_t nmax, std::vector<uint64_t> &out, double lbMag) {
  const int32_t NV = G.nv();
  const size_t E = G.arcs.size(), n = static_cast<size_t>(G.n);
  out.assign((E + 63) / 64, 0);
  if (NV < 2 || E == 0 || pi.size() < n || !std::isfinite(beta) || !std::isfinite(rowPlus)) return -1;
  double M = 1;
  {
    double qi = 0;
    for (size_t i = 0; i < n; ++i) qi = std::max(qi, std::fabs(pi[i]));
    M += qi * static_cast<double>(std::max<int64_t>(1, nmax));
  }
  if (!std::isfinite(M)) return -1;
  int b = 52;
  while (b > 8 && M * std::ldexp(1.0, b) >= std::ldexp(1.0, 61)) --b;
  const double S = std::ldexp(1.0, b);
  // fix: beta = T - LB comes from a double sum d·pi + rhs·y whose rounding error (~1e-16 per unit of its terms' magnitude)
  // exceeded the N_max + 1 units of slack below (test_bp "sigma lp": beta 8.9e-16, |y| up to 24, an arc of a <= T-bin solution
  // removed); a relative margin of 1e-12 of the magnitude keeps a superset
  const double tol = 1e-12 * std::max(1.0, std::fabs(lbMag) + std::fabs(rowPlus));
  const double rhsT = S * (1.0 - beta - rowPlus - tol);
  if (rhsT <= -std::ldexp(1.0, 61)) {   // nothing can be removed: keep `in`
    int64_t kept = 0;
    for (size_t e = 0; e < E; ++e)
      if (!in || maskHas(*in, e)) { out[e >> 6] |= uint64_t{1} << (e & 63); ++kept; }
    return kept;
  }
  const int64_t thr = static_cast<int64_t>(std::floor(rhsT)) - nmax - 1;
  std::vector<int64_t> p(n);
  for (size_t i = 0; i < n; ++i) p[i] = static_cast<int64_t>(std::floor(S * pi[i]));
  auto ok = [&](size_t e) {
    const KeptGraph::Arc &x = G.arcs[e];
    if (in && !maskHas(*in, e)) return false;
    return x.type < 0 || cap.empty() || x.k <= cap[static_cast<size_t>(x.type)];
  };
  auto val = [&](const KeptGraph::Arc &x) -> int64_t { return x.type >= 0 ? static_cast<int64_t>(x.k) * p[static_cast<size_t>(x.type)] : 0; };
  std::vector<int64_t> F(static_cast<size_t>(NV), kGraphNeg), B(static_cast<size_t>(NV), kGraphNeg);
  F[0] = 0;
  for (int32_t v = 0; v < NV - 1; ++v) {
    const int64_t fv = F[static_cast<size_t>(v)];
    if (fv == kGraphNeg) continue;
    for (int32_t e = G.first[static_cast<size_t>(v)]; e < G.first[static_cast<size_t>(v) + 1]; ++e) {
      if (!ok(static_cast<size_t>(e))) continue;
      const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(e)];
      F[static_cast<size_t>(x.head)] = std::max(F[static_cast<size_t>(x.head)], fv + val(x));
    }
  }
  B[static_cast<size_t>(NV - 1)] = 0;
  for (int32_t v = NV - 2; v >= 0; --v) {
    int64_t bv = kGraphNeg;
    for (int32_t e = G.first[static_cast<size_t>(v)]; e < G.first[static_cast<size_t>(v) + 1]; ++e) {
      if (!ok(static_cast<size_t>(e))) continue;
      const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(e)];
      if (B[static_cast<size_t>(x.head)] == kGraphNeg) continue;
      bv = std::max(bv, B[static_cast<size_t>(x.head)] + val(x));
    }
    B[static_cast<size_t>(v)] = bv;
  }
  int64_t kept = 0;
  for (size_t e = 0; e < E; ++e) {
    if (!ok(e)) continue;
    const KeptGraph::Arc &x = G.arcs[e];
    const int64_t fv = F[static_cast<size_t>(x.tail)], bh = B[static_cast<size_t>(x.head)];
    if (fv == kGraphNeg || bh == kGraphNeg) continue;
    if (fv + val(x) + bh >= thr) { out[e >> 6] |= uint64_t{1} << (e & 63); ++kept; }
  }
  return kept;
}

// ================================================================ GraphPricer

struct GraphPricer::Impl {
  const Instance &in;
  std::shared_ptr<const KeptGraph> Gp;
  const KeptGraph &G;
  PricerOptions o;
  std::vector<int64_t> cap, dem;
  std::vector<PairRow> pairs;
  std::vector<SrRow> cuts;
  std::vector<std::vector<int32_t>> F;
  std::set<std::vector<int32_t>> Fset;
  int harvestK, maxBits;
  int64_t nmax;
  int32_t forceArc = -1;
  std::vector<double> layerArcs;   // arcs out of each layer (the DP budget)
  double o_dpBudget = 2e8;

  // a rule of the DP: pair rows (kind 0 dual term, 1 apart, 2 together) and cuts (3)
  struct Rule {
    int kind = 0;
    std::vector<int> types;   // increasing
    int row = 0;              // index into q (n + row)
    int64_t val = 0;          // scaled value (pair: when both; cut: per unit of floor(s/2))
    int first = 0, last = 0;
    bool exact = false;
    bool hard() const { return kind == 1 || kind == 2; }
  };
  std::vector<Rule> rules;
  std::vector<int64_t> av;               // per arc: k p_t + count-row terms (scaled)
  std::vector<int64_t> p;                // per type (scaled)
  // exact rules: per type the rules with an event there; per layer the open exact rules (sorted)
  std::vector<std::vector<int>> rulesOf;
  std::vector<int> eventTypes;
  std::vector<std::vector<int>> openAt;
  std::vector<int8_t> wb;                // working bits (one per rule)
  int bitsUsed = 0;

  // the rule-free exact pass in structure-of-arrays form (built once per pricer): per arc its head, type (skip
  // arcs: the sentinel type n with profit 0 and an infinite cap) and copies, in CSR (tail) order
  std::vector<int32_t> sHead, sType, sK;
  std::vector<int64_t> sVal, sF;
  std::vector<int32_t> sPred;
  void buildSoa() {
    if (!sType.empty() || G.arcs.empty()) return;
    const size_t E = G.arcs.size();
    sHead.resize(E);
    sType.resize(E);
    sK.resize(E);
    for (size_t e = 0; e < E; ++e) {
      const KeptGraph::Arc &x = G.arcs[e];
      sHead[e] = x.head;
      sType[e] = x.type >= 0 ? x.type : G.n;
      sK[e] = x.type >= 0 ? x.k : 0;
    }
  }
  // per arc the index of its (type, copies) pair in a table (0: skip arcs), the pairs, and the per-call table values
  std::vector<int32_t> sTk, tkType, tkK;
  std::vector<int64_t> tab;
  void buildTk() {
    if (!sTk.empty() || G.arcs.empty()) return;
    if (sHead.empty()) {
      sHead.resize(G.arcs.size());
      for (size_t e = 0; e < G.arcs.size(); ++e) sHead[e] = G.arcs[e].head;
    }
    std::vector<int32_t> maxk(static_cast<size_t>(G.n), 0), off(static_cast<size_t>(G.n) + 1, 0);
    for (const auto &x : G.arcs)
      if (x.type >= 0) maxk[static_cast<size_t>(x.type)] = std::max(maxk[static_cast<size_t>(x.type)], x.k);
    for (int32_t t = 0; t < G.n; ++t) off[static_cast<size_t>(t) + 1] = off[static_cast<size_t>(t)] + maxk[static_cast<size_t>(t)];
    tkType.assign(static_cast<size_t>(off[static_cast<size_t>(G.n)]) + 1, 0);
    tkK.assign(tkType.size(), 0);
    for (int32_t t = 0; t < G.n; ++t)
      for (int32_t k = 1; k <= maxk[static_cast<size_t>(t)]; ++k) {
        tkType[static_cast<size_t>(1 + off[static_cast<size_t>(t)] + k - 1)] = t;
        tkK[static_cast<size_t>(1 + off[static_cast<size_t>(t)] + k - 1)] = k;
      }
    sTk.resize(G.arcs.size());
    for (size_t e = 0; e < G.arcs.size(); ++e) {
      const auto &x = G.arcs[e];
      sTk[e] = x.type < 0 ? 0 : 1 + off[static_cast<size_t>(x.type)] + x.k - 1;
    }
  }
  Impl(const Instance &i, std::shared_ptr<const KeptGraph> g, const PricerOptions &op) : in(i), Gp(std::move(g)), G(*Gp), o(op) {}

  // ---------------------------------------------------------------- B&B ranges
  struct Ranges {
    std::vector<int64_t> lo, hi;
  };
  // the best value a relaxed rule can still take under the ranges; false: no feasible option
  bool ruleMax(const Rule &r, const Ranges &Rg, int64_t &mx) const {
    if (r.kind == 3) {
      int64_t s = 0;
      for (int t : r.types) s += Rg.lo[static_cast<size_t>(t)];
      mx = r.val * (s / 2);   // val <= 0: the fewest copies
      return true;
    }
    const size_t i = static_cast<size_t>(r.types[0]), j = static_cast<size_t>(r.types[1]);
    const bool i1 = Rg.hi[i] >= 1, i0 = Rg.lo[i] == 0, j1 = Rg.hi[j] >= 1, j0 = Rg.lo[j] == 0;
    bool any = false;
    mx = INT64_MIN;
    auto opt = [&](bool feasible, int64_t v) { if (feasible) { any = true; mx = std::max(mx, v); } };
    if (r.kind == 0) { opt(i1 && j1, r.val); opt(i0 || j0, 0); }
    else if (r.kind == 1) { opt(i0 || j0, 0); }
    else { opt(i1 && j1, r.val); opt(i0 && j0, 0); }
    return any;
  }
  // the value a rule takes on a pattern; false: a hard rule is violated
  bool ruleValue(const Rule &r, const std::vector<int32_t> &a, int64_t &v) const {
    if (r.kind == 3) {
      int64_t s = 0;
      for (int t : r.types) s += a[static_cast<size_t>(t)];
      v = r.val * (s / 2);
      return true;
    }
    const bool hi = a[static_cast<size_t>(r.types[0])] > 0, hj = a[static_cast<size_t>(r.types[1])] > 0;
    v = 0;
    if (r.kind == 1) return !(hi && hj);
    if (r.kind == 2) { if (hi != hj) return false; v = hi ? r.val : 0; return true; }
    v = hi && hj ? r.val : 0;
    return true;
  }

  // ---------------------------------------------------------------- DP
  struct Ent { int64_t v; int32_t arc, pslot; int32_t prank; };
  struct Slot { uint32_t mask; int32_t next; int32_t cnt; };
  std::vector<Ent> ents;
  std::vector<Slot> slots;
  std::vector<int32_t> head;   // per vertex: first slot
  int K = 1;

  void insertEnt(int32_t slot, int64_t v, int32_t arc, int32_t pslot, int32_t prank) {
    Slot &S = slots[static_cast<size_t>(slot)];
    Ent *E = ents.data() + static_cast<size_t>(slot) * static_cast<size_t>(K);
    int32_t c = S.cnt;
    if (c == K && E[c - 1].v >= v) return;
    int32_t pos = c < K ? c : K - 1;
    while (pos > 0 && E[pos - 1].v < v) { E[pos] = E[pos - 1]; --pos; }
    E[pos] = {v, arc, pslot, prank};
    if (c < K) S.cnt = c + 1;
  }
  int32_t slotOf(int32_t v, uint32_t mask) {
    for (int32_t s = head[static_cast<size_t>(v)]; s >= 0; s = slots[static_cast<size_t>(s)].next)
      if (slots[static_cast<size_t>(s)].mask == mask) return s;
    const int32_t s = static_cast<int32_t>(slots.size());
    slots.push_back({mask, head[static_cast<size_t>(v)], 0});
    head[static_cast<size_t>(v)] = s;
    ents.resize(slots.size() * static_cast<size_t>(K));
    return s;
  }

  // the DP over (vertex, open exact rules' bits) with the ranges; the terminal's K best entries are in the terminal slot
  // (returned, -1 if no path)
  int32_t dp(const Ranges &Rg, double deadline, bool &timeUp) {
    timeUp = false;
    const int32_t NV = G.nv();
    slots.clear();
    ents.clear();
    head.assign(static_cast<size_t>(NV), -1);
    // forced prefix: types with lo >= 1 cannot be skipped
    std::vector<int32_t> fp(static_cast<size_t>(G.n) + 1, 0);
    for (int32_t t = 0; t < G.n; ++t) fp[static_cast<size_t>(t) + 1] = fp[static_cast<size_t>(t)] + (Rg.lo[static_cast<size_t>(t)] > 0 ? 1 : 0);
    const bool bits = bitsUsed > 0;
    const int32_t s0 = slotOf(0, 0);
    insertEnt(s0, 0, -1, -1, 0);
    std::vector<int8_t> save;
    for (int32_t v = 0; v < NV - 1; ++v) {
      if (head[static_cast<size_t>(v)] < 0) continue;
      if ((v & 4095) == 0 && deadline > 0 && nowSec() > deadline) { timeUp = true; return -1; }
      const int32_t la = G.layer[static_cast<size_t>(v)];
      for (int32_t e = G.first[static_cast<size_t>(v)]; e < G.first[static_cast<size_t>(v) + 1]; ++e) {
        const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(e)];
        const int32_t lb = G.layer[static_cast<size_t>(x.head)];
        if (x.type >= 0) {
          const size_t t = static_cast<size_t>(x.type);
          if (x.k < Rg.lo[t] || x.k > Rg.hi[t]) continue;
          if (fp[static_cast<size_t>(lb)] - fp[static_cast<size_t>(la)] - (Rg.lo[t] > 0 ? 1 : 0) != 0) continue;
        } else if (fp[static_cast<size_t>(lb)] != fp[static_cast<size_t>(la)]) {
          continue;
        }
        const int64_t base = av[static_cast<size_t>(e)];
        // the event types in [la, lb)
        auto it0 = bits ? std::lower_bound(eventTypes.begin(), eventTypes.end(), la) : eventTypes.end();
        const bool events = bits && it0 != eventTypes.end() && *it0 < lb;
        for (int32_t s = head[static_cast<size_t>(v)]; s >= 0; s = slots[static_cast<size_t>(s)].next) {
          const uint32_t mask = slots[static_cast<size_t>(s)].mask;
          uint32_t nmask = mask;
          int64_t add = 0;
          if (events) {
            const std::vector<int> &Oa = openAt[static_cast<size_t>(la)];
            for (size_t q = 0; q < Oa.size(); ++q) wb[static_cast<size_t>(Oa[q])] = static_cast<int8_t>((mask >> q) & 1u);
            bool feas = true;
            for (auto it = it0; it != eventTypes.end() && *it < lb && feas; ++it) {
              const int t = *it;
              const int64_t xk = t == x.type ? x.k : 0;
              for (int ri : rulesOf[static_cast<size_t>(t)]) {
                const Rule &r = rules[static_cast<size_t>(ri)];
                int8_t &b = wb[static_cast<size_t>(ri)];
                if (r.kind == 3) {
                  const int64_t par = t == r.first ? 0 : b;
                  add += r.val * ((par + xk) / 2);
                  b = static_cast<int8_t>((par + xk) & 1);
                } else if (t == r.first) {
                  b = xk > 0 ? 1 : 0;
                } else {
                  const bool took = b != 0, both = took && xk > 0;
                  if (r.kind == 1 && both) { feas = false; break; }
                  if (r.kind == 2 && took != (xk > 0)) { feas = false; break; }
                  if (both) add += r.val;
                }
              }
            }
            if (!feas) continue;
            const std::vector<int> &Ob = openAt[static_cast<size_t>(lb)];
            nmask = 0;
            for (size_t q = 0; q < Ob.size(); ++q) nmask |= static_cast<uint32_t>(wb[static_cast<size_t>(Ob[q])] & 1) << q;
          }
          const int32_t hs = slotOf(x.head, nmask);
          const Slot src = slots[static_cast<size_t>(s)];
          for (int32_t r = 0; r < src.cnt; ++r) {
            const Ent &E = ents[static_cast<size_t>(s) * static_cast<size_t>(K) + static_cast<size_t>(r)];
            const int64_t nvv = E.v + base + add;
            Slot &H = slots[static_cast<size_t>(hs)];
            if (H.cnt == K && ents[static_cast<size_t>(hs) * static_cast<size_t>(K) + static_cast<size_t>(K - 1)].v >= nvv) break;
            insertEnt(hs, nvv, e, s, r);
          }
        }
      }
    }
    return head[static_cast<size_t>(NV - 1)];
  }
  // ---------------------------------------------------------------- the lean DP
  // the transition of a state (mask at the tail's layer) along arc e: false if the arc is out by the ranges or a hard rule;
  // otherwise the head's mask and the value added by the exact rules' events (the arc's own value av[e] not included)
  std::vector<int32_t> fpL;   // forced prefix of the current ranges
  bool trans(int32_t e, uint32_t mask, const Ranges &Rg, uint32_t &nmask, int64_t &add) {
    const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(e)];
    const int32_t la = G.layer[static_cast<size_t>(x.tail)], lb = G.layer[static_cast<size_t>(x.head)];
    if (x.type >= 0) {
      const size_t t = static_cast<size_t>(x.type);
      if (x.k < Rg.lo[t] || x.k > Rg.hi[t]) return false;
      if (fpL[static_cast<size_t>(lb)] - fpL[static_cast<size_t>(la)] - (Rg.lo[t] > 0 ? 1 : 0) != 0) return false;
    } else if (fpL[static_cast<size_t>(lb)] != fpL[static_cast<size_t>(la)]) {
      return false;
    }
    nmask = mask;
    add = 0;
    if (!bitsUsed) return true;
    auto it0 = std::lower_bound(eventTypes.begin(), eventTypes.end(), la);
    if (it0 == eventTypes.end() || *it0 >= lb) return true;
    const std::vector<int> &Oa = openAt[static_cast<size_t>(la)];
    for (size_t q = 0; q < Oa.size(); ++q) wb[static_cast<size_t>(Oa[q])] = static_cast<int8_t>((mask >> q) & 1u);
    for (auto it = it0; it != eventTypes.end() && *it < lb; ++it) {
      const int t = *it;
      const int64_t xk = t == x.type ? x.k : 0;
      for (int ri : rulesOf[static_cast<size_t>(t)]) {
        const Rule &r = rules[static_cast<size_t>(ri)];
        int8_t &b = wb[static_cast<size_t>(ri)];
        if (r.kind == 3) {
          const int64_t par = t == r.first ? 0 : b;
          add += r.val * ((par + xk) / 2);
          b = static_cast<int8_t>((par + xk) & 1);
        } else if (t == r.first) {
          b = xk > 0 ? 1 : 0;
        } else {
          const bool took = b != 0, both = took && xk > 0;
          if (r.kind == 1 && both) return false;
          if (r.kind == 2 && took != (xk > 0)) return false;
          if (both) add += r.val;
        }
      }
    }
    const std::vector<int> &Ob = openAt[static_cast<size_t>(lb)];
    nmask = 0;
    for (size_t q = 0; q < Ob.size(); ++q) nmask |= static_cast<uint32_t>(wb[static_cast<size_t>(Ob[q])] & 1) << q;
    return true;
  }
  // one value per (vertex, bits of the open exact rules): 16 bytes per state (the K-best entries and predecessor links of dp()
  // are not stored); the best path is recovered by a backward pass over the in-arcs (value-consistent predecessors)
  struct LSlot { int64_t v; uint32_t mask; int32_t next; };
  std::vector<LSlot> ls;
  std::vector<int32_t> lhead;
  std::vector<int32_t> rfirst, rarc;   // reverse CSR (in-arcs by head)
  void buildRev() {
    if (!rfirst.empty()) return;
    const int32_t NV = G.nv();
    rfirst.assign(static_cast<size_t>(NV) + 1, 0);
    for (const auto &x : G.arcs) ++rfirst[static_cast<size_t>(x.head) + 1];
    for (int32_t v = 0; v < NV; ++v) rfirst[static_cast<size_t>(v) + 1] += rfirst[static_cast<size_t>(v)];
    rarc.assign(G.arcs.size(), 0);
    std::vector<int32_t> pos(rfirst.begin(), rfirst.end() - 1);
    for (size_t e = 0; e < G.arcs.size(); ++e) rarc[static_cast<size_t>(pos[static_cast<size_t>(G.arcs[e].head)]++)] = static_cast<int32_t>(e);
  }
  int32_t lslot(int32_t v, uint32_t mask) {
    for (int32_t q = lhead[static_cast<size_t>(v)]; q >= 0; q = ls[static_cast<size_t>(q)].next)
      if (ls[static_cast<size_t>(q)].mask == mask) return q;
    ls.push_back({kGraphNeg, mask, lhead[static_cast<size_t>(v)]});
    return lhead[static_cast<size_t>(v)] = static_cast<int32_t>(ls.size()) - 1;
  }
  // returns the best value (kGraphNeg: no path) and its pattern
  int64_t dpLean(const Ranges &Rg, double deadline, bool &timeUp, std::vector<int32_t> &arg) {
    timeUp = false;
    const int32_t NV = G.nv();
    ls.clear();
    lhead.assign(static_cast<size_t>(NV), -1);
    fpL.assign(static_cast<size_t>(G.n) + 1, 0);
    for (int32_t t = 0; t < G.n; ++t) fpL[static_cast<size_t>(t) + 1] = fpL[static_cast<size_t>(t)] + (Rg.lo[static_cast<size_t>(t)] > 0 ? 1 : 0);
    ls.push_back({0, 0, -1});
    lhead[0] = 0;
    for (int32_t v = 0; v < NV - 1; ++v) {
      if (lhead[static_cast<size_t>(v)] < 0) continue;
      if ((v & 4095) == 0 && deadline > 0 && nowSec() > deadline) { timeUp = true; return kGraphNeg; }
      for (int32_t e = G.first[static_cast<size_t>(v)]; e < G.first[static_cast<size_t>(v) + 1]; ++e) {
        const int32_t h = G.arcs[static_cast<size_t>(e)].head;
        for (int32_t q = lhead[static_cast<size_t>(v)]; q >= 0; q = ls[static_cast<size_t>(q)].next) {
          uint32_t nm;
          int64_t add;
          const LSlot src = ls[static_cast<size_t>(q)];
          if (!trans(e, src.mask, Rg, nm, add)) continue;
          const int64_t nvv = src.v + av[static_cast<size_t>(e)] + add;
          const int32_t hq = lslot(h, nm);
          if (nvv > ls[static_cast<size_t>(hq)].v) ls[static_cast<size_t>(hq)].v = nvv;
        }
      }
    }
    const int32_t tq = lhead[static_cast<size_t>(NV - 1)];
    arg.assign(static_cast<size_t>(G.n), 0);
    if (tq < 0) return kGraphNeg;
    int32_t bq = tq;
    for (int32_t q = tq; q >= 0; q = ls[static_cast<size_t>(q)].next)
      if (ls[static_cast<size_t>(q)].v > ls[static_cast<size_t>(bq)].v) bq = q;
    const int64_t best = ls[static_cast<size_t>(bq)].v;
    // backward pass: from the terminal state, an in-arc and a tail state whose value plus the transition equals the state's
    buildRev();
    int32_t v = NV - 1, q = bq;
    while (v != 0) {
      const LSlot cur = ls[static_cast<size_t>(q)];
      bool found = false;
      for (int32_t r = rfirst[static_cast<size_t>(v)]; r < rfirst[static_cast<size_t>(v) + 1] && !found; ++r) {
        const int32_t e = rarc[static_cast<size_t>(r)];
        const int32_t u = G.arcs[static_cast<size_t>(e)].tail;
        for (int32_t p = lhead[static_cast<size_t>(u)]; p >= 0; p = ls[static_cast<size_t>(p)].next) {
          uint32_t nm;
          int64_t add;
          const LSlot src = ls[static_cast<size_t>(p)];
          if (src.v <= kGraphNeg || !trans(e, src.mask, Rg, nm, add) || nm != cur.mask) continue;
          if (src.v + av[static_cast<size_t>(e)] + add != cur.v) continue;
          const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(e)];
          if (x.type >= 0) arg[static_cast<size_t>(x.type)] += x.k;
          v = u;
          q = p;
          found = true;
          break;
        }
      }
      if (!found) break;   // cannot happen: every finite state value is attained by some predecessor
    }
    return best;
  }
  // ---------------------------------------------------------------- the dense DP
  // The states of a vertex are the 2^{w(layer)} bit vectors of the open exact rules, stored densely (per-layer offsets); an arc
  // without a rule event between its layers keeps the mask (the open set is the same at both ends), so its transition is a loop
  // over the masks; arcs with events use trans(). The argmax is recovered backward. ok = false when the states would exceed
  // kDenseMax or 3 x the vertex count (the caller falls back to dpLean).
  // vertices by layer: lFirst[l] = the first vertex of layer l, lCnt[l] its vertex count, valid when the vertex ids are
  // sorted by layer (the compressed graphs are; layerSorted = false otherwise, then the dense DP is not used)
  std::vector<int32_t> lFirst, lCnt;
  int layerSorted = -1;
  void buildLayers() {
    if (layerSorted >= 0) return;
    const int32_t NV = G.nv();
    lFirst.assign(static_cast<size_t>(G.n) + 2, -1);
    lCnt.assign(static_cast<size_t>(G.n) + 2, 0);
    layerSorted = 1;
    for (int32_t v = 0; v < NV; ++v) {
      const int32_t l = G.layer[static_cast<size_t>(v)];
      if (l < 0 || l > G.n || (v > 0 && l < G.layer[static_cast<size_t>(v) - 1])) { layerSorted = 0; return; }
      if (lFirst[static_cast<size_t>(l)] < 0) lFirst[static_cast<size_t>(l)] = v;
      ++lCnt[static_cast<size_t>(l)];
    }
    // the terminal: layer n, last vertex; contiguity of every layer
    for (int32_t l = 0; l <= G.n; ++l)
      if (lCnt[static_cast<size_t>(l)] > 0 && lFirst[static_cast<size_t>(l)] + lCnt[static_cast<size_t>(l)] - 1 >= NV) { layerSorted = 0; return; }
  }
  static constexpr int64_t kDenseMax = 60000000;
  std::vector<int64_t> dD, lOff, tabR;
  std::vector<int32_t> nextEv, sLb, wBits;
  std::vector<int64_t> tabNC;   // the (type, copies) values without caps (count rows folded in), per call
  int64_t dOffOf(int32_t v) const {
    const int32_t l = G.layer[static_cast<size_t>(v)];
    return lOff[static_cast<size_t>(l)] + (static_cast<int64_t>(v - lFirst[static_cast<size_t>(l)]) << wBits[static_cast<size_t>(l)]);
  }
  int64_t dpDense(const Ranges &Rg, double deadline, bool &timeUp, std::vector<int32_t> &arg, bool &ok) {
    timeUp = false;
    ok = false;
    const int32_t NV = G.nv();
    if (NV < 2 || G.arcs.empty()) return kGraphNeg;   // ok = false: dpLean handles the empty graph
    buildLayers();
    if (layerSorted != 1 || forceArc >= 0) return kGraphNeg;
    buildTk();
    if (sLb.empty()) {
      sLb.resize(G.arcs.size());
      for (size_t e = 0; e < G.arcs.size(); ++e) sLb[e] = G.layer[static_cast<size_t>(G.arcs[e].head)];
    }
    // per layer: bits, offset of its first vertex's states
    wBits.assign(static_cast<size_t>(G.n) + 2, 0);
    lOff.assign(static_cast<size_t>(G.n) + 3, 0);
    int64_t tot = 0;
    for (int32_t l = 0; l <= G.n; ++l) {
      wBits[static_cast<size_t>(l)] = static_cast<int32_t>(openAt[static_cast<size_t>(l)].size());
      lOff[static_cast<size_t>(l)] = tot;
      tot += static_cast<int64_t>(lCnt[static_cast<size_t>(l)]) << wBits[static_cast<size_t>(l)];
      // dense only while the states stay within 3 x the vertices: every state is written and scanned, while dpLean touches the
      // reached states only (deep nodes open many rules: up to 2^10 states on the vertices of a layer)
      if (tot > kDenseMax || tot > 3 * static_cast<int64_t>(NV)) return kGraphNeg;
    }
    lOff[static_cast<size_t>(G.n) + 1] = tot;
    ok = true;
    dD.assign(static_cast<size_t>(tot), kGraphNeg);
    dD[0] = 0;
    fpL.assign(static_cast<size_t>(G.n) + 1, 0);
    bool anyForced = false;
    for (int32_t t = 0; t < G.n; ++t) {
      fpL[static_cast<size_t>(t) + 1] = fpL[static_cast<size_t>(t)] + (Rg.lo[static_cast<size_t>(t)] > 0 ? 1 : 0);
      anyForced |= Rg.lo[static_cast<size_t>(t)] > 0;
    }
    // the per-call arc values with the ranges folded in (k outside [lo, hi] -> kCapped; legal values lie in (-2^61, 2^61))
    constexpr int64_t kCapped = INT64_MIN / 2;
    tabR.resize(tkType.size());
    tabR[0] = 0;
    for (size_t x = 1; x < tkType.size(); ++x) {
      const size_t t = static_cast<size_t>(tkType[x]);
      tabR[x] = tkK[x] < Rg.lo[t] || tkK[x] > Rg.hi[t] ? kCapped : tabNC[x];
    }
    nextEv.assign(static_cast<size_t>(G.n) + 1, G.n + 1);
    {
      size_t q = eventTypes.size();
      for (int32_t l = G.n; l >= 0; --l) {
        while (q > 0 && eventTypes[q - 1] >= l) --q;
        nextEv[static_cast<size_t>(l)] = q < eventTypes.size() ? eventTypes[q] : G.n + 1;
      }
    }
    int64_t *D = dD.data();
    const int32_t *hdA = sHead.data(), *tkA = sTk.data(), *lbA = sLb.data(), *fsA = G.first.data(), *lyA = G.layer.data();
    const int32_t *tyT = tkType.data(), *lfA = lFirst.data(), *wbA = wBits.data();
    const int64_t *tabA = tabR.data(), *loA = lOff.data(), *lo = Rg.lo.data();
    const int32_t *fp = fpL.data();
    for (int32_t v = 0; v < NV - 1; ++v) {
      if ((v & 4095) == 0 && deadline > 0 && nowSec() > deadline) { timeUp = true; return kGraphNeg; }
      const int32_t la = lyA[v];
      const int32_t wa = wbA[la];
      const int64_t base = loA[la] + (static_cast<int64_t>(v - lfA[la]) << wa), W = int64_t{1} << wa;
      if (W == 1) {
        if (D[base] <= kGraphNeg) continue;
      } else {
        bool any = false;
        for (int64_t m = 0; m < W && !any; ++m) any = D[base + m] > kGraphNeg;
        if (!any) continue;
      }
      const int32_t nev = bitsUsed ? nextEv[static_cast<size_t>(la)] : G.n + 1;
      for (int32_t e = fsA[v], ee = fsA[v + 1]; e < ee; ++e) {
        const int32_t h = hdA[e], lb = lbA[e], x = tkA[e];
        const int64_t bv = tabA[x];
        if (bv == kCapped) continue;
        if (anyForced) {
          const int32_t ty = x ? tyT[x] : -1;
          if (ty >= 0 ? fp[lb] - fp[la] - (lo[ty] > 0 ? 1 : 0) != 0 : fp[lb] != fp[la]) continue;
        }
        const int64_t hb = loA[lb] + (static_cast<int64_t>(h - lfA[lb]) << wbA[lb]);
        if (nev >= lb) {   // no rule event between the layers: the mask passes unchanged
          if (W == 1) {
            const int64_t c = D[base] + bv;
            if (c > D[hb]) D[hb] = c;
          } else {
            for (int64_t m = 0; m < W; ++m) {
              const int64_t sv = D[base + m];
              if (sv <= kGraphNeg) continue;
              const int64_t c = sv + bv;
              if (c > D[hb + m]) D[hb + m] = c;
            }
          }
        } else {
          for (int64_t m = 0; m < W; ++m) {
            const int64_t sv = D[base + m];
            if (sv <= kGraphNeg) continue;
            uint32_t nm;
            int64_t add;
            if (!trans(e, static_cast<uint32_t>(m), Rg, nm, add)) continue;
            const int64_t c = sv + bv + add;
            if (c > D[hb + nm]) D[hb + nm] = c;
          }
        }
      }
    }
    arg.assign(static_cast<size_t>(G.n), 0);
    const int64_t tb = dOffOf(NV - 1), tw = int64_t{1} << wBits[static_cast<size_t>(G.layer[static_cast<size_t>(NV - 1)])];
    int64_t best = kGraphNeg, bm = -1;
    for (int64_t m = 0; m < tw; ++m)
      if (D[tb + m] > best) { best = D[tb + m]; bm = m; }
    if (bm < 0) return kGraphNeg;
    buildRev();
    int32_t v = NV - 1;
    uint32_t cur = static_cast<uint32_t>(bm);
    while (v != 0) {
      const int64_t want = D[dOffOf(v) + cur];
      bool found = false;
      for (int32_t r = rfirst[static_cast<size_t>(v)]; r < rfirst[static_cast<size_t>(v) + 1] && !found; ++r) {
        const int32_t e = rarc[static_cast<size_t>(r)];
        if (tabA[tkA[e]] == kCapped) continue;
        const int32_t u = G.arcs[static_cast<size_t>(e)].tail;
        const int64_t ub = dOffOf(u), uw = int64_t{1} << wBits[static_cast<size_t>(G.layer[static_cast<size_t>(u)])];
        for (int64_t pm = 0; pm < uw; ++pm) {
          const int64_t sv = D[ub + pm];
          if (sv <= kGraphNeg) continue;
          uint32_t nm;
          int64_t add;
          if (!trans(e, static_cast<uint32_t>(pm), Rg, nm, add) || nm != cur) continue;
          if (sv + tabA[tkA[e]] + add != want) continue;
          const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(e)];
          if (x.type >= 0) arg[static_cast<size_t>(x.type)] += x.k;
          v = u;
          cur = static_cast<uint32_t>(pm);
          found = true;
          break;
        }
      }
      if (!found) break;   // cannot happen: every finite state value is attained by some predecessor
    }
    return best;
  }
  std::vector<int32_t> pathOf(int32_t slot, int32_t rank) const {
    std::vector<int32_t> a(static_cast<size_t>(G.n), 0);
    while (true) {
      const Ent &E = ents[static_cast<size_t>(slot) * static_cast<size_t>(K) + static_cast<size_t>(rank)];
      if (E.arc < 0) break;
      const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(E.arc)];
      if (x.type >= 0) a[static_cast<size_t>(x.type)] += x.k;
      slot = E.pslot;
      rank = E.prank;
    }
    return a;
  }
};

GraphPricer::GraphPricer(const Instance &in, std::shared_ptr<const KeptGraph> G, const PricerOptions &o, const std::vector<int64_t> &cap,
                         const std::vector<PairRow> &pairs, const std::vector<BoundedCol> &bounded, const std::vector<int64_t> &demand,
                         const std::vector<SrRow> &cuts, int harvestK, int maxBits, int32_t forceArc)
    : im_(std::make_shared<Impl>(in, G, o)), G_(std::move(G)) {
  Impl &I = *im_;
  I.forceArc = forceArc;
  for (const auto &c : cuts)   // the DAG pass keeps one parity bit per open cut: subset-row cuts u = ½ only
    if (!c.half()) { std::fprintf(stderr, "FATAL GraphPricer: rank-1 cut with q = %d (only u = 1/2 cuts are priced on G)\n", c.q); std::abort(); }
  const size_t n = in.n();
  I.cap.resize(n);
  for (size_t i = 0; i < n; ++i) I.cap[i] = std::max<int64_t>(0, std::min(i < cap.size() ? cap[i] : in.d[i], in.c / in.w[i]));
  for (const auto &pr : pairs)   // count row z_ik <= 0 (hard): no pattern with a_i >= k
    if (pr.k > 0 && pr.sense == 'L' && pr.rhs <= 1e-9) I.cap[static_cast<size_t>(pr.i)] = std::min<int64_t>(I.cap[static_cast<size_t>(pr.i)], std::max(0, pr.k - 1));
  I.dem = demand;
  I.pairs = pairs;
  I.cuts = cuts;
  for (const auto &b : bounded) { I.F.push_back(b.a); I.Fset.insert(b.a); }
  I.harvestK = std::max(1, harvestK);
  I.maxBits = std::clamp(maxBits, 0, 24);
  I.nmax = in.nMax();
}

void GraphPricer::setDpBudget(double b) { im_->o_dpBudget = b; }

double GraphPricer::reducedCost(const std::vector<int32_t> &a, const std::vector<double> &y) const {
  const Impl &I = *im_;
  const size_t n = I.in.n(), m = I.pairs.size();
  double v = 0;
  for (size_t i = 0; i < n; ++i) v += a[i] * y[i];
  for (size_t r = 0; r < m; ++r)
    if (rowHits(I.pairs[r], a)) v += y[n + r];
  for (size_t c = 0; c < I.cuts.size() && n + m + c < y.size(); ++c) v += y[n + m + c] * static_cast<double>(srCoef(I.cuts[c], a));
  const size_t ra = n + m + I.cuts.size();
  if (I.forceArc >= 0 && ra < y.size()) {
    std::vector<int32_t> arcs;
    if (G_->pathArcs(a, arcs) && std::find(arcs.begin(), arcs.end(), I.forceArc) != arcs.end()) v += y[ra];
  }
  return 1.0 - v;
}

void GraphPricer::setEps(double e) { im_->o.eps = e; }

ExactInfo GraphPricer::exact(const std::vector<double> &q, const std::vector<double> &y, std::vector<Candidate> &out) {
  const double t0 = nowSec();
  Impl &I = *im_;
  const KeptGraph &G = *G_;
  const size_t n = I.in.n(), m = I.pairs.size(), nc = I.cuts.size();
  ++st_.calls;
  ExactInfo X;
  if (q.size() < n + m + nc + (I.forceArc >= 0 ? 1 : 0)) return X;
  // ---------------------------------------------------------------- scale
  double M = 1;
  {
    double qi = 0;
    for (size_t i = 0; i < n; ++i) qi = std::max(qi, std::fabs(q[i]));
    M += qi * static_cast<double>(I.nmax);
    for (size_t r = 0; r < m; ++r) M += std::fabs(q[n + r]);
    if (I.forceArc >= 0) M += std::fabs(q[n + m + nc]);
    for (size_t c = 0; c < nc; ++c) {
      int64_t s = 0;
      for (int t : I.cuts[c].S) s += I.cap[static_cast<size_t>(t)];
      M += std::fabs(q[n + m + c]) * static_cast<double>(s / 2 + 1);
    }
  }
  if (!std::isfinite(M)) return X;
  int b = 52;
  while (b > 8 && M * std::ldexp(1.0, b) >= std::ldexp(1.0, 61)) --b;
  const double S = std::ldexp(1.0, b);
  lastBits_ = b;
  st_.min_scale_bits = std::min(st_.min_scale_bits, b);
  I.p.assign(n, 0);
  for (size_t i = 0; i < n; ++i) I.p[i] = static_cast<int64_t>(std::floor(S * q[i]));
  // err: the floor of every term (items: < N_max copies in total; one per row hit; floor(s/2) per cut)
  double err = static_cast<double>(I.nmax) + 1;
  // arc values: copies and count rows (arc-local)
  std::vector<std::vector<std::pair<int, int64_t>>> cnt(n);   // per type: (k, scaled dual) of the count rows
  for (size_t r = 0; r < m; ++r) {
    const PairRow &pr = I.pairs[r];
    if (pr.k <= 0) continue;
    if (pr.sense == 'L' && pr.rhs <= 1e-9) continue;   // hard: in the caps
    const double v = q[n + r];
    if (v == 0) continue;
    cnt[static_cast<size_t>(pr.i)].push_back({pr.k, static_cast<int64_t>(std::floor(S * v))});
    err += 1;
  }
  bool anyCount = false;
  for (const auto &c : cnt) anyCount |= !c.empty();
  // the per-arc values av (k p_t + count-row terms + the arc row's bonus) for the general passes; the rule-free pass of
  // uses a (type, copies) table instead
  if (I.forceArc >= 0 && static_cast<size_t>(I.forceArc) < G.arcs.size()) err += 1;
  auto computeAv = [&]() {
  I.buildSoa();
  {
    const size_t E = G.arcs.size();
    I.av.resize(E);
    std::vector<int64_t> pp(n + 1, 0);
    for (size_t i = 0; i < n; ++i) pp[i] = I.p[i];
    const int32_t *ty = I.sType.data(), *kk = I.sK.data();
    const int64_t *pv = pp.data();
    int64_t *av = I.av.data();
    for (size_t e = 0; e < E; ++e) av[e] = static_cast<int64_t>(kk[e]) * pv[ty[e]];
    if (anyCount)
      for (size_t e = 0; e < E; ++e) {
        if (ty[e] >= static_cast<int32_t>(n)) continue;
        for (const auto &ck : cnt[static_cast<size_t>(ty[e])])
          if (kk[e] >= ck.first) av[e] += ck.second;
      }
  }
  if (I.forceArc >= 0 && static_cast<size_t>(I.forceArc) < I.av.size())   // the arc row's dual: a bonus on the arc
    I.av[static_cast<size_t>(I.forceArc)] += static_cast<int64_t>(std::floor(S * q[n + m + nc]));
  };
  // ---------------------------------------------------------------- rules
  I.rules.clear();
  for (size_t r = 0; r < m; ++r) {
    const PairRow &pr = I.pairs[r];
    if (pr.k > 0) continue;
    int i = pr.i, j = pr.j;
    if (i > j) std::swap(i, j);
    if (i == j) continue;
    Impl::Rule R;
    R.types = {i, j};
    R.row = static_cast<int>(n + r);
    R.val = static_cast<int64_t>(std::floor(S * q[n + r]));
    const bool together = pr.sense == 'G' && pr.rhs >= 1 - 1e-9 && I.dem[static_cast<size_t>(i)] == 1 && I.dem[static_cast<size_t>(j)] == 1;
    const bool apart = pr.sense == 'L' && pr.rhs <= 1e-9;
    if (together) R.kind = 2;
    else if (I.cap[static_cast<size_t>(i)] <= 0 || I.cap[static_cast<size_t>(j)] <= 0) continue;
    else if (apart) { R.kind = 1; R.val = 0; }
    else if (R.val == 0) continue;
    else R.kind = 0;
    if (R.kind != 1) err += 1;
    R.first = i;
    R.last = j;
    I.rules.push_back(R);
  }
  for (size_t c = 0; c < nc; ++c) {
    const double v = std::min(0.0, q[n + m + c]);
    const int64_t sv = static_cast<int64_t>(std::floor(S * v));
    if (sv == 0) continue;
    Impl::Rule R;
    R.kind = 3;
    R.types = I.cuts[c].S;
    std::sort(R.types.begin(), R.types.end());
    R.types.erase(std::unique(R.types.begin(), R.types.end()), R.types.end());
    if (R.types.size() < 2) continue;
    R.row = static_cast<int>(n + m + c);
    R.val = sv;
    R.first = R.types.front();
    R.last = R.types.back();
    int64_t s = 0;
    for (int t : R.types) s += I.cap[static_cast<size_t>(t)];
    err += static_cast<double>(s / 2);
    I.rules.push_back(R);
  }
  // cutwidth of all active rules (statistics) and the exact set (hard first, then |value|; cutwidth <= maxBits)
  {
    std::vector<int32_t> cw(static_cast<size_t>(G.n) + 2, 0);
    for (const auto &R : I.rules) { ++cw[static_cast<size_t>(R.first) + 1]; --cw[static_cast<size_t>(R.last) + 1]; }
    int mx = 0;
    double sum = 0;
    int32_t run = 0;
    for (int32_t l = 0; l <= G.n; ++l) { run += cw[static_cast<size_t>(l)]; mx = std::max<int>(mx, run); sum += run; }
    st_.max_cutwidth = std::max(st_.max_cutwidth, mx);
    st_.sum_cutwidth += mx;
    st_.sum_mean_cutwidth += sum / static_cast<double>(G.n + 1);
  }
  std::vector<int> order(I.rules.size());
  for (size_t r = 0; r < order.size(); ++r) order[r] = static_cast<int>(r);
  std::stable_sort(order.begin(), order.end(), [&](int a, int bb) {
    const auto &A = I.rules[static_cast<size_t>(a)], &B = I.rules[static_cast<size_t>(bb)];
    if (A.hard() != B.hard()) return A.hard();
    return std::llabs(A.val) > std::llabs(B.val);
  });
  std::vector<int32_t> openCnt(static_cast<size_t>(G.n) + 1, 0);   // per layer l: exact rules with first < l <= last
  I.bitsUsed = 0;
  // the exact state DP only while Σ_l |G_l| 2^{w(l)} <= dp_budget (|G_l| = arcs out of layer l); rules beyond
  // the budget are relaxed (lazy B&B)
  if (I.layerArcs.empty()) {
    I.layerArcs.assign(static_cast<size_t>(G.n) + 1, 0);
    for (const auto &x : G.arcs) I.layerArcs[static_cast<size_t>(G.layer[static_cast<size_t>(x.tail)])] += 1;
  }
  double dpCost = static_cast<double>(G.arcs.size());
  for (int ri : order) {
    Impl::Rule &R = I.rules[static_cast<size_t>(ri)];
    bool fits = true;
    double delta = 0;
    for (int l = R.first + 1; l <= R.last && fits; ++l) {
      fits = openCnt[static_cast<size_t>(l)] < I.maxBits;
      delta += I.layerArcs[static_cast<size_t>(l)] * std::ldexp(1.0, openCnt[static_cast<size_t>(l)]);
    }
    if (!fits || dpCost + delta > I.o_dpBudget) continue;
    dpCost += delta;
    R.exact = true;
    for (int l = R.first + 1; l <= R.last; ++l) ++openCnt[static_cast<size_t>(l)];
    I.bitsUsed = 1;
  }
  int maxOpen = 0;
  for (int32_t v : openCnt) maxOpen = std::max<int>(maxOpen, v);
  st_.max_exact_bits = std::max(st_.max_exact_bits, maxOpen);
  I.rulesOf.assign(n, {});
  I.eventTypes.clear();
  I.openAt.assign(static_cast<size_t>(G.n) + 1, {});
  I.wb.assign(I.rules.size(), 0);
  for (size_t ri = 0; ri < I.rules.size(); ++ri) {
    const auto &R = I.rules[ri];
    if (!R.exact) continue;
    for (int t : R.types) I.rulesOf[static_cast<size_t>(t)].push_back(static_cast<int>(ri));
    for (int l = R.first + 1; l <= R.last; ++l) I.openAt[static_cast<size_t>(l)].push_back(static_cast<int>(ri));
  }
  for (size_t t = 0; t < n; ++t)
    if (!I.rulesOf[t].empty()) I.eventTypes.push_back(static_cast<int>(t));
  if (maxOpen == 0) I.bitsUsed = I.eventTypes.empty() ? 0 : 1;
  // ---------------------------------------------------------------- the rule-free exact pass, lean form
  // Arc values come from a table over the (type, copies) pairs of G (rebuilt per call: caps -> kCapped, count rows folded in), so
  // a pass reads two int32 per arc (head, table index) and the vertex values; no predecessor array: the argmax is recovered
  // backward through the in-arcs (an in-arc whose tail value plus its value equals the head's value).
  if (I.rules.empty() && I.F.empty() && !forceGeneral_ && I.forceArc < 0 && !legacyFast_) {
    constexpr int64_t kCapped = INT64_MIN / 2;   // see the pass below: legal values lie in (-2^61, 2^61)
    const int32_t NV = G.nv();
    if (NV < 2 || G.arcs.empty()) {
      X.ok = true;
      X.nuBar = -1;
      lastBest_ = INT64_MIN;
      lastArg_.clear();
      st_.t += nowSec() - t0;
      return X;
    }
    I.buildTk();
    const size_t NT = I.tkType.size();
    I.tab.resize(NT);
    I.tab[0] = 0;
    for (size_t x = 1; x < NT; ++x) {
      const size_t t = static_cast<size_t>(I.tkType[x]);
      const int64_t k = I.tkK[x];
      int64_t v = kCapped;
      if (k <= I.cap[t]) {
        v = k * I.p[t];
        for (const auto &ck : cnt[t])
          if (k >= ck.first) v += ck.second;
      }
      I.tab[x] = v;
    }
    I.sF.assign(static_cast<size_t>(NV), kGraphNeg);
    int64_t *F = I.sF.data();
    const int32_t *hd = I.sHead.data(), *tk = I.sTk.data(), *fs = G.first.data();
    const int64_t *tab = I.tab.data();
    F[0] = 0;
    for (int32_t v = 0; v < NV - 1; ++v) {
      const int64_t fv = F[v];
      if (fv <= kGraphNeg) continue;
      for (int32_t e = fs[v], ee = fs[v + 1]; e < ee; ++e) {
        const int32_t h = hd[e];
        const int64_t c = fv + tab[tk[e]];
        F[h] = c > F[h] ? c : F[h];
      }
    }
    ++st_.dp_passes;
    const int64_t best = F[NV - 1];
    lastExactFlag_ = true;
    if (best <= kGraphNeg) {
      X.ok = true;
      X.nuBar = -1;
      lastBest_ = INT64_MIN;
      lastArg_.clear();
      st_.t += nowSec() - t0;
      return X;
    }
    std::vector<int32_t> arg(n, 0);
    I.buildRev();
    for (int32_t v = NV - 1; v != 0;) {
      int32_t prev = -1;
      for (int32_t r = I.rfirst[static_cast<size_t>(v)]; r < I.rfirst[static_cast<size_t>(v) + 1]; ++r) {
        const int32_t e = I.rarc[static_cast<size_t>(r)];
        const int32_t u = G.arcs[static_cast<size_t>(e)].tail;
        if (F[u] > kGraphNeg && F[u] + tab[tk[e]] == F[v]) {
          const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(e)];
          if (x.type >= 0) arg[static_cast<size_t>(x.type)] += x.k;
          prev = u;
          break;
        }
      }
      if (prev < 0) break;   // cannot happen: every finite value is attained by an in-arc
      v = prev;
    }
    lastBest_ = best;
    lastArg_ = arg;
    X.ok = true;
    X.Pstar = best;
    X.nuBar = nuUp(best, err, S);
    bool zero = true;
    for (int32_t c : arg) zero &= c == 0;
    if (!zero) {
      const double rc = reducedCost(arg, y);
      if (rc < -I.o.eps) { out.push_back({arg, rc, kExact}); ++st_.harvested; }
    }
    st_.t += nowSec() - t0;
    return X;
  }
  bool avReady = false;
  auto ensureAv = [&]() { if (!avReady) { computeAv(); avReady = true; } };
  if (I.forceArc < 0) {   // the (type, copies) values without caps for the dense DP (the ranges hold the caps)
    I.buildTk();
    I.tabNC.assign(I.tkType.size(), 0);
    for (size_t x = 1; x < I.tkType.size(); ++x) {
      const size_t t = static_cast<size_t>(I.tkType[x]);
      const int64_t k = I.tkK[x];
      int64_t v = k * I.p[t];
      for (const auto &ck : cnt[t])
        if (k >= ck.first) v += ck.second;
      I.tabNC[x] = v;
    }
  }
  // ---------------------------------------------------------------- the rule-free exact pass (best path only)
  if (I.rules.empty() && I.F.empty() && !forceGeneral_) {
    ensureAv();
    const int32_t NV = G.nv();
    if (NV < 2 || G.arcs.empty()) {
      X.ok = true;
      X.nuBar = -1;
      lastBest_ = INT64_MIN;
      lastArg_.clear();
      st_.t += nowSec() - t0;
      return X;
    }
    const size_t E = G.arcs.size();
    // caps: an arc with more copies than its type's cap is out (no branch in the pass): its value is kCapped = -2^62. Every
    // legal path value lies in (-2^61, 2^61) (the scale keeps M 2^b < 2^61) and a vertex is expanded only above kGraphNeg = -2^61,
    // so a path through a capped arc ends <= 2^61 - 2^62 = kGraphNeg (fix: with kGraphNeg as the arc value, a path
    // through a capped arc ended above kGraphNeg / 2 when the duals were large — artificial-dominated RMPs — and was returned)
    constexpr int64_t kCapped = INT64_MIN / 2;
    std::vector<int64_t> capx(n + 1, INT64_MAX);
    for (size_t i = 0; i < n; ++i) capx[i] = I.cap[i];
    {
      const int32_t *ty = I.sType.data(), *kk = I.sK.data();
      int64_t *av = I.av.data();
      for (size_t e = 0; e < E; ++e) av[e] = kk[e] > capx[static_cast<size_t>(ty[e])] ? kCapped : av[e];
    }
    I.sF.assign(static_cast<size_t>(NV), kGraphNeg);
    I.sPred.assign(static_cast<size_t>(NV), -1);
    int64_t *F = I.sF.data();
    int32_t *pred = I.sPred.data();
    const int32_t *hd = I.sHead.data(), *fs = G.first.data();
    const int64_t *av = I.av.data();
    F[0] = 0;
    for (int32_t v = 0; v < NV - 1; ++v) {
      const int64_t fv = F[v];
      if (fv <= kGraphNeg) continue;
      for (int32_t e = fs[v], ee = fs[v + 1]; e < ee; ++e) {
        const int32_t h = hd[e];
        const int64_t c = fv + av[e];
        const bool better = c > F[h];
        F[h] = better ? c : F[h];
        pred[h] = better ? e : pred[h];
      }
    }
    ++st_.dp_passes;
    const int64_t best = F[NV - 1];
    std::vector<int32_t> arg(n, 0);
    if (best > kGraphNeg)
      for (int32_t v = NV - 1; v != 0 && pred[v] >= 0;) {
        const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(pred[v])];
        if (x.type >= 0) arg[static_cast<size_t>(x.type)] += x.k;
        v = x.tail;
      }
    lastExactFlag_ = true;
    if (best <= kGraphNeg) {
      X.ok = true;
      X.nuBar = -1;
      lastBest_ = INT64_MIN;
      lastArg_.clear();
      st_.t += nowSec() - t0;
      return X;
    }
    lastBest_ = best;
    lastArg_ = arg;
    X.ok = true;
    X.Pstar = best;
    X.nuBar = nuUp(best, err, S);
    bool zero = true;
    for (int32_t c : arg) zero &= c == 0;
    if (!zero) {
      const double rc = reducedCost(arg, y);
      if (rc < -I.o.eps) { out.push_back({arg, rc, kExact}); ++st_.harvested; }
    }
    st_.t += nowSec() - t0;
    return X;
  }
  // ---------------------------------------------------------------- B&B over the relaxed rules
  // K: the harvest, and |F| + 2 (the bounded patterns and the empty path) so that the best column is in a complete list
  // the knapsack-first step supplies the columns, so the K-best list only needs |F| + 2 entries (bounded columns
  // and the empty path) beyond the harvest (default 1): memory and time scale with K (J0: K = 10 ran out of 13 GB at 1.5e7
  // vertices with cuts)
  I.K = std::max<int>(I.harvestK, static_cast<int>(I.F.size()) + 2);
  std::vector<int> relaxed;
  for (size_t ri = 0; ri < I.rules.size(); ++ri)
    if (!I.rules[ri].exact) relaxed.push_back(static_cast<int>(ri));
  struct Node {
    Impl::Ranges Rg;
    int64_t bound;
  };
  auto cmp = [](const Node &a, const Node &bb) { return a.bound < bb.bound; };
  std::priority_queue<Node, std::vector<Node>, decltype(cmp)> Q(cmp);
  Node root;
  root.Rg.lo.assign(n, 0);
  root.Rg.hi = I.cap;
  root.bound = INT64_MAX;
  Q.push(root);
  int64_t bestTrue = INT64_MIN, zeroBound = INT64_MIN;
  const bool lean = I.F.empty() && !forceGeneral_;
  std::vector<int32_t> bestArg;
  std::map<std::vector<int32_t>, double> harvest;   // pattern -> rc(y)
  long long nodes = 0;
  bool capped = false, timeUp = false;
  const long long cap = std::max<long long>(1, I.o.pair_bb_cap);
  int64_t openMax = INT64_MIN;
  auto trueValue = [&](const std::vector<int32_t> &a, int64_t dpv, bool &ok) {
    int64_t v = dpv;
    ok = true;
    for (int ri : relaxed) {
      int64_t rv;
      if (!I.ruleValue(I.rules[static_cast<size_t>(ri)], a, rv)) { ok = false; return v; }
      v += rv;
    }
    return v;
  };
  while (!Q.empty()) {
    Node nd = Q.top();
    Q.pop();
    if (nd.bound <= bestTrue) break;   // every open node is dominated
    if (nodes >= cap || (I.o.deadline > 0 && nowSec() > I.o.deadline)) {
      capped = true;
      openMax = std::max(openMax, nd.bound);
      while (!Q.empty()) { openMax = std::max(openMax, Q.top().bound); Q.pop(); }
      break;
    }
    ++nodes;
    if (std::getenv("LBP_DEBUG_GP")) std::fprintf(stderr, "gp bb node %lld bound %lld best %lld queue %zu\n", nodes, (long long) nd.bound, (long long) bestTrue, Q.size());
    // the relaxed rules' best values under the node's ranges
    int64_t relaxPlus = 0;
    bool feasible = true;
    for (int ri : relaxed) {
      int64_t mx;
      if (!I.ruleMax(I.rules[static_cast<size_t>(ri)], nd.Rg, mx)) { feasible = false; break; }
      relaxPlus += mx;
    }
    if (!feasible) continue;
    bool tu = false;
    std::vector<int32_t> aFirst;
    int64_t dpFirst = 0;
    if (lean) {   // one value per state, the path by a backward pass
      std::vector<int32_t> a;
      bool dense = false;
      if (I.forceArc >= 0) ensureAv();
      int64_t v = denseOff_ ? kGraphNeg : I.dpDense(nd.Rg, I.o.deadline, tu, a, dense);
      if (!dense && !tu) { ensureAv(); v = I.dpLean(nd.Rg, I.o.deadline, tu, a); }
      ++st_.dp_passes;
      if (tu) { capped = timeUp = true; openMax = std::max(openMax, nd.bound); while (!Q.empty()) { openMax = std::max(openMax, Q.top().bound); Q.pop(); } break; }
      if (v <= kGraphNeg / 2) continue;
      bool zero = true;
      for (int32_t c : a) zero &= c == 0;
      if (zero) { zeroBound = std::max(zeroBound, v + relaxPlus); continue; }   // the best is the empty path: a bound only
      bool ok;
      const int64_t tv = trueValue(a, v, ok);
      if (ok) {
        if (tv > bestTrue) { bestTrue = tv; bestArg = a; }
        const double rc = reducedCost(a, y);
        if (rc < -I.o.eps) harvest.emplace(a, rc);
      }
      aFirst = a;
      dpFirst = v;
    } else {
    ensureAv();
    const int32_t ts = I.dp(nd.Rg, I.o.deadline, tu);
    ++st_.dp_passes;
    if (tu) { capped = timeUp = true; openMax = std::max(openMax, nd.bound); while (!Q.empty()) { openMax = std::max(openMax, Q.top().bound); Q.pop(); } break; }
    if (ts < 0) continue;   // no path in this subtree
    const Impl::Slot TS = I.slots[static_cast<size_t>(ts)];
    int jFirst = -1;
    for (int32_t r = 0; r < TS.cnt; ++r) {
      std::vector<int32_t> a = I.pathOf(ts, r);
      const int64_t dpv = I.ents[static_cast<size_t>(ts) * static_cast<size_t>(I.K) + static_cast<size_t>(r)].v;
      bool zero = true;
      for (int32_t v : a) zero &= v == 0;
      if (zero || I.Fset.count(a)) continue;   // the empty path is not a column
      bool ok;
      const int64_t tv = trueValue(a, dpv, ok);
      if (jFirst < 0) { jFirst = r; aFirst = a; }
      if (!ok) continue;
      if (tv > bestTrue) { bestTrue = tv; bestArg = a; }
      const double rc = reducedCost(a, y);
      if (rc < -I.o.eps) harvest.emplace(a, rc);
    }
    if (jFirst < 0) continue;   // every listed path is bounded (and the list is complete: K = |F| + 1)
    dpFirst = I.ents[static_cast<size_t>(ts) * static_cast<size_t>(I.K) + static_cast<size_t>(jFirst)].v;
    }
    const int64_t bound = dpFirst + relaxPlus;
    if (bound <= bestTrue) continue;   // solved: the first non-bounded path attains the node's bound (or is dominated)
    // branch on a relaxed rule the first path does not attain
    int br = -1;
    for (int ri : relaxed) {
      int64_t mx, rv;
      I.ruleMax(I.rules[static_cast<size_t>(ri)], nd.Rg, mx);
      if (!I.ruleValue(I.rules[static_cast<size_t>(ri)], aFirst, rv) || rv < mx) { br = ri; break; }
    }
    if (br < 0) continue;   // cannot happen (bound > bestTrue means some rule is not attained)
    const Impl::Rule &R = I.rules[static_cast<size_t>(br)];
    if (std::getenv("LBP_DEBUG_GP")) {
      std::fprintf(stderr, "  branch rule kind %d types", R.kind);
      for (int t : R.types) std::fprintf(stderr, " %d[%lld,%lld](a=%d)", t, (long long) nd.Rg.lo[(size_t) t], (long long) nd.Rg.hi[(size_t) t], aFirst[(size_t) t]);
      std::fprintf(stderr, "\n");
    }
    auto push = [&](Impl::Ranges Rg) {
      for (size_t t = 0; t < n; ++t)
        if (Rg.lo[t] > Rg.hi[t]) return;
      Q.push({std::move(Rg), bound});
    };
    if (R.kind == 3) {
      // a cut type with more copies on the first path than its lower range: x_t <= a_t - 1 | x_t >= a_t
      int tb = -1;
      for (int t : R.types)
        if (aFirst[static_cast<size_t>(t)] > nd.Rg.lo[static_cast<size_t>(t)]) { tb = t; break; }
      if (tb < 0) continue;
      Impl::Ranges A1 = nd.Rg, A2 = nd.Rg;
      A1.hi[static_cast<size_t>(tb)] = aFirst[static_cast<size_t>(tb)] - 1;
      A2.lo[static_cast<size_t>(tb)] = aFirst[static_cast<size_t>(tb)];
      push(std::move(A1));
      push(std::move(A2));
    } else {
      // the four states (x_i > 0, x_j > 0), those the hard rule excludes dropped: each child fixes the rule's value
      const size_t i = static_cast<size_t>(R.types[0]), j = static_cast<size_t>(R.types[1]);
      for (int bi = 0; bi < 2; ++bi)
        for (int bj = 0; bj < 2; ++bj) {
          if ((R.kind == 1 && bi && bj) || (R.kind == 2 && bi != bj)) continue;
          Impl::Ranges A = nd.Rg;
          if (bi) A.lo[i] = std::max<int64_t>(1, A.lo[i]); else A.hi[i] = 0;
          if (bj) A.lo[j] = std::max<int64_t>(1, A.lo[j]); else A.hi[j] = 0;
          push(std::move(A));
        }
    }
  }
  st_.bb_nodes += nodes;
  if (capped) ++st_.bb_capped;
  st_.t += nowSec() - t0;
  if (timeUp && bestTrue == INT64_MIN) return X;   // the deadline: no valid bound
  const int64_t upper = std::max(capped ? std::max(bestTrue, openMax) : bestTrue, zeroBound);
  lastExactFlag_ = !capped;
  if (upper == INT64_MIN) {   // no path: nothing prices out, nuBar = -1 (every path set is empty)
    X.ok = true;
    X.nuBar = -1;
    X.Pstar = 0;
    lastBest_ = INT64_MIN;
    lastArg_.clear();
    return X;
  }
  lastBest_ = bestTrue;
  lastArg_ = bestArg;
  X.ok = true;
  X.Pstar = upper;
  X.nuBar = nuUp(upper, err, S);
  // harvest: the k best by reduced cost
  std::vector<std::pair<double, const std::vector<int32_t> *>> hv;
  for (const auto &h : harvest) hv.emplace_back(h.second, &h.first);
  std::stable_sort(hv.begin(), hv.end(), [](const auto &a, const auto &bb) { return a.first < bb.first; });
  for (size_t k = 0; k < hv.size() && static_cast<int>(k) < I.harvestK; ++k) {
    out.push_back({*hv[k].second, hv[k].first, k == 0 ? kExact : kHarvest});
    ++st_.harvested;
  }
  return X;
}

void graphCompletionCounts(const KeptGraph &G, std::vector<long double> &N, long double *total, std::vector<std::vector<long double>> *Nk,
                           const std::vector<int64_t> *cap) {
  auto usable = [&](const KeptGraph::Arc &a) { return !cap || a.type < 0 || a.k <= (*cap)[static_cast<size_t>(a.type)]; };
  const int32_t nv = G.nv();
  N.assign(static_cast<size_t>(G.n), 0.0L);
  if (Nk) Nk->assign(static_cast<size_t>(G.n), {});
  if (nv <= 0) { if (total) *total = 0; return; }
  std::vector<long double> f(static_cast<size_t>(nv), 0.0L), g(static_cast<size_t>(nv), 0.0L);
  f[0] = 1.0L;
  for (int32_t v = 0; v < nv; ++v) {   // vertices are in topological order, arcs sorted by tail (CSR)
    if (f[static_cast<size_t>(v)] == 0) continue;
    for (int32_t e = G.first[static_cast<size_t>(v)]; e < G.first[static_cast<size_t>(v) + 1]; ++e)
      if (usable(G.arcs[static_cast<size_t>(e)])) f[static_cast<size_t>(G.arcs[static_cast<size_t>(e)].head)] += f[static_cast<size_t>(v)];
  }
  g[static_cast<size_t>(G.term())] = 1.0L;
  for (int32_t v = nv; v-- > 0;)
    for (int32_t e = G.first[static_cast<size_t>(v)]; e < G.first[static_cast<size_t>(v) + 1]; ++e)
      if (usable(G.arcs[static_cast<size_t>(e)])) g[static_cast<size_t>(v)] += g[static_cast<size_t>(G.arcs[static_cast<size_t>(e)].head)];
  for (const auto &a : G.arcs) {
    if (a.type < 0 || a.k <= 0 || !usable(a)) continue;
    const long double c = f[static_cast<size_t>(a.tail)] * g[static_cast<size_t>(a.head)];
    N[static_cast<size_t>(a.type)] += c;
    if (Nk) {
      auto &row = (*Nk)[static_cast<size_t>(a.type)];
      if (row.size() <= static_cast<size_t>(a.k)) row.resize(static_cast<size_t>(a.k) + 1, 0.0L);
      row[static_cast<size_t>(a.k)] += c;
    }
  }
  if (total) *total = f[static_cast<size_t>(G.term())];
}

}  // namespace lbp::cg
