// Farkas.cpp — certified infeasibility of a restricted master.
#include "lbp/Farkas.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "lbp/Pricer.h"

namespace lbp::cg {

namespace {

__extension__ typedef __int128 i128;
constexpr int64_t kNeg = std::numeric_limits<int64_t>::min() / 4;

// a branch-and-bound node: per-type bounds, the arc row's status (G), the decided rows (0 open, 1 hit, -1 not hit)
struct BbNode {
  std::vector<int32_t> lb, ub;
  int arc = 0;                         // 0 free, 1 must use the arc, -1 must not
  std::vector<int8_t> dec;             // per pair row
};

struct Solver {
  const FarkasSpace &S;
  const std::vector<int64_t> &p;       // item profits (n)
  const std::vector<int64_t> &pr;      // pair-row profits
  int64_t parc = 0;                    // the arc row's profit
  size_t n;
  Solver(const FarkasSpace &s, const std::vector<int64_t> &pi, const std::vector<int64_t> &prow, int64_t pa)
      : S(s), p(pi), pr(prow), parc(pa), n(pi.size()) {}

  // max Σ p_i a_i over the space restricted by the node's bounds; argmax in a. kNeg: empty.
  int64_t itemsMax(const BbNode &b, std::vector<int32_t> &a) const { return S.G ? dagMax(b, a) : knapMax(b, a); }

  // bounded knapsack, exact load: mandatory lb part, then binary-split optional copies; loads in [max(lo, 0), c]
  int64_t knapMax(const BbNode &b, std::vector<int32_t> &a) const {
    const Instance &in = *S.in;
    const int64_t c = in.c;
    int64_t L0 = 0, P0 = 0;
    for (size_t i = 0; i < n; ++i) {
      if (b.lb[i] > b.ub[i]) return kNeg;
      L0 += static_cast<int64_t>(b.lb[i]) * in.w[i];
      P0 += static_cast<int64_t>(b.lb[i]) * p[i];
      if (L0 > c) return kNeg;
    }
    const int64_t C = c - L0;
    const bool window = S.lo > L0;
    struct Piece { int32_t i, cnt; };
    std::vector<Piece> pcs;
    for (size_t i = 0; i < n; ++i) {
      int32_t free = b.ub[i] - b.lb[i];
      if (free <= 0 || in.w[i] > C) continue;
      if (p[i] <= 0 && !window) continue;   // never improves the max without a window
      free = static_cast<int32_t>(std::min<int64_t>(free, C / in.w[i]));
      for (int32_t k = 1; free > 0; k <<= 1) {
        const int32_t t = std::min(k, free);
        pcs.push_back({static_cast<int32_t>(i), t});
        free -= t;
      }
    }
    std::vector<int64_t> dp(static_cast<size_t>(C) + 1, kNeg);
    dp[0] = 0;
    const size_t words = (static_cast<size_t>(C) + 64) / 64;
    std::vector<uint64_t> take(pcs.size() * words, 0);
    for (size_t q = 0; q < pcs.size(); ++q) {
      const int64_t W = in.w[static_cast<size_t>(pcs[q].i)] * pcs[q].cnt;
      const int64_t P = p[static_cast<size_t>(pcs[q].i)] * pcs[q].cnt;
      uint64_t *tk = &take[q * words];
      for (int64_t x = C; x >= W; --x) {
        const int64_t from = dp[static_cast<size_t>(x - W)];
        if (from == kNeg) continue;
        if (from + P > dp[static_cast<size_t>(x)]) {
          dp[static_cast<size_t>(x)] = from + P;
          tk[static_cast<size_t>(x) / 64] |= uint64_t{1} << (x % 64);
        }
      }
    }
    int64_t best = kNeg, bx = -1;
    const int64_t xmin = std::max<int64_t>(0, S.lo - L0);
    for (int64_t x = xmin; x <= C; ++x)
      if (dp[static_cast<size_t>(x)] > best) { best = dp[static_cast<size_t>(x)]; bx = x; }
    if (best == kNeg) return kNeg;
    a.assign(n, 0);
    for (size_t i = 0; i < n; ++i) a[i] = b.lb[i];
    for (size_t q = pcs.size(); q-- > 0 && bx > 0;) {
      if (take[q * words + static_cast<size_t>(bx) / 64] >> (bx % 64) & 1) {
        a[static_cast<size_t>(pcs[q].i)] += pcs[q].cnt;
        bx -= in.w[static_cast<size_t>(pcs[q].i)] * pcs[q].cnt;
      }
    }
    return P0 + best;
  }

  // longest path over G with the node's bounds (a type's count is the k of its arc, 0 on a skip; an arc spanning layers
  // [l, l') sets the types l+1 .. l'-1 (and l for a skip) to 0); arc status by a 2-state DP
  int64_t dagMax(const BbNode &b, std::vector<int32_t> &a) const {
    const KeptGraph &G = *S.G;
    const int32_t NV = G.nv();
    if (NV < 2 || G.arcs.empty()) return kNeg;
    for (size_t i = 0; i < n; ++i) if (b.lb[i] > b.ub[i]) return kNeg;
    std::vector<int32_t> need(n + 2, 0);   // prefix count of the types with lb > 0
    for (size_t i = 0; i < n; ++i) need[i + 1] = need[i] + (b.lb[i] > 0);
    for (size_t i = n; i + 1 < need.size(); ++i) need[i + 1] = need[i];
    auto zeroOk = [&](int32_t l0, int32_t l1) {   // types l0 .. l1-1 may be 0
      l0 = std::clamp<int32_t>(l0, 0, static_cast<int32_t>(n));
      l1 = std::clamp<int32_t>(l1, 0, static_cast<int32_t>(n));
      return l1 <= l0 || need[static_cast<size_t>(l1)] == need[static_cast<size_t>(l0)];
    };
    const int states = S.forceArc >= 0 && b.arc == 1 ? 2 : 1;
    std::vector<int64_t> F(static_cast<size_t>(NV) * states, kNeg);
    std::vector<int32_t> pred(static_cast<size_t>(NV) * states, -1);
    F[0] = 0;
    for (int32_t v = 0; v < NV; ++v)
      for (int s = 0; s < states; ++s) {
        const int64_t fv = F[static_cast<size_t>(v) * states + s];
        if (fv == kNeg) continue;
        for (int32_t e = G.first[static_cast<size_t>(v)]; e < G.first[static_cast<size_t>(v) + 1]; ++e) {
          const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(e)];
          if (S.forceArc >= 0 && e == S.forceArc && b.arc == -1) continue;
          const int32_t l0 = G.layer[static_cast<size_t>(v)], l1 = G.layer[static_cast<size_t>(x.head)];
          int64_t val = 0;
          if (x.type >= 0) {
            const size_t t = static_cast<size_t>(x.type);
            if (x.k < b.lb[t] || x.k > b.ub[t]) continue;
            if (!zeroOk(x.type + 1, l1)) continue;
            val = static_cast<int64_t>(x.k) * p[t];
          } else if (!zeroOk(l0, l1)) {
            continue;
          }
          const int s2 = states == 2 && e == S.forceArc ? 1 : s;
          const size_t h = static_cast<size_t>(x.head) * states + s2;
          if (fv + val > F[h]) { F[h] = fv + val; pred[h] = e * 2 + s; }
        }
      }
    const int sEnd = states - 1;
    const int64_t best = F[static_cast<size_t>(NV - 1) * states + sEnd];
    if (best == kNeg) return kNeg;
    a.assign(n, 0);
    int32_t v = NV - 1;
    int s = sEnd;
    while (v != 0) {
      const int32_t code = pred[static_cast<size_t>(v) * states + s];
      const KeptGraph::Arc &x = G.arcs[static_cast<size_t>(code / 2)];
      if (x.type >= 0) a[static_cast<size_t>(x.type)] += x.k;
      v = x.tail;
      s = code % 2;
    }
    return best;
  }
};

bool hits(const PairRow &r, const std::vector<int32_t> &a) { return rowHits(r, a); }

}  // namespace

FarkasResult farkasCertify(const FarkasSpace &S, const std::vector<double> &yIn, const std::vector<double> &rhs,
                           const std::vector<std::vector<std::pair<int, double>>> &explicitCols, double timeCap) {
  const double t0 = steadyNow();
  FarkasResult R;
  const Instance &in = *S.in;
  const size_t n = in.n(), m = S.pairs.size(), nc = S.cuts.size(), na = S.forceArc >= 0 ? 1 : 0;
  const size_t rows = n + m + nc + na;
  auto done = [&](const char *why) { R.why = why; R.t = steadyNow() - t0; return R; };
  if (yIn.size() < rows || rhs.size() < rows) return done("no-ray");
  // senses: items G (or E), pairs as given, cuts L, arc G
  auto sense = [&](size_t r) -> char {
    if (r < n) return S.eqItems ? 'E' : 'G';
    if (r < n + m) return S.pairs[r - n].sense;
    if (r < n + m + nc) return 'L';
    return 'G';
  };
  double ymax = 0;
  for (size_t r = 0; r < rows; ++r) ymax = std::max(ymax, std::fabs(yIn[r]));
  if (!(ymax > 0) || !std::isfinite(ymax)) return done("no-ray");
  // bits: |p·a| <= 2^b (N_max + rows + 1) must stay below 2^61
  const int64_t nmax = std::max<int64_t>(1, in.nMax());
  int b = 52;
  while (b > 20 && std::ldexp(1.0, b) * static_cast<double>(nmax + static_cast<int64_t>(rows) + 1) > std::ldexp(1.0, 61)) --b;
  R.bits = b;
  const double shift = std::ldexp(1.0, -40);
  std::vector<int64_t> P(rows);
  for (size_t r = 0; r < rows; ++r) {
    double y = yIn[r] / ymax - shift;   // rounding down keeps G rows >= 0 (clamped), L rows <= 0
    const char s = sense(r);
    if (s == 'G' && y < 0) y = 0;
    if (s == 'L' && y > 0) return done("sign");
    P[r] = static_cast<int64_t>(std::floor(std::ldexp(y, b)));
    if (s == 'G' && P[r] < 0) P[r] = 0;
  }
  // p·d > 0 (exact; the right-hand sides are integers)
  i128 pd = 0;
  for (size_t r = 0; r < rows; ++r) {
    const double d = rhs[r];
    if (d != std::floor(d) || std::fabs(d) > 1e15) return done("rhs");
    pd += static_cast<i128>(P[r]) * static_cast<i128>(static_cast<int64_t>(d));
  }
  R.pd = static_cast<long double>(pd);
  if (pd <= 0) return done("pd-nonpositive");
  // cut rows: p <= 0 (L rows), coefficients >= 0: dropped (upper bound)
  // explicit columns
  for (const auto &col : explicitCols) {
    i128 v = 0;
    for (const auto &e : col) {
      if (e.second != std::floor(e.second)) return done("explicit-column");
      v += static_cast<i128>(P[static_cast<size_t>(e.first)]) * static_cast<i128>(static_cast<int64_t>(e.second));
    }
    if (v > 0) return done("explicit-column");
  }
  // the exact value p·a of a pattern over every row (pair rows, cuts, the arc row)
  auto valueOf = [&](const std::vector<int32_t> &a) -> i128 {
    i128 v = 0;
    for (size_t i = 0; i < n; ++i) v += static_cast<i128>(P[i]) * a[i];
    for (size_t r = 0; r < m; ++r) if (rowHits(S.pairs[r], a)) v += P[n + r];
    for (size_t k = 0; k < nc; ++k) v += static_cast<i128>(P[n + m + k]) * srCoef(S.cuts[k], a);
    if (na) {
      std::vector<int32_t> arcs;
      if (S.G->pathArcs(a, arcs) && std::find(arcs.begin(), arcs.end(), S.forceArc) != arcs.end()) v += P[n + m + nc];
    }
    return v;
  };
  // bounded columns: p·d - Σ u_a max(0, p·a) > 0 (u rounded up)
  for (const auto &b : S.bounded) {
    if (b.second <= 0) continue;
    const i128 v = valueOf(b.first);
    if (v > 0) pd -= v * static_cast<i128>(static_cast<int64_t>(std::ceil(b.second - 1e-9)));
  }
  R.pd = static_cast<long double>(pd);
  if (pd <= 0) return done("pd-bounded");
  auto isBounded = [&](const std::vector<int32_t> &a) {
    for (const auto &b : S.bounded) if (b.first == a) return true;
    return false;
  };
  std::vector<int64_t> pItems(P.begin(), P.begin() + static_cast<long>(n));
  std::vector<int64_t> pRows(P.begin() + static_cast<long>(n), P.begin() + static_cast<long>(n + m));
  const int64_t pArc = na ? P[n + m + nc] : 0;
  Solver sv(S, pItems, pRows, pArc);
  // branch and bound over the pair rows' and the arc row's hit status
  std::vector<BbNode> stack;
  BbNode root;
  root.lb.assign(n, 0);
  root.ub.assign(n, 0);
  for (size_t i = 0; i < n; ++i) root.ub[i] = static_cast<int32_t>(std::max<int64_t>(0, std::min<int64_t>(S.cap[i], in.c / in.w[i])));
  root.dec.assign(m, 0);
  // the hard rules (lazily — expanding them up front doubled the start nodes per rule, all 131 bb-cap failures of
  // J1''): count rows 'L' rhs <= 0 in the caps; apart rows ('L', rhs 0: not hit) and together rows ('G' rhs >= 1, d̄_i =
  // d̄_j = 1: both 0 or both >= 1) are branched on only when the argmax violates them
  std::vector<char> apartR(m, 0), togetherR(m, 0);
  for (size_t r = 0; r < m; ++r) {
    const PairRow &pr = S.pairs[r];
    const size_t i = static_cast<size_t>(pr.i), j = static_cast<size_t>(pr.j);
    if (pr.k > 0 && pr.sense == 'L' && pr.rhs <= 1e-9) { root.ub[i] = std::min(root.ub[i], pr.k - 1); root.dec[r] = -1; continue; }
    apartR[r] = pr.k == 0 && pr.sense == 'L' && pr.rhs <= 1e-9;
    togetherR[r] = pr.k == 0 && pr.sense == 'G' && pr.rhs >= 1 - 1e-9 && S.dem.size() == n && S.dem[i] == 1 && S.dem[j] == 1;
  }
  stack.push_back(root);
  int64_t bestFound = kNeg;
  std::vector<int32_t> a;
  while (!stack.empty()) {
    ++R.bb_nodes;
    if ((R.bb_nodes & 15) == 0 && steadyNow() - t0 > timeCap) return done("bb-time");
    BbNode nd = std::move(stack.back());
    stack.pop_back();
    const int64_t base = sv.itemsMax(nd, a);
    if (base == kNeg) continue;
    // relaxation: + every positive undecided row, + decided hit rows; negative undecided rows dropped
    i128 relax = base;
    for (size_t r = 0; r < m; ++r)
      if (nd.dec[r] == 1 || (nd.dec[r] == 0 && pRows[r] > 0)) relax += pRows[r];
    if (na && (nd.arc == 1 || (nd.arc == 0 && pArc > 0))) relax += pArc;
    if (relax <= 0) { bestFound = std::max<int64_t>(bestFound, static_cast<int64_t>(relax)); continue; }
    // the argmax's exact value (cuts included: their p <= 0)
    i128 val = base;
    for (size_t r = 0; r < m; ++r) if (hits(S.pairs[r], a)) val += pRows[r];
    for (size_t k = 0; k < nc; ++k) val += static_cast<i128>(P[n + m + k]) * srCoef(S.cuts[k], a);
    bool onArc = false;
    if (na) {
      std::vector<int32_t> arcs;
      onArc = S.G->pathArcs(a, arcs) && std::find(arcs.begin(), arcs.end(), S.forceArc) != arcs.end();
      if (onArc) val += pArc;
    }
    {   // a violated hard rule: branch on it (both children respect it)
      int hv = -1;
      for (size_t r = 0; r < m && hv < 0; ++r) {
        if (nd.dec[r] != 0) continue;
        const size_t i = static_cast<size_t>(S.pairs[r].i), j = static_cast<size_t>(S.pairs[r].j);
        if ((apartR[r] && a[i] > 0 && a[j] > 0) || (togetherR[r] && (a[i] > 0) != (a[j] > 0))) hv = static_cast<int>(r);
      }
      if (hv >= 0) {
        const size_t r = static_cast<size_t>(hv), i = static_cast<size_t>(S.pairs[r].i), j = static_cast<size_t>(S.pairs[r].j);
        if (apartR[r]) {
          BbNode o1 = nd, o2 = nd;
          o1.dec[r] = o2.dec[r] = -1;
          o1.ub[i] = 0;
          o2.lb[i] = std::max(o2.lb[i], 1);
          o2.ub[j] = 0;
          stack.push_back(std::move(o1));
          stack.push_back(std::move(o2));
        } else {
          BbNode z = nd, h = nd;
          z.dec[r] = -1;
          z.ub[i] = z.ub[j] = 0;
          h.dec[r] = 1;
          h.lb[i] = std::max(h.lb[i], 1);
          h.lb[j] = std::max(h.lb[j], 1);
          stack.push_back(std::move(z));
          stack.push_back(std::move(h));
        }
        continue;
      }
    }
    if (isBounded(a)) {   // F is outside the max (its term is in p·d): exclude a by branching on the first differing type
      BbNode pre = nd;
      for (size_t i = 0; i < n; ++i) {
        if (pre.lb[i] == pre.ub[i]) continue;
        if (a[i] - 1 >= pre.lb[i]) { BbNode c = pre; c.ub[i] = a[i] - 1; stack.push_back(std::move(c)); }
        if (a[i] + 1 <= pre.ub[i]) { BbNode c = pre; c.lb[i] = a[i] + 1; stack.push_back(std::move(c)); }
        pre.lb[i] = pre.ub[i] = a[i];
      }
      continue;
    }
    if (val > 0) {   // an improving column of the Farkas system: not certified
      R.best = static_cast<long double>(val);
      R.column = a;
      return done("max-positive");
    }
    // branch on a row where the relaxation and the argmax disagree
    int pick = -1;
    for (size_t r = 0; r < m && pick < 0; ++r)
      if (nd.dec[r] == 0 && pRows[r] != 0 && (pRows[r] > 0) != hits(S.pairs[r], a)) pick = static_cast<int>(r);
    if (pick < 0 && na && nd.arc == 0 && pArc > 0 && !onArc) pick = static_cast<int>(m);
    if (pick < 0) {   // relax > 0 but val <= 0 with no disagreement: only the dropped cuts differ — cannot refine
      return done("bb-cut");
    }
    if (pick == static_cast<int>(m)) {
      BbNode h = nd, o = nd;
      h.arc = 1;
      o.arc = -1;
      stack.push_back(std::move(o));
      stack.push_back(std::move(h));
      continue;
    }
    const PairRow &pr = S.pairs[static_cast<size_t>(pick)];
    const size_t i = static_cast<size_t>(pr.i), j = static_cast<size_t>(pr.j);
    BbNode h = nd;
    h.dec[static_cast<size_t>(pick)] = 1;
    if (pr.k > 0) {
      h.lb[i] = std::max(h.lb[i], pr.k);
      BbNode o = nd;
      o.dec[static_cast<size_t>(pick)] = -1;
      o.ub[i] = std::min(o.ub[i], pr.k - 1);
      stack.push_back(std::move(o));
    } else {
      h.lb[i] = std::max(h.lb[i], 1);
      h.lb[j] = std::max(h.lb[j], 1);
      BbNode o1 = nd, o2 = nd;   // not hit: a_i = 0, or a_i >= 1 and a_j = 0
      o1.dec[static_cast<size_t>(pick)] = -1;
      o1.ub[i] = 0;
      o2.dec[static_cast<size_t>(pick)] = -1;
      o2.lb[i] = std::max(o2.lb[i], 1);
      o2.ub[j] = 0;
      stack.push_back(std::move(o1));
      stack.push_back(std::move(o2));
    }
    stack.push_back(std::move(h));
  }
  R.best = bestFound == kNeg ? 0 : static_cast<long double>(bestFound);
  R.certified = true;
  return done("certified");
}

}  // namespace lbp::cg
