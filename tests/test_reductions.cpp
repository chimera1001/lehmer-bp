// test_reductions.cpp —.
//  rules      10^4 random σ = 0 instances (random multisets with W = L C, planted perfect packings, the 15-item non-IRUP kernel 21, 10x3,
//             9x5, 7x3, 6x3 (c = 27 s) with up to two triplets added by the generator rule, and its AI-like split 9 -> 6 + 3): the presolve
//             at the root (X0-X4) and in node mode (random apart rules, X0 / X3 / X4 only); for every applied rule the existence of a
//             perfect packing before and after agrees with brute force (node mode: packings whose bins hold no apart pair; a fixed bin
//             must respect the rules too), X0 only where none exists; the root verdict (X0, or the exact-cover DFS on the residual)
//             equals brute force and every packing it reports is checked; every log passes xcheck, and corrupted logs fail it
// (rules) + blocker branching: the raw items with X0 only at the nodes, with and without blockers; a blocker node with
//             a merge child left out, or a two-item blocker set cut to one item, fails xcheck
//  generator  ANI-like instances: the kernel x 3000 (c = 81 000) with h = 60 triplets (a_k in (c/2, 3c/4], no subset of the earlier items
//             completes a_k): the presolve leaves exactly the kernel and decides "no perfect packing"; AI-like (one 9 split into 6 + 3):
//             a packing, checked
// (rules) + xsearch: from the presolved residual, from the raw items, and from the raw items with X0 only at the nodes
//             (branching + memo): the verdict = brute force; every log passes xcheck (an infeasible verdict through its whole search tree);
//             a trace with a child left out or a memo hit on an unknown node fails
//  solve      the solver with xred = root / root+nodes (and xred_kernel = 0: the reduced instance solved by B&P), price_k_dive = 1, on random
//             σ = 0 instances: the optimum equals the exact-cover answer, every xred log passes xcheck; xred = off reproduces engine
//             (nodes_hash)
// Argument: scale factor (default 1). TEST23_ONLY=name runs one test.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <pthread.h>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "lbp/BranchPrice.h"
#include "lbp/Readers.h"
#include "lbp/Post21.h"
#include "lbp/ExactCover.h"
#include "lbp/XCheck.h"
#include "lbp/Xred.h"

using namespace lbp;
using bp::XItem;

static long fails = 0, checks = 0;
#define FAIL(...) do { std::fprintf(stderr, "FAIL " __VA_ARGS__); std::fputc('\n', stderr); ++fails; } while (0)

static std::mt19937_64 rng(2323);
static int64_t uni(int64_t lo, int64_t hi) { return lo + (int64_t) (rng() % (uint64_t) (hi - lo + 1)); }

// ---------------------------------------------------------------- brute force (items with types; apart pairs of types)
struct Brute {
  int64_t C = 0;
  std::set<std::pair<int, int>> apart;   // (i, j), i <= j; (i, i): no two items of type i in a bin
  long long nodes = 0;
  bool clash(const XItem &a, const XItem &b) const {
    for (int x : a.types)
      for (int y : b.types)
        if (apart.count({std::min(x, y), std::max(x, y)})) return true;
    return false;
  }
  bool validBin(const std::vector<XItem> &b) const {
    int64_t s = 0;
    for (size_t i = 0; i < b.size(); ++i) {
      s += b[i].w;
      for (size_t j = i + 1; j < b.size(); ++j) if (clash(b[i], b[j])) return false;
      // an item's own types (a merged item): (i, i) forbids two copies inside it as well
      for (size_t p = 0; p < b[i].types.size(); ++p)
        for (size_t q = p + 1; q < b[i].types.size(); ++q) {
          const int x = b[i].types[p], y = b[i].types[q];
          if (apart.count({std::min(x, y), std::max(x, y)})) return false;
        }
    }
    return s == C;
  }
  std::set<std::vector<std::string>> failed;
  static std::string key(const XItem &a) { return bp::xitemStr(a); }
  bool solve(std::vector<XItem> R) {
    if (R.empty()) return true;
    std::sort(R.begin(), R.end(), [](const XItem &a, const XItem &b) { return a.w != b.w ? a.w > b.w : key(a) < key(b); });
    std::vector<std::string> k;
    for (const auto &x : R) k.push_back(key(x));
    if (failed.count(k)) return false;
    ++nodes;
    // the first item's bin: subsets of the rest (index increasing, equal keys taken in order)
    std::vector<XItem> bin = {R[0]};
    std::vector<char> used(R.size(), 0);
    used[0] = 1;
    std::function<bool(size_t, int64_t)> rec = [&](size_t j, int64_t need) -> bool {
      if (need == 0) {
        if (!validBin(bin)) return false;
        std::vector<XItem> rest;
        for (size_t t = 0; t < R.size(); ++t) if (!used[t]) rest.push_back(R[t]);
        return solve(rest);
      }
      for (size_t t = j; t < R.size(); ++t) {
        if (used[t] || R[t].w > need) continue;
        if (t > j && key(R[t]) == key(R[t - 1]) && !used[t - 1]) continue;   // equal items: take them in order
        bool ok = true;
        for (const auto &b : bin) ok &= !clash(b, R[t]);
        if (!ok) continue;
        used[t] = 1;
        bin.push_back(R[t]);
        const bool r = rec(t + 1, need - R[t].w);
        bin.pop_back();
        used[t] = 0;
        if (r) return true;
      }
      return false;
    };
    const bool ok = rec(1, C - R[0].w);
    if (!ok) failed.insert(k);
    return ok;
  }
};

static std::vector<XItem> itemsOf(const std::vector<int64_t> &ws) {   // each weight its own type, by decreasing weight (= instOf's types)
  std::map<int64_t, int, std::greater<int64_t>> type;
  for (int64_t w : ws) type.emplace(w, 0);
  int t = 0;
  for (auto &kv : type) kv.second = t++;
  std::vector<XItem> v;
  for (int64_t w : ws) { XItem x; x.w = w; x.types = {type[w]}; v.push_back(x); }
  return v;
}

static bool parseItem(const std::string &tok, XItem &it) {
  const size_t c = tok.find(':');
  if (c == std::string::npos) return false;
  it.w = std::atoll(tok.substr(0, c).c_str());
  it.types.clear();
  std::stringstream ss(tok.substr(c + 1));
  std::string t;
  while (std::getline(ss, t, '.')) it.types.push_back(std::atoi(t.c_str()));
  return it.w > 0 && !it.types.empty();
}
static bool takeItem(std::vector<XItem> &R, const XItem &x) {
  for (size_t k = 0; k < R.size(); ++k)
    if (R[k].w == x.w && R[k].types == x.types) { R.erase(R.begin() + (long) k); return true; }
  return false;
}

// replay the rule lines on R: existence before == after for every rule; X0 only where none exists. Returns false on a failure.
static bool replay(const std::vector<std::string> &lines, std::vector<XItem> R, int64_t C, const std::set<std::pair<int, int>> &apart, const char *tag, int it) {
  Brute B0;
  B0.C = C;
  B0.apart = apart;
  bool ex = B0.solve(R);
  bool fixedOk = true;
  for (const auto &l : lines) {
    std::stringstream ss(l);
    std::string rule, kind, tok;
    ss >> rule >> kind;
    std::vector<XItem> I;
    while (ss >> tok && tok != ";") {
      XItem x;
      if (!parseItem(tok, x)) { FAIL("%s %d: bad token %s", tag, it, tok.c_str()); return false; }
      I.push_back(x);
    }
    ++checks;
    if (rule == "X0") {
      if (ex) { FAIL("%s %d: X0 (%s) but a perfect packing exists", tag, it, l.c_str()); return false; }
      return true;
    }
    for (const auto &x : I)
      if (!takeItem(R, x)) { FAIL("%s %d: rule item %s not in R (%s)", tag, it, bp::xitemStr(x).c_str(), l.c_str()); return false; }
    if (kind == "merge") {
      XItem m;
      m.w = I[0].w + I[1].w;
      m.types = I[0].types;
      m.types.insert(m.types.end(), I[1].types.begin(), I[1].types.end());
      std::sort(m.types.begin(), m.types.end());
      R.push_back(m);
    } else {
      Brute V;
      V.C = C;
      V.apart = apart;
      fixedOk &= V.validBin(I);
    }
    Brute B;
    B.C = C;
    B.apart = apart;
    const bool ex2 = fixedOk && B.solve(R);
    if (ex2 != ex) { FAIL("%s %d: existence %d -> %d after %s", tag, it, ex ? 1 : 0, ex2 ? 1 : 0, l.c_str()); return false; }
  }
  return true;
}

static std::string itemsLine(const std::vector<XItem> &v) {
  std::map<std::string, long> cnt;
  std::vector<std::string> order;
  for (const auto &it : v) { const std::string k = bp::xitemStr(it); if (!cnt.count(k)) order.push_back(k); ++cnt[k]; }
  std::string s;
  for (const auto &k : order) s += " " + k + "x" + std::to_string(cnt[k]);
  return s;
}
// the log in BranchPrice's format (root block)
static std::string rootLog(const std::vector<XItem> &items, int64_t C, int64_t L, const bp::XredResult &X, const std::string &decision,
                           const std::vector<std::vector<XItem>> &bins, const std::string &verdict) {
  std::string s = "xred 1\ninstance t\nC " + std::to_string(C) + " L " + std::to_string(L) + "\nitems" + itemsLine(items) + "\n";
  for (const auto &l : X.lines) s += l + "\n";
  s += "end " + X.cap + " work " + std::to_string(X.work) + "\nresidual " + std::to_string(X.residual.size()) + itemsLine(X.residual) + "\n";
  s += "decision " + decision + "\n";
  for (const auto &b : bins) {
    s += "bin";
    for (const auto &x : b) s += " " + bp::xitemStr(x);
    s += "\n";
  }
  return s + "verdict " + verdict + "\n";
}
static Instance instOf(const std::vector<int64_t> &ws, int64_t C) {   // types = distinct weights decreasing (= itemsOf's types; aggregate's order)
  std::map<int64_t, int64_t, std::greater<int64_t>> cnt;
  for (int64_t w : ws) ++cnt[w];
  Instance in;
  in.name = "t";
  in.c = C;
  for (const auto &kv : cnt) { in.w.push_back(kv.first); in.d.push_back(kv.second); }
  return in;
}

// ---------------------------------------------------------------- instance families
static std::vector<int64_t> kernel(int64_t s) {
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
// h triplets by the generator rule (Eq. (4)): a in (c/2, 3c/4], b + c' = c - a (b in [r/4, 3r/4]), distinct new weights, c - a not a subset sum of the earlier
// items; returns false when the rule could not be met
static bool addTriplets(std::vector<int64_t> &ws, int64_t c, int h) {
  for (int k = 0; k < h; ++k) {
    bool ok = false;
    for (int tr = 0; tr < 2000 && !ok; ++tr) {
      const int64_t a = uni(c / 2 + 1, 3 * c / 4);
      const int64_t r = c - a;
      if (r < 2) continue;
      const int64_t b = uni(std::max<int64_t>(1, r / 4), std::max<int64_t>(1, r - r / 4)), cc = r - b;   // b, c' in [r/4, 3r/4] (uniform b
      // in [1, r - 1] makes the earlier subset sums dense: at c = 81 000 the rule fails near h = 20)
      if (cc <= 0) continue;
      std::set<int64_t> have(ws.begin(), ws.end());
      if (have.count(a) || have.count(b) || have.count(cc) || b == cc || a == b || a == cc) continue;
      if (subsetSum(ws, r)) continue;
      ws.push_back(a);
      ws.push_back(b);
      ws.push_back(cc);
      ok = true;
    }
    if (!ok) return false;
  }
  return true;
}
static void splitNine(std::vector<int64_t> &ws, int64_t s) {
  for (size_t k = 0; k < ws.size(); ++k)
    if (ws[k] == 9 * s) { ws[k] = 6 * s; ws.push_back(3 * s); return; }
}

// one random σ = 0 multiset (weights) and C
static std::vector<int64_t> randomFamily(int kind, int64_t &C) {
  std::vector<int64_t> ws;
  if (kind == 0) {   // random weights, the last one makes W divisible by C
    C = uni(8, 40);
    const int n = (int) uni(3, 15);
    int64_t s = 0;
    for (int k = 0; k < n - 1; ++k) { ws.push_back(uni(1, C - 1)); s += ws.back(); }
    ws.push_back(C - s % C);
  } else if (kind == 1) {   // a planted perfect packing (bins of 2-4 items)
    C = uni(10, 40);
    const int L = (int) uni(2, 4);
    for (int b = 0; b < L && (int) ws.size() < 13; ++b) {
      const int k = (int) uni(2, 4);
      std::vector<int64_t> cut;
      for (int q = 0; q < k - 1; ++q) cut.push_back(uni(1, C - 1));
      std::sort(cut.begin(), cut.end());
      cut.erase(std::unique(cut.begin(), cut.end()), cut.end());
      int64_t prev = 0;
      for (int64_t v : cut) { ws.push_back(v - prev); prev = v; }
      ws.push_back(C - prev);
    }
  } else {   // the kernel (scaled) + up to two triplets; kind 3: its AI-like split
    const int64_t s = uni(1, 4);
    C = 27 * s;
    ws = kernel(s);
    if (!addTriplets(ws, C, (int) uni(0, 2))) ws = kernel(s);
    if (kind == 3) splitNine(ws, s);
  }
  std::shuffle(ws.begin(), ws.end(), rng);
  return ws;
}

// ---------------------------------------------------------------- rules
static void testRules(int iters) {
  long applied[6] = {0, 0, 0, 0, 0, 0}, verdicts = 0, nodeApplied = 0, corrupt = 0, falseZ = 0, xsRuns = 0, xsInf = 0;
  long long xsNodes = 0;
  long xsBranch = 0, xsMemo = 0, xsBlkTrace = 0;
  long long xsBlk = 0, xsBlk2 = 0;
  for (int it = 0; it < iters; ++it) {
    int64_t C = 0;
    const std::vector<int64_t> ws = randomFamily(it % 4, C);
    int64_t W = 0;
    for (int64_t w : ws) W += w;
    if (W % C) { FAIL("rules %d: W %% C", it); continue; }
    const int64_t L = W / C;
    const std::vector<XItem> items = itemsOf(ws);
    // root mode
    bp::XredOptions xo;
    xo.time = 0;
    const bp::XredResult X = bp::xredRun(items, C, L, xo);
    applied[0] += X.x0; applied[1] += X.x1; applied[2] += X.x2; applied[3] += X.x2q3; applied[4] += X.x3; applied[5] += X.x4;
    falseZ += X.false_zeros;
    if (!replay(X.lines, items, C, {}, "rules-root", it)) continue;
    Brute B;
    B.C = C;
    const bool ex = B.solve(items);
    std::string decision, verdict;
    std::vector<std::vector<XItem>> bins;
    if (X.verdict == "nopacking") { decision = "x0"; verdict = "nopacking"; }
    else if (X.residual.empty()) { decision = "empty"; verdict = "packing"; }
    else {
      const bp::XredDecision D = bp::xredDecide(X.residual, C, L - (int64_t) X.fixed.size(), -1);
      if (D.status == "found") { decision = "dfs found nodes " + std::to_string(D.nodes); verdict = "packing"; bins = D.bins; }
      else if (D.status == "infeasible") { decision = "dfs infeasible nodes " + std::to_string(D.nodes); verdict = "nopacking"; }
      else { FAIL("rules %d: DFS %s", it, D.status.c_str()); continue; }
    }
    ++checks;
    ++verdicts;
    if ((verdict == "packing") != ex) FAIL("rules %d: verdict %s, brute force %d", it, verdict.c_str(), ex ? 1 : 0);
    if (verdict == "packing") {   // the fixed bins + the residual's bins: a perfect packing of the items
      std::vector<XItem> all;
      bool full = true;
      for (const std::vector<std::vector<XItem>> *S : {&X.fixed, (const std::vector<std::vector<XItem>> *) &bins})
        for (const auto &b : *S) {
          int64_t s = 0;
          for (const auto &x : b) { s += x.w; all.push_back(x); }
          full &= s == C;
        }
      std::map<int, long> got, want;
      for (const auto &x : all) for (int t : x.types) ++got[t];
      for (const auto &x : items) ++want[x.types[0]];
      ++checks;
      if (!full || got != want || (int64_t) (X.fixed.size() + bins.size()) != L) FAIL("rules %d: the packing is not a perfect packing of the items", it);
    }
    const Instance in = instOf(ws, C);
    // xsearch on the presolved residual and on the raw items: the verdict = brute force; its log passes xcheck; a corrupted trace fails
    {
      bp::XsearchOptions so;
      so.time = 0;
      // 0: the presolved residual, 1: the raw items, 2: the raw items with X0 only at the nodes (branching forced: blockers + MRV),
      // 3: as 2 without blockers (MRV only)
      for (int raw = 0; raw < 4; ++raw) {
        if (!raw && X.verdict == "nopacking") continue;
        so.all_rules = raw < 2;
        so.blocker = raw != 3;
        const bp::XsearchResult Sx = raw ? bp::xsearch(items, C, L, so) : bp::xsearch(X.residual, C, L - (int64_t) X.fixed.size(), so);
        ++checks;
        ++xsRuns;
        xsNodes += Sx.nodes;
        xsBlk += Sx.blocker_branches;
        xsBlk2 += Sx.blocker2;
        if (Sx.status == "limit" || (Sx.status == "found") != ex) { FAIL("rules %d: xsearch (%s) %s, brute force %d", it, raw ? "raw" : "residual", Sx.status.c_str(), ex ? 1 : 0); continue; }
        bp::XredResult Y;   // raw: a root block with no rules (the residual = the items)
        Y.residual = items;
        const bp::XredResult &Z = raw ? Y : X;
        std::vector<std::vector<XItem>> sb = Sx.bins;
        std::string sl = rootLog(items, C, L, Z, Sx.status == "found" ? "xsearch found nodes " + std::to_string(Sx.nodes) : "xsearch infeasible nodes " + std::to_string(Sx.nodes),
                                 sb, Sx.status == "found" ? "packing" : "nopacking");
        if (Sx.status == "infeasible") {   // the trace goes between the residual line and the decision
          std::string tr;
          for (const auto &l : Sx.trace) tr += l + "\n";
          const size_t q = sl.find("decision ");
          sl.insert(q, tr);
        }
        const bp::XCheckResult SC = bp::xcheckText(sl, in);
        ++checks;
        if (!SC.pass) FAIL("rules %d: xcheck fails an xsearch log: %s\n%s", it, SC.why.c_str(), sl.c_str());
        if (Sx.status == "infeasible") {
          ++xsInf;
          bool br = false, memo = false;
          bool blk = false;
          for (const auto &l : Sx.trace) { br |= l.rfind("sbranch", 0) == 0 || l.rfind("sblock", 0) == 0; memo |= l.find(" memo ") != std::string::npos; blk |= l.rfind("sblock", 0) == 0; }
          xsBlkTrace += blk;
          xsBranch += br;
          xsMemo += memo;
          // corrupt: drop the first child line (a completion left out: the branching is incomplete) / point a memo hit at a node that does
          // not exist. (Dropping a rule line is not a corruption: xcheck re-verifies every step on its own state, so a trace that still
          // verifies is still a proof.)
          {
            std::string bad = sl;
            const size_t q = bad.find("\nchild ", bad.find("xsearch begin"));
            if (q != std::string::npos) {
              bad.erase(q, bad.find('\n', q + 1) - q);
              ++checks;
              if (bp::xcheckText(bad, in).pass) FAIL("rules %d: xcheck passes an xsearch trace with a child left out", it);
              ++corrupt;
            }
          }
          {   // a blocker node with its last merge child left out (with its subtree: everything up to the sfail line)
            std::string bad = sl;
            const size_t q = bad.find("\nchild ", bad.find("\nsblock "));
            if (bad.find("\nsblock ") != std::string::npos) {
              const size_t m = bad.find(" merge ", q);
              const size_t mline = bad.rfind("\nchild ", m);
              const size_t e = bad.find("\nsfail ", mline);
              if (m != std::string::npos && mline != std::string::npos && e != std::string::npos) {
                bad.erase(mline, e - mline);
                ++checks;
                if (bp::xcheckText(bad, in).pass) FAIL("rules %d: xcheck passes a blocker node without a merge child", it);
                ++corrupt;
              }
            }
          }
          {   // a two-item blocker set cut to its first item (pass 1 found no one-item blocker anywhere, so it does not block — or its merge
            // children no longer match): xcheck must reject it
            std::string bad = sl;
            size_t b = bad.find("\nsblock ");
            while (b != std::string::npos) {
              const size_t e = bad.find('\n', b + 1);
              std::stringstream ss(bad.substr(b + 1, e - b - 1));
              std::vector<std::string> t;
              std::string x;
              while (ss >> x) t.push_back(x);
              if (t.size() == 11) {
                t.pop_back();
                std::string nl;
                for (const auto &y : t) nl += (nl.empty() ? "" : " ") + y;
                bad.replace(b + 1, e - b - 1, nl);
                ++checks;
                if (bp::xcheckText(bad, in).pass) FAIL("rules %d: xcheck passes a cut blocker set", it);
                ++corrupt;
                break;
              }
              b = bad.find("\nsblock ", e);
            }
          }
          {
            std::string bad = sl;
            const size_t q = bad.find(" memo ");
            if (q != std::string::npos) {
              bad.replace(q, bad.find('\n', q) - q, " memo 999999999");
              ++checks;
              if (bp::xcheckText(bad, in).pass) FAIL("rules %d: xcheck passes a memo hit on a node that does not exist", it);
              ++corrupt;
            }
          }
        }
      }
    }
    const std::string log = rootLog(items, C, L, X, decision, bins, verdict);
    const bp::XCheckResult XC = bp::xcheckText(log, in);
    ++checks;
    if (!XC.pass) FAIL("rules %d: xcheck fails a good log: %s\n%s", it, XC.why.c_str(), log.c_str());
    // corrupted logs: the verdict flipped; a rule line dropped
    {
      std::string bad = log;
      const size_t p = bad.rfind("verdict ");
      bad = bad.substr(0, p) + (verdict == "packing" ? "verdict nopacking\n" : "verdict packing\n");
      ++checks;
      if (bp::xcheckText(bad, in).pass) FAIL("rules %d: xcheck passes a flipped verdict", it);
      ++corrupt;
    }
    if (!X.lines.empty()) {
      bp::XredResult Y = X;
      Y.lines.erase(Y.lines.begin());
      ++checks;
      if (bp::xcheckText(rootLog(items, C, L, Y, decision, bins, verdict), in).pass) FAIL("rules %d: xcheck passes a log with a rule dropped", it);
      ++corrupt;
    }
    // node mode: random apart rules over the types (and (i, i): no two items of type i), X0 / X3 / X4
    if (it % 2 == 0) {
      // equal weights may carry different types here (type 2 t + tag): classes of one weight are not interchangeable under apart rules
      std::vector<XItem> itemsN = items;
      for (auto &x : itemsN) x.types[0] = 2 * x.types[0] + (int) uni(0, 1);
      std::set<std::pair<int, int>> apart;
      int nt = 0;
      for (const auto &x : itemsN) nt = std::max(nt, x.types[0] + 1);
      const int na = (int) uni(0, std::max(1, nt));
      for (int k = 0; k < na; ++k) {
        const int a = (int) uni(0, nt - 1), b = (int) uni(0, nt - 1);
        apart.insert({std::min(a, b), std::max(a, b)});
      }
      const std::function<bool(const XItem &, const XItem &)> forbid = [&](const XItem &a, const XItem &b) {
        for (int x : a.types) for (int y : b.types) if (apart.count({std::min(x, y), std::max(x, y)})) return true;
        return false;
      };
      bp::XredOptions xn;
      xn.time = 0;
      xn.exchange = false;
      const bp::XredResult N = bp::xredRun(itemsN, C, L, xn, &forbid);
      if (N.x1 + N.x2 + N.x2q3 > 0) FAIL("rules %d: an exchange rule in node mode", it);
      nodeApplied += N.x0 + N.x3 + N.x4;
      if (!replay(N.lines, itemsN, C, apart, "rules-node", it)) continue;
      if (N.x0 + N.x3 + N.x4 > 0) {   // its node block passes xcheck
        std::string s = "xred 1\ninstance t\nroot n/a\nnode 1 C " + std::to_string(C) + " L " + std::to_string(L) + "\nitems" + itemsLine(itemsN) + "\n";
        if (!apart.empty()) {
          s += "apart";
          for (const auto &a : apart) s += " " + std::to_string(a.first) + "-" + std::to_string(a.second);
          s += "\n";
        }
        for (const auto &l : N.lines) s += l + "\n";
        s += N.verdict == "nopacking" ? "endnode prune\n" : "endnode fixed " + std::to_string(N.fixed.size()) + "\n";
        s += "decision none\nverdict open\n";
        const bp::XCheckResult NC = bp::xcheckText(s, in);
        ++checks;
        if (!NC.pass) FAIL("rules %d: xcheck fails a node block: %s\n%s", it, NC.why.c_str(), s.c_str());
      }
    }
  }
  std::printf("rules: %d instances; root rules x0 %ld x1 %ld x2 %ld x2(|Q|=3) %ld x3 %ld x4 %ld; false zeros %ld; verdicts %ld; node-mode rules %ld; "
              "corrupted logs rejected %ld\n", iters, applied[0], applied[1], applied[2], applied[3], applied[4], applied[5], falseZ, verdicts, nodeApplied, corrupt);
  if (applied[2] == 0 || applied[4] + applied[5] == 0) FAIL("rules: X2 or X3 / X4 never applied");
  std::printf("rules: xsearch %ld runs (residual + raw, + raw with X0 only at the nodes with / without blockers), %lld nodes, %lld blocker branchings "
              "(|S| = 2: %lld); %ld infeasible verdicts with their trace checked (%ld with branching, %ld with blocker nodes, %ld with memo hits)\n", xsRuns, xsNodes,
              xsBlk, xsBlk2, xsInf, xsBranch, xsBlkTrace, xsMemo);
  if (xsBlk == 0 || xsBlkTrace == 0) FAIL("rules: no blocker branching / no infeasible tree with a blocker node");
  if (xsBranch == 0) FAIL("rules: no infeasible trace with branching");
  if (xsInf == 0) FAIL("rules: xsearch never proved infeasibility");
}

// ---------------------------------------------------------------- generator (kernel x 3000, h = 60)
static void testGenerator(int runs) {
  long ok = 0;
  for (int r = 0; r < runs; ++r) {
    const int64_t s = 3000, c = 27 * s;
    std::vector<int64_t> ws = kernel(s);
    if (!addTriplets(ws, c, 60)) { FAIL("generator %d: the triplet rule failed", r); continue; }
    for (int ai = 0; ai < 2; ++ai) {
      std::vector<int64_t> v = ws;
      if (ai) splitNine(v, s);
      int64_t W = 0;
      for (int64_t w : v) W += w;
      const std::vector<XItem> items = itemsOf(v);
      bp::XredOptions xo;
      xo.time = 0;
      const bp::XredResult X = bp::xredRun(items, c, W / c, xo);
      std::string verdict = X.verdict;
      std::vector<std::vector<XItem>> bins;
      std::string decision = verdict == "nopacking" ? "x0" : "empty";
      if (verdict == "open") {
        const bp::XredDecision D = bp::xredDecide(X.residual, c, W / c - (int64_t) X.fixed.size(), -1);
        verdict = D.status == "found" ? "packing" : D.status == "infeasible" ? "nopacking" : "open";
        decision = "dfs " + std::string(D.status == "found" ? "found" : "infeasible") + " nodes " + std::to_string(D.nodes);
        bins = D.bins;
      }
      ++checks;
      if (ai == 0) {
        std::vector<int64_t> res, ker = kernel(s);
        for (const auto &x : X.residual) res.push_back(x.w);
        std::sort(res.begin(), res.end());
        std::sort(ker.begin(), ker.end());
        // every triplet peeled: the residual (+ the fixed bins made of kernel items only) is a sub-multiset of the kernel
        std::multiset<int64_t> km(ker.begin(), ker.end());
        bool sub = true;
        for (int64_t w : res) { auto f = km.find(w); if (f == km.end()) sub = false; else km.erase(f); }
        long kernelFixed = 0;
        for (const auto &b : X.fixed) {
          bool kb = true;
          for (const auto &x : b) { auto f = km.find(x.w); if (f == km.end()) kb = false; else km.erase(f); }
          kernelFixed += kb;
        }
        if (verdict != "nopacking") FAIL("generator %d ANI: verdict %s", r, verdict.c_str());
        else if (!sub || !km.empty() || X.x2 + X.x2q3 < 60) FAIL("generator %d ANI: not every triplet peeled (residual %zu, x2 %ld)", r, res.size(), X.x2);
        else ++ok;
        if (r == 0) std::printf("generator ANI: %zu items, x0 %ld x1 %ld x2 %ld x3 %ld x4 %ld, residual %zu (kernel items; %ld kernel bins fixed), %s, %.3f s\n",
                                items.size(), X.x0, X.x1, X.x2, X.x3, X.x4, X.residual.size(), kernelFixed, verdict.c_str(), X.t);
      } else {
        if (verdict != "packing") FAIL("generator %d AI: verdict %s (residual %zu)", r, verdict.c_str(), X.residual.size());
        else ++ok;
        if (r == 0) std::printf("generator AI: %zu items, x1 %ld x2 %ld x3 %ld x4 %ld, residual %zu, %s\n", items.size(), X.x1, X.x2, X.x3, X.x4,
                                X.residual.size(), verdict.c_str());
      }
      {
        bp::XsearchOptions so;
        so.time = 60;
        for (int forced = 0; forced < 2; ++forced) {   // forced: X0 only at the nodes (the blockers and the MRV branching do the work)
          if (forced && !ai && r > 0) continue;   // ANI-like with X0 only: once (informational)
          so.all_rules = !forced;
          const bp::XsearchResult Sx = bp::xsearch(items, c, W / c, so);   // xsearch alone from the raw instance
          ++checks;
          // required: every instance with all rules; the AI-like ones also with X0 only (ANI-like with X0 only: informational — ~2-3.5 thousand
          // nodes, often past the 60 s cap)
          if (Sx.status != (ai ? "found" : "infeasible") && !(forced && !ai && Sx.status == "limit"))
            FAIL("generator %d/%d/%d: xsearch from the raw instance: %s (%lld nodes)", r, ai, forced, Sx.status.c_str(), Sx.nodes);
          if (r == 0) std::printf("generator %s: xsearch from the raw instance%s: %s, %lld nodes, %lld blocker branchings, %lld memo hits, depth %d, %.3f s\n",
                                  ai ? "AI" : "ANI", forced ? " (X0 only at the nodes)" : "", Sx.status.c_str(), Sx.nodes, Sx.blocker_branches, Sx.memo_hits, Sx.max_depth, Sx.t);
          if (Sx.status == "infeasible") {   // its tree passes xcheck
            bp::XredResult Y;
            Y.residual = items;
            std::string sl = rootLog(items, c, W / c, Y, "xsearch infeasible nodes " + std::to_string(Sx.nodes), {}, "nopacking");
            std::string tr;
            for (const auto &l : Sx.trace) tr += l + "\n";
            sl.insert(sl.find("decision "), tr);
            const bp::XCheckResult SC = bp::xcheckText(sl, instOf(v, c));
            ++checks;
            if (!SC.pass) FAIL("generator %d/%d/%d: xcheck fails the tree: %s", r, ai, forced, SC.why.c_str());
          }
        }
      }
      const bp::XCheckResult XC = bp::xcheckText(rootLog(items, c, W / c, X, decision, bins, verdict), instOf(v, c));
      ++checks;
      if (!XC.pass) FAIL("generator %d/%d: xcheck %s", r, ai, XC.why.c_str());
    }
  }
  std::printf("generator: %d ANI-like + %d AI-like (h = 60, c = 81 000): %ld decided as expected\n", runs, runs, ok);
}

// ---------------------------------------------------------------- solve
static void testSolve(int iters) {
  const std::vector<std::vector<std::string>> arms = {
      {"preset=engine"},
      {"preset=engine", "xred=root"},
      {"preset=engine", "xred=root+nodes"},
      {"preset=engine", "xred=root", "xred_kernel=0"},          // the reduced instance by the solver
      {"preset=engine", "xred=root+nodes", "xred_kernel=0"},
      {"preset=engine", "price_k_dive=1"},
      // regression: the residual DFS capped (one node): the residual undecided, the solver on the reduced instance decides
      {"preset=engine", "xred=root", "xsearch=off", "xred_dfs_nodes=1"},
      {"preset=engine", "xred=root+nodes", "xsearch=off", "xred_dfs_nodes=1", "primal=off", "root_restarts=0"},
      // xsearch capped (one node): the residual to the solver on the reduced instance
      {"preset=engine", "xred=root", "xsearch_nodes=1"},
      {"preset=engine", "xred=root+nodes", "xsearch_nodes=1", "primal=off", "root_restarts=0"},
      // the tree forced (no root primal side, no restarts): σ = 0 nodes with node-mode X0 / X3 / X4
      {"preset=engine", "primal=off", "root_restarts=0", "xred=root+nodes", "xred_kernel=0", "xsearch=off"},
      {"preset=engine", "primal=off", "root_restarts=0", "xred=root+nodes", "xred_kernel=0", "xred_work=1", "xsearch=off"},
      {"preset=engine", "xred=off", "price_k_dive=0"}};
  long runs = 0, okc = 0, byXred = 0, bySolver = 0, nodeRuns = 0, nodePrunes = 0, nodeFix = 0, capped = 0, cappedSolver = 0, cappedOk = 0, sCapped = 0, byXs = 0;
  for (int it = 0; it < iters; ++it) {
    int64_t C = 0;
    std::vector<int64_t> ws;
    if (it % 3 == 2) {   // a small generator instance (kernel x s with triplets) or its split
      const int64_t s = uni(2, 6);
      C = 27 * s;
      ws = kernel(s);
      addTriplets(ws, C, (int) uni(2, 6));
      if (it % 2) splitNine(ws, s);
    } else {
      ws = randomFamily(it % 2, C);
    }
    const Instance in = instOf(ws, C);
    int64_t W = 0;
    for (int64_t w : ws) W += w;
    const bp::ExactCoverResult E = bp::exactCover(in.w, in.d, C, W / C, -1, 0);
    std::string ref0;
    int64_t ref = -1;
    for (size_t ai = 0; ai < arms.size(); ++ai) {
      bp::BpOptions o;
      o.time_limit = 60;
      o.threads = 1;
      o.deterministic = true;
      for (const auto &s : arms[ai]) {
        const size_t eq = s.find('=');
        if (!o.set(s.substr(0, eq), s.substr(eq + 1))) { FAIL("solve: option %s", s.c_str()); return; }
      }
      if (std::getenv("TEST23_VERBOSE")) {
        std::fprintf(stderr, "solve %d arm %zu: c %lld types", it, ai, (long long) in.c);
        for (size_t i = 0; i < in.n(); ++i) std::fprintf(stderr, " %lldx%lld", (long long) in.w[i], (long long) in.d[i]);
        std::fprintf(stderr, "\n");
      }
      const bp::BpResult R = bp::solve(in, o);
      ++runs;
      ++checks;
      auto x = [&](const char *k) { auto f = R.x21.find(k); return f == R.x21.end() ? std::string() : f->second; };
      if (R.status != "optimal" || !R.solution_valid) { FAIL("solve %d arm %zu: status %s valid %d", it, ai, R.status.c_str(), R.solution_valid ? 1 : 0); continue; }
      if (ref < 0) { ref = R.ub; ref0 = x("nodes_hash"); }
      bool good = R.ub == ref && (E.status == "found" ? R.ub == W / C : R.ub > W / C);
      if (!good) FAIL("solve %d arm %zu: UB %lld (first %lld, L %lld, exact cover %s)", it, ai, (long long) R.ub, (long long) ref, (long long) (W / C), E.status.c_str());
      if (x("xred_status") == "ran" || x("xcheck") != "-") {
        ++checks;
        if (x("xcheck") != "pass" && x("xcheck") != "-") FAIL("solve %d arm %zu: xcheck %s (%s)", it, ai, x("xcheck").c_str(), x("xcheck_why").c_str());
        if (R.root_cert == "xred") { ++byXred; if (x("xred_decided_by") == "solver") ++bySolver; if (x("xcheck") != "pass") FAIL("solve %d arm %zu: an xred closure without xcheck", it, ai); }
      }
      if (x("xsearch_capped") == "1") {
        ++sCapped;
        ++checks;
        if (x("xred_decided_by") == "xsearch") FAIL("solve %d arm %zu: capped xsearch but decided by it", it, ai);
      }
      if (x("xred_decided_by") == "xsearch") ++byXs;
      if (x("xred_dfs_capped") == "1") {
        ++capped;
        cappedSolver += x("xred_decided_by") == "solver";
        cappedOk += good;
        ++checks;
        if (x("xred_decided_by") == "dfs") FAIL("solve %d arm %zu: capped DFS but decided by dfs", it, ai);
      }
      nodeRuns += std::atol(x("xred_node_runs").c_str());
      nodePrunes += std::atol(x("xred_node_prunes").c_str());
      nodeFix += std::atol(x("xred_node_fix_nodes").c_str());
      if (arms[ai].size() == 3 && arms[ai][1] == "xred=off") {   // xred = off reproduces engine
        ++checks;
        if (x("nodes_hash") != ref0) FAIL("solve %d: xred=off nodes_hash %s vs engine %s", it, x("nodes_hash").c_str(), ref0.c_str());
      }
      okc += good;
    }
  }
  std::printf("solve: %ld runs (%zu arms), %ld optimal and correct; xred closures %ld (by the solver on the reduced instance %ld); node-mode runs %ld "
              "(prunes %ld, nodes with fixings %ld)\n", runs, arms.size(), okc, byXred, bySolver, nodeRuns, nodePrunes, nodeFix);
  if (bySolver == 0) FAIL("solve: the reduced-instance path never closed a run");
  if (nodeRuns == 0) FAIL("solve: node mode never ran");
  std::printf("solve: DFS capped %ld runs (closed by the solver on the reduced instance %ld, correct %ld)\n", capped, cappedSolver, cappedOk);
  if (capped == 0 || cappedSolver == 0) FAIL("solve: the DFS cap never fired / never handed the residual to the solver");
  std::printf("solve: closed by xsearch %ld runs; xsearch capped %ld runs\n", byXs, sCapped);
  if (byXs == 0 || sCapped == 0) FAIL("solve: xsearch never closed a run / its cap never fired");
}

// regression: with xred_only, a σ < 0 root (UB0 = ceil(W / M1)) ends optimal by bound (Theorem 6), not "xred-n/a"
static void testXonly() {
  long n = 0, sneg = 0;
  for (int it = 0; it < 200; ++it) {
    int64_t C = 0;
    const std::vector<int64_t> ws = randomFamily(it % 2, C);
    Instance in = instOf(ws, C);
    in.c = C + uni(0, 3);   // also W != L c
    bp::BpOptions o;
    o.time_limit = 30;
    o.deterministic = true;
    for (const char *kv : {"preset=engine", "xred=root", "xred_only=on"}) {
      const std::string s = kv;
      const size_t eq = s.find('=');
      o.set(s.substr(0, eq), s.substr(eq + 1));
    }
    const bp::BpResult R = bp::solve(in, o);
    auto x = [&](const char *k) { auto f = R.x21.find(k); return f == R.x21.end() ? std::string() : f->second; };
    ++n;
    ++checks;
    if (x("th_t64a_viol") != "" && x("th_t64a_viol") != "0") FAIL("xonly %d: Theorem 6 check fails (status %s)", it, R.status.c_str());
    if (!x("sigma0").empty() && std::atoll(x("sigma0").c_str()) < 0) {
      ++sneg;
      if (R.status != "optimal") FAIL("xonly %d: σ0 < 0, status %s", it, R.status.c_str());
    }
  }
  std::printf("xonly: %ld runs, %ld with σ0 < 0 (all optimal by bound)\n", n, sneg);
  if (sneg == 0) FAIL("xonly: no σ0 < 0 instance");
}

// regression: xsearch's stack use must not grow with the number of distinct weights per search level. A deep search
// (the AI-like generator instance, ~190 distinct weights, X0 only at the nodes: one level per bin) on a thread with a 1 MB stack
struct DeepArg { std::vector<XItem> items; int64_t c = 0, L = 0; bp::XsearchResult R; };
static void *deepRun(void *p) {
  DeepArg *A = static_cast<DeepArg *>(p);
  bp::XsearchOptions so;
  so.time = 60;
  so.all_rules = false;
  A->R = bp::xsearch(A->items, A->c, A->L, so);
  return nullptr;
}
static void testDeep() {
  const int64_t s = 3000, c = 27 * s;
  std::vector<int64_t> ws = kernel(s);
  if (!addTriplets(ws, c, 60)) { FAIL("deep: generator"); return; }
  splitNine(ws, s);
  int64_t W = 0;
  for (int64_t w : ws) W += w;
  DeepArg A;
  A.items = itemsOf(ws);
  A.c = c;
  A.L = W / c;
  pthread_attr_t at;
  pthread_attr_init(&at);
  pthread_attr_setstacksize(&at, 1 << 20);
  pthread_t th;
  if (pthread_create(&th, &at, deepRun, &A) != 0) { FAIL("deep: thread"); return; }
  pthread_join(th, nullptr);
  ++checks;
  if (A.R.status != "found") FAIL("deep: xsearch %s (%lld nodes)", A.R.status.c_str(), A.R.nodes);
  std::printf("deep: %zu items, xsearch with X0 only at the nodes on a 1 MB stack: %s, %lld nodes, depth %d, %.2f s\n", A.items.size(), A.R.status.c_str(),
              A.R.nodes, A.R.max_depth, A.R.t);
  if (A.R.max_depth < 40) FAIL("deep: the search is not deep (%d)", A.R.max_depth);
}

// regression: the floating counts drifted by cancellation (801_40000_DI_12: the first descent ended at a fewest-completions
// branching on a count of about -8.6e8). With legacy_counts the descent reproduces a negative count; with the fix (clamp + refresh at
// every such branching and every 64 nodes) the count used equals a fresh recomputation from the residual and is >= 0
static void testNegCount() {
  Instance in;
  std::string err;
  if (!readCsp(std::string(LBP_BENCH_DIR) + "/BPP_Benchmarks/ANI_AI_CSP/AI/801_40000_DI_12.txt", in, &err)) { FAIL("negcount: %s", err.c_str()); return; }
  std::vector<XItem> items;
  int64_t W = 0;
  for (size_t i = 0; i < in.n(); ++i)
    for (int64_t k = 0; k < in.d[i]; ++k) { XItem x; x.w = in.w[i]; x.types = {(int32_t) i}; items.push_back(x); W += in.w[i]; }
  const int64_t C = in.c, L = W / C;
  bp::XredOptions xo;
  xo.time = 60;
  const bp::XredResult X = bp::xredRun(items, C, L, xo);
  for (int fixed = 0; fixed < 2; ++fixed) {
    bp::XsearchOptions so;
    so.time = 20;   // the descent ends within seconds; the rest of the search is not needed
    so.diag = true;
    so.legacy_counts = !fixed;
    const bp::XsearchResult S = bp::xsearch(X.residual, C, L - (int64_t) X.fixed.size(), so);
    double minc = 1e300;
    for (const auto &p : S.d_res_large_counts) minc = std::min(minc, p.second);
    std::printf("negcount %s: residual %zu, descent depth %d, end %s (%s), count used %.4g, recomputed %.4g, smallest large-item count at the end %.4g, refreshes %lld\n",
                fixed ? "fixed " : "legacy", X.residual.size(), S.d_depth, S.d_end.c_str(), S.d_detail.c_str(), S.d_mrv_used, S.d_mrv_fresh, minc, S.nf_refreshes);
    ++checks;
    if (!fixed && !(S.d_end == "mrv" && S.d_mrv_used < 0)) FAIL("negcount legacy: the negative count is not reproduced (end %s, used %.4g)", S.d_end.c_str(), S.d_mrv_used);
    if (fixed) {
      if (S.d_end == "mrv" && (S.d_mrv_used != S.d_mrv_fresh || S.d_mrv_used < 0)) FAIL("negcount fixed: used %.6g != recomputed %.6g", S.d_mrv_used, S.d_mrv_fresh);
      if (minc < 0) FAIL("negcount fixed: a negative count at the descent end (%.4g)", minc);
    }
  }
}

// regression: the post-solve theorem pass of such a run
// must not see the reduced instance's root LP (its columns are over the reduced types). 402_10000_DI_32
static void testReducedPost() {
  Instance in;
  std::string err;
  if (!readCsp(std::string(LBP_BENCH_DIR) + "/BPP_Benchmarks/ANI_AI_CSP/AI/402_10000_DI_32.txt", in, &err)) { FAIL("reducedpost: %s", err.c_str()); return; }
  bp::BpOptions o;
  o.time_limit = 600;
  o.deterministic = true;
  for (const char *kv : {"preset=engine", "xred=root"}) { const std::string s = kv; const size_t eq = s.find('='); o.set(s.substr(0, eq), s.substr(eq + 1)); }
  bp::BpResult R = bp::solve(in, o);
  auto x = [&](const char *k) { auto f = R.x21.find(k); return f == R.x21.end() ? std::string() : f->second; };
  bool dims = true;
  for (const auto &a : R.root_support) dims &= a.size() == in.n();
  dims &= R.pi_star.empty() || R.pi_star.size() == in.n();
  bp::theoremPass(in, R, 30);
  std::printf("reducedpost: status %s, UB %lld, closed by %s, root data over the original types %d, p69 checks %s violations %s, thm_status %s\n", R.status.c_str(),
              (long long) R.ub, R.root_closed_by.c_str(), dims ? 1 : 0, x("th_p69_chk").c_str(), x("th_p69_viol").c_str(), x("thm_status").c_str());
  ++checks;
  if (R.root_closed_by == "xred-solver" && !dims) FAIL("reducedpost: the reduced instance's root data in the result");
  if (x("th_p69_viol") != "" && x("th_p69_viol") != "0") FAIL("reducedpost: violated after a reduced-instance closure");
  if (R.root_closed_by != "xred-solver") std::printf("reducedpost: note: not closed by xred-solver here (%s)\n", R.root_closed_by.c_str());
}

// tools-after-portfolio: xsearch in two slices. (a) the slices sum to xsearch_s (0.5 + 16.388 = 16.888); (b) the late slice RESTARTS the
// search deterministically: a search capped after K nodes is a prefix of the same search capped after 2K nodes (same residual, same
// order; the time caps of the solver only cut it at another point); (c) with the root's primal side off (the root phase ends open at
// σ = 0), the late slice decides AI instances that slice 0 does not, every run correct and xcheck passing
static void testSlices() {
  // 201_2500_DI_7 / DI_22: rules at the root (the late slice through the reduced instance's callback); Falkenauer_t249_09: nothing reduced (the
  // late slice in the solver itself); 201_2500_DI_14: decided within slice 0
  const std::pair<const char *, const char *> cases[] = {{"ANI_AI_CSP/AI/", "201_2500_DI_7"}, {"ANI_AI_CSP/AI/", "201_2500_DI_22"},
                                                         {"Falkenauer_CSP/Falkenauer_T/", "Falkenauer_t249_09"}, {"ANI_AI_CSP/AI/", "201_2500_DI_14"}};
  long lateFound = 0;
  for (const auto &cs : cases) {
    const char *nm = cs.second;
    Instance in;
    std::string err;
    if (!readCsp(std::string(LBP_BENCH_DIR) + "/BPP_Benchmarks/" + cs.first + nm + ".txt", in, &err)) { FAIL("slices: %s", err.c_str()); continue; }
    // (b) deterministic restart on the presolved residual
    std::vector<XItem> items;
    int64_t W = 0;
    for (size_t i = 0; i < in.n(); ++i)
      for (int64_t k = 0; k < in.d[i]; ++k) { XItem x; x.w = in.w[i]; x.types = {(int32_t) i}; items.push_back(x); W += in.w[i]; }
    bp::XredOptions xo;
    xo.time = 0;
    const bp::XredResult X = bp::xredRun(items, in.c, W / in.c, xo);
    bp::XsearchOptions a, b;
    a.time = b.time = 0;
    a.keep_trace = b.keep_trace = true;
    a.nodes = 300;
    b.nodes = 600;
    const bp::XsearchResult A = bp::xsearch(X.residual, in.c, W / in.c - (int64_t) X.fixed.size(), a);
    const bp::XsearchResult B = bp::xsearch(X.residual, in.c, W / in.c - (int64_t) X.fixed.size(), b);
    size_t pre = 0;
    while (pre < A.trace.size() && pre < B.trace.size() && A.trace[pre] == B.trace[pre]) ++pre;
    ++checks;
    // A ends with its last node's lines (a node cap fires at the next node entry): its whole trace must be B's prefix
    if (A.status == "limit" && pre != A.trace.size()) FAIL("slices %s: the 300-node search is not a prefix of the 600-node search (%zu of %zu lines)", nm, pre, A.trace.size());
    // (a) + (c): the solver with tools-after-portfolio, the root's primal side off
    bp::BpOptions o;
    o.time_limit = 120;
    o.deterministic = true;
    for (const char *kv : {"preset=tools-after-portfolio", "primal=off", "root_restarts=0"}) { const std::string s = kv; const size_t eq = s.find('='); if (!o.set(s.substr(0, eq), s.substr(eq + 1))) FAIL("slices: option %s", kv); }
    const bp::BpResult R = bp::solve(in, o);
    auto x = [&](const char *k) { auto f = R.x21.find(k); return f == R.x21.end() ? std::string() : f->second; };
    const double s0 = std::atof(x("xsearch_slice0_budget").c_str()), sl = std::atof(x("xsearch_late_budget").c_str());
    std::printf("slices %s: restart prefix %zu / %zu lines (%s, %lld nodes) | tools-after-portfolio: %s UB %lld (opt %lld) closed by %s; slice 0 %.3f s + late %.3f s = %.3f; "
                "slice 0 capped %s, late %s (%s nodes, %s s); xcheck %s\n", nm, pre, A.trace.size(), A.status.c_str(), A.nodes, R.status.c_str(), (long long) R.ub,
                (long long) in.opt, R.root_closed_by.c_str(), s0, sl, s0 + sl, x("xsearch_capped").c_str(), x("xsearch_late_status").c_str(),
                x("xsearch_late_nodes").c_str(), x("xsearch_late_s").c_str(), x("xcheck").c_str());
    checks += 3;
    if (std::fabs(s0 + sl - 16.888) > 1e-9 || std::fabs(s0 - 0.5) > 1e-9) FAIL("slices %s: budgets %.6f + %.6f != 16.888", nm, s0, sl);
    if (R.status != "optimal" || R.ub != W / in.c) FAIL("slices %s: %s UB %lld, the optimum is %lld", nm, R.status.c_str(), (long long) R.ub, (long long) (W / in.c));
    if (x("xcheck") != "pass") FAIL("slices %s: xcheck %s (%s)", nm, x("xcheck").c_str(), x("xcheck_why").c_str());
    lateFound += x("xsearch_late_status") == "found";
  }
  ++checks;
  if (lateFound < 3) FAIL("slices: the late slice decided %ld of the 3 cases meant for it", lateFound);
}

int main(int argc, char **argv) {
  const double scale = argc > 1 ? std::atof(argv[1]) : 1.0;
  const char *only = std::getenv("TEST23_ONLY");
  auto run = [&](const char *name) { return !only || std::string(only) == name; };
  const auto t0 = std::chrono::steady_clock::now();
  if (run("rules")) testRules(std::max(40, (int) (10000 * scale)));
  if (run("generator")) testGenerator(std::max(2, (int) (10 * scale)));
  if (run("xonly")) testXonly();
  if (run("deep")) testDeep();
  if (run("negcount")) testNegCount();
  if (run("reducedpost")) testReducedPost();
  if (run("slices")) testSlices();
  if (run("solve")) testSolve(std::max(6, (int) (200 * scale)));
  std::printf("test_reductions: %ld checks, %ld failures, %.1f s\n", checks, fails,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return fails ? 1 : 0;
}
