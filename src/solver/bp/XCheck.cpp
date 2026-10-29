// XCheck.cpp — see XCheck.h. Independent of Xred.cpp: its own parser, multiset, DP and DFS.
#include "lbp/XCheck.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <vector>

namespace lbp::bp {
namespace {

double nowSec() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct It {
  int64_t w = 0;
  std::vector<int> types;
};

bool parseItem(const std::string &tok, It &it, long *mult = nullptr) {
  // "w:t1.t2" or "w:t1.t2xM"
  const size_t c = tok.find(':');
  if (c == std::string::npos || c == 0) return false;
  char *e = nullptr;
  it.w = std::strtoll(tok.c_str(), &e, 10);
  if (e != tok.c_str() + c || it.w <= 0) return false;
  std::string rest = tok.substr(c + 1);
  long m = 1;
  const size_t x = rest.find('x');
  if (x != std::string::npos) {
    m = std::strtol(rest.c_str() + x + 1, &e, 10);
    if (*e || m <= 0) return false;
    rest = rest.substr(0, x);
  }
  if (!mult && x != std::string::npos) return false;
  if (mult) *mult = m;
  it.types.clear();
  std::stringstream ss(rest);
  std::string t;
  while (std::getline(ss, t, '.')) {
    if (t.empty()) return false;
    it.types.push_back(std::atoi(t.c_str()));
  }
  if (it.types.empty()) return false;
  std::sort(it.types.begin(), it.types.end());
  return true;
}
std::string keyOf(const It &it) {
  std::string s = std::to_string(it.w) + ":";
  for (size_t k = 0; k < it.types.size(); ++k) s += (k ? "." : "") + std::to_string(it.types[k]);
  return s;
}

struct State {
  int64_t C = 0, L = 0;
  std::map<std::string, std::pair<It, long>> M;   // key -> (item, copies)
  std::set<std::pair<int, int>> apart;            // node blocks
  long fixedBins = 0;
  long dps = 0;

  bool forbid(const It &a, const It &b) const {
    if (apart.empty()) return false;
    for (int x : a.types)
      for (int y : b.types)
        if (apart.count({std::min(x, y), std::max(x, y)})) return true;
    return false;
  }
  bool take(const It &it, std::string &why) {
    auto f = M.find(keyOf(it));
    if (f == M.end() || f->second.second <= 0) { why = "item " + keyOf(it) + " not in R"; return false; }
    if (--f->second.second == 0) M.erase(f);
    return true;
  }
  void put(const It &it) {
    auto &e = M[keyOf(it)];
    e.first = it;
    ++e.second;
  }
  int64_t total() const {
    int64_t s = 0;
    for (const auto &kv : M) s += kv.second.first.w * kv.second.second;
    return s;
  }
  // is C - w_A a subset sum of R \ {A} \ F(A), with at most lim[w] items of weight w (lim absent: no limit) and none of the class
  // noKey? (A still in M)
  bool completes(const It &A, const std::map<int64_t, long> &lim, const std::string &noKey = "") {
    ++dps;
    const int64_t s = C - A.w;
    if (s == 0) return true;
    if (s < 0) return false;
    std::vector<int64_t> items;
    std::map<int64_t, long> used;
    bool aSkipped = false;
    const std::string ka = keyOf(A);
    for (const auto &kv : M) {
      long m = kv.second.second;
      if (!aSkipped && kv.first == ka) { --m; aSkipped = true; }
      if (m <= 0 || forbid(A, kv.second.first) || kv.first == noKey) continue;
      const int64_t w = kv.second.first.w;
      if (w > s) continue;
      auto l = lim.find(w);
      if (l != lim.end()) {
        const long room = l->second - used[w];
        m = std::min<long>(m, std::max<long>(0, room));
        used[w] += m;
      }
      for (long r = 0; r < m; ++r) items.push_back(w);
    }
    const size_t words = static_cast<size_t>(s / 64) + 1;
    std::vector<uint64_t> b(words, 0);
    b[0] = 1;
    for (int64_t w : items) {   // one shift per item
      const size_t q0 = static_cast<size_t>(w / 64), r0 = static_cast<size_t>(w % 64);
      for (size_t q = words; q-- > q0;) {
        uint64_t v = b[q - q0] << r0;
        if (r0 && q > q0) v |= b[q - q0 - 1] >> (64 - r0);
        b[q] |= v;
      }
      if ((b[static_cast<size_t>(s / 64)] >> (s % 64)) & 1) return true;
    }
    return (b[static_cast<size_t>(s / 64)] >> (s % 64)) & 1;
  }
};

// brute-force DFS: can the multiset (weight -> count) be split into full bins of load C? (memo of failed states)
struct Brute {
  int64_t C;
  long long nodes = 0, cap;
  bool capped = false;
  std::set<std::vector<int64_t>> failed;
  std::vector<int64_t> w;   // distinct weights, decreasing
  bool fill(std::vector<int64_t> &cnt, size_t j, int64_t need) {
    if (need == 0) return solve(cnt);
    if (++nodes > cap) { capped = true; return false; }
    for (size_t k = j; k < w.size(); ++k) {
      if (cnt[k] == 0 || w[k] > need) continue;
      --cnt[k];
      const bool ok = fill(cnt, k, need - w[k]);
      ++cnt[k];
      if (ok) return true;
      if (capped) return false;
    }
    return false;
  }
  bool solve(std::vector<int64_t> &cnt) {
    size_t a = 0;
    while (a < cnt.size() && cnt[a] == 0) ++a;
    if (a == cnt.size()) return true;
    if (failed.count(cnt)) return false;
    --cnt[a];
    const bool ok = fill(cnt, a, C - w[a]);
    ++cnt[a];
    if (!ok && !capped) failed.insert(cnt);
    return ok;
  }
};

std::vector<std::string> toks(const std::string &l) {
  std::vector<std::string> t;
  std::stringstream ss(l);
  std::string x;
  while (ss >> x) t.push_back(x);
  return t;
}

// the items of a rule line before ';' (from token index k)
bool ruleItems(const std::vector<std::string> &t, size_t k, std::vector<It> &out) {
  out.clear();
  for (; k < t.size() && t[k] != ";"; ++k) {
    It it;
    if (!parseItem(t[k], it)) return false;
    out.push_back(it);
  }
  return !out.empty();
}

// one rule applied to S (X0 returns 2 = a dead item proven)
int applyRule(State &S, const std::vector<std::string> &t, bool node, std::string &why) {
  const std::string &r = t[0];
  std::vector<It> I;
  if (t.size() < 3) { why = "short rule"; return 0; }
  const std::string &kind = t[1];
  if (!ruleItems(t, 2, I)) { why = "bad items"; return 0; }
  int64_t sum = 0;
  for (const auto &x : I) sum += x.w;
  const It A = I[0];
  // all the rule's items must be present (copies counted)
  {
    std::map<std::string, long> need;
    for (const auto &x : I) ++need[keyOf(x)];
    for (const auto &kv : need) {
      auto f = S.M.find(kv.first);
      if (f == S.M.end() || f->second.second < kv.second) { why = r + ": item " + kv.first + " not in R"; return 0; }
    }
  }
  if (r == "X1") {
    if (node) { why = "X1 in a node block"; return 0; }
    if (kind != "bin" || I.size() > 2 || sum != S.C) { why = "X1 not a full pair"; return 0; }
  } else if (r == "X2") {
    if (node) { why = "X2 in a node block"; return 0; }
    if (kind != "bin" || I.size() < 3 || I.size() > 4 || sum != S.C) { why = "X2 not full / |Q| not 2-3"; return 0; }
    for (size_t x = 1; x < I.size(); ++x)
      for (size_t y = x + 1; y < I.size(); ++y) {
        State T = S;   // R \ {x, y}
        std::string w2;
        T.take(I[x], w2);
        T.take(I[y], w2);
        if (T.completes(A, {})) { S.dps += T.dps; why = "X2: a completion of " + keyOf(A) + " avoids " + keyOf(I[x]) + ", " + keyOf(I[y]); return 0; }
        S.dps += T.dps;
      }
  } else if (r == "X3") {
    if (I.size() != 2) { why = "X3 needs a, x"; return 0; }
    if (S.forbid(A, I[1])) { why = "X3 partner forbidden"; return 0; }
    if (kind == "bin" && sum != S.C) { why = "X3 bin not full"; return 0; }
    if (kind == "merge" && sum >= S.C) { why = "X3 merge reaches C"; return 0; }
    if (!S.completes(A, {})) { why = "X3: " + keyOf(A) + " has no completion (should be X0)"; return 0; }
    // root: no completion avoids every item of weight w_X; node block: none avoids the class of X (equal weights of other types differ)
    if (node ? S.completes(A, {}, keyOf(I[1])) : S.completes(A, {{I[1].w, 0}})) { why = "X3: a completion of " + keyOf(A) + " avoids " + keyOf(I[1]); return 0; }
  } else if (r == "X4") {
    if (kind != "bin" || sum != S.C) { why = "X4 not full"; return 0; }
    std::map<int64_t, long> k;
    for (size_t x = 1; x < I.size(); ++x) {
      if (S.forbid(A, I[x])) { why = "X4 S item forbidden"; return 0; }
      ++k[I[x].w];
    }
    for (const auto &kv : k)
      if (S.completes(A, {{kv.first, kv.second - 1}})) { why = "X4: completion with fewer copies of " + std::to_string(kv.first); return 0; }
    if (node) {   // every weight of S: its allowed items (A excluded) in one class, the class of S's item
      for (size_t x = 1; x < I.size(); ++x)
        for (const auto &kv : S.M) {
          const It &b = kv.second.first;
          const long m = kv.second.second - (kv.first == keyOf(A) ? 1 : 0);
          if (b.w != I[x].w || m <= 0 || S.forbid(A, b)) continue;
          if (kv.first != keyOf(I[x])) { why = "X4 node: weight " + std::to_string(b.w) + " in two classes"; return 0; }
        }
    }
  } else if (r == "X0") {
    if (kind != "a" || I.size() != 1) { why = "X0 form"; return 0; }
    if (S.completes(A, {})) { why = "X0: " + keyOf(A) + " has a completion"; return 0; }
    return 2;
  } else {
    why = "unknown rule " + r;
    return 0;
  }
  std::string w2;
  for (const auto &x : I) S.take(x, w2);
  if (r == "X3" && kind == "merge") {
    It m;
    m.w = A.w + I[1].w;
    m.types = A.types;
    m.types.insert(m.types.end(), I[1].types.begin(), I[1].types.end());
    std::sort(m.types.begin(), m.types.end());
    S.put(m);
  } else {
    ++S.fixedBins;
  }
  return 1;
}

// ---- the xsearch trace (an "xsearch infeasible" verdict): every node's rules, every branching's completions, every memo hit
std::string canon(const State &S) {   // the weight multiset (existence of a perfect packing depends on it only)
  std::vector<int64_t> w;
  for (const auto &kv : S.M) for (long r = 0; r < kv.second.second; ++r) w.push_back(kv.second.first.w);
  std::sort(w.begin(), w.end());
  std::string s;
  for (int64_t x : w) s += std::to_string(x) + ",";
  return s;
}
// every weight multiset of S \ {A} summing to C - w_A (independent enumeration)
void completions(const State &S, const It &A, std::set<std::vector<int64_t>> &out, long long cap, bool &capped) {
  std::map<int64_t, long, std::greater<int64_t>> byW;
  bool skipped = false;
  for (const auto &kv : S.M) {
    long m = kv.second.second;
    if (!skipped && kv.first == keyOf(A)) { --m; skipped = true; }
    if (m > 0) byW[kv.second.first.w] += m;
  }
  std::vector<int64_t> w, c, suf;
  for (const auto &kv : byW) { w.push_back(kv.first); c.push_back(kv.second); }
  suf.assign(w.size() + 1, 0);
  for (size_t j = w.size(); j-- > 0;) suf[j] = suf[j + 1] + w[j] * c[j];
  std::vector<int64_t> cur;
  std::function<void(size_t, int64_t)> rec = [&](size_t j, int64_t rem) {
    if (capped) return;
    if (rem == 0) { out.insert(cur); if (static_cast<long long>(out.size()) > cap) capped = true; return; }
    if (j == w.size() || suf[j] < rem) return;
    for (int64_t k = std::min<int64_t>(c[j], rem / w[j]); k >= 0; --k) {
      for (int64_t r = 0; r < k; ++r) cur.push_back(w[j]);
      rec(j + 1, rem - k * w[j]);
      for (int64_t r = 0; r < k; ++r) cur.pop_back();
    }
  };
  rec(0, S.C - A.w);
}
struct TraceCheck {
  std::vector<std::vector<std::string>> L;
  size_t p = 0;
  std::map<std::string, std::string> failedCanon;   // node id -> canon
  long nodes = 0, dps = 0, blocks = 0;
  // "sblock ID a A x X y Y S s1 [s2]": {A, X, Y} full, the items present (copies counted), A has no completion in R \ {A, X, Y} \ S (exact DP);
  // children: "apart" ({A, X, Y} fixed) and one "merge A s" per s in S, each subtree failed — the cases cover every perfect packing (A's
  // bin avoids S: Lemma R1's exchange gives one with {A, X, Y}; else it holds some s)
  bool vblock(const State &S, const std::vector<std::string> &t, const std::string &id, const std::string &cn, std::string &why) {
    ++blocks;
    It A, Xi, Yi;
    std::vector<It> Sb;
    if (t.size() < 10 || t[2] != "a" || t[4] != "x" || t[6] != "y" || t[8] != "S" || !parseItem(t[3], A) || !parseItem(t[5], Xi) || !parseItem(t[7], Yi)) {
      why = "trace node " + id + ": bad sblock"; return false;
    }
    for (size_t k = 9; k < t.size(); ++k) { It s; if (!parseItem(t[k], s)) { why = "trace: bad blocker item"; return false; } Sb.push_back(s); }
    if (Sb.empty() || Sb.size() > 2) { why = "trace node " + id + ": |S| not 1-2"; return false; }
    if (A.w + Xi.w + Yi.w != S.C) { why = "trace node " + id + ": {a, x, y} not full"; return false; }
    State T = S;   // R \ {X, Y} \ S (A stays: completes() skips one copy of it); taking A too checks it is present
    {
      std::string w;
      State P = S;
      if (!P.take(A, w)) { why = "trace node " + id + ": " + w; return false; }
      if (!T.take(Xi, w) || !P.take(Xi, w) || !T.take(Yi, w) || !P.take(Yi, w)) { why = "trace node " + id + ": " + w; return false; }
      for (const auto &s : Sb) if (!T.take(s, w) || !P.take(s, w)) { why = "trace node " + id + ": blocker " + w; return false; }
    }
    if (T.completes(A, {})) { dps += T.dps; why = "trace node " + id + ": the blocker set leaves a completion of " + keyOf(A); return false; }
    dps += T.dps;
    // children: apart, then the merges in the order of S
    {
      if (p >= L.size() || L[p][0] != "child" || L[p].size() < 7 || L[p][1] != id || L[p][2] != "apart" || L[p][3] != "bin") {
        why = "trace node " + id + ": apart child expected"; return false;
      }
      std::vector<It> I;
      if (!ruleItems(L[p], 4, I) || I.size() != 3 || keyOf(I[0]) != keyOf(A) || keyOf(I[1]) != keyOf(Xi) || keyOf(I[2]) != keyOf(Yi)) {
        why = "trace node " + id + ": apart child is not {a, x, y}"; return false;
      }
      ++p;
      State S2 = S;
      std::string w;
      for (const auto &x : I) S2.take(x, w);
      ++S2.fixedBins;
      if (!vnode(S2, why)) return false;
    }
    for (const auto &s : Sb) {
      if (p >= L.size() || L[p][0] != "child" || L[p].size() < 5 || L[p][1] != id || L[p][2] != "merge") { why = "trace node " + id + ": merge child expected"; return false; }
      It a2, s2;
      if (!parseItem(L[p][3], a2) || !parseItem(L[p][4], s2) || keyOf(a2) != keyOf(A) || keyOf(s2) != keyOf(s)) { why = "trace node " + id + ": merge child not (a, s)"; return false; }
      ++p;
      State S2 = S;
      std::string w;
      S2.take(A, w);
      if (!S2.take(s, w)) { why = "trace node " + id + ": " + w; return false; }
      It m;
      m.w = A.w + s.w;
      m.types = A.types;
      m.types.insert(m.types.end(), s.types.begin(), s.types.end());
      std::sort(m.types.begin(), m.types.end());
      S2.put(m);
      if (!vnode(S2, why)) return false;
    }
    if (p >= L.size() || L[p][0] != "sfail" || L[p].size() < 3 || L[p][1] != id || L[p][2] != "blocker") { why = "trace node " + id + ": sfail blocker expected"; return false; }
    ++p;
    failedCanon[id] = cn;
    return true;
  }
  bool vnode(State S, std::string &why) {   // true: the node is proven to have no perfect packing
    if (p >= L.size() || L[p][0] != "snode" || L[p].size() < 2) { why = "trace: snode expected"; return false; }
    const std::string id = L[p++][1];
    ++nodes;
    while (p < L.size() && L[p][0].size() == 2 && L[p][0][0] == 'X') {
      std::string w;
      const int r = applyRule(S, L[p], false, w);
      dps += S.dps;
      S.dps = 0;
      if (r == 0) { why = "trace node " + id + ": " + w; return false; }
      ++p;
      if (r == 2) {
        if (p >= L.size() || L[p][0] != "sfail" || L[p].size() < 3 || L[p][1] != id || L[p][2] != "x0") { why = "trace node " + id + ": sfail x0 expected"; return false; }
        ++p;
        failedCanon[id] = canon(S);
        return true;
      }
    }
    if (S.M.empty()) { why = "trace node " + id + ": an empty residual marked failed"; return false; }
    const std::string cn = canon(S);
    if (p >= L.size()) { why = "trace node " + id + ": truncated"; return false; }
    const auto &t = L[p++];
    if (t[0] == "sfail" && t.size() >= 4 && t[1] == id && t[2] == "memo") {
      auto f = failedCanon.find(t[3]);
      if (f == failedCanon.end() || f->second != cn) { why = "trace node " + id + ": memo hit on " + t[3] + " with another multiset"; return false; }
      failedCanon[id] = cn;
      return true;
    }
    if (t[0] == "sblock") return vblock(S, t, id, cn, why);
    if (!(t[0] == "sbranch" && t.size() >= 4 && t[1] == id && t[2] == "a")) { why = "trace node " + id + ": sbranch expected"; return false; }
    It A;
    if (!parseItem(t[3], A)) { why = "trace: bad anchor"; return false; }
    if (!S.M.count(keyOf(A))) { why = "trace node " + id + ": anchor not in R"; return false; }
    std::set<std::vector<int64_t>> E, seen;
    bool capped = false;
    completions(S, A, E, 10000000, capped);
    if (capped) { why = "trace node " + id + ": too many completions to check"; return false; }
    while (p < L.size() && L[p][0] == "child") {
      const auto &c = L[p];
      if (c.size() < 4 || c[1] != id || c[2] != "bin") { why = "trace: bad child line"; return false; }
      std::vector<It> I;
      if (!ruleItems(c, 3, I) || keyOf(I[0]) != keyOf(A)) { why = "trace node " + id + ": child bin without the anchor"; return false; }
      std::vector<int64_t> ws;
      for (size_t k = 1; k < I.size(); ++k) ws.push_back(I[k].w);
      std::sort(ws.begin(), ws.end(), std::greater<int64_t>());
      if (!E.count(ws) || !seen.insert(ws).second) { why = "trace node " + id + ": child not a (new) completion"; return false; }
      ++p;
      State S2 = S;
      std::string w;
      for (const auto &x : I) if (!S2.take(x, w)) { why = "trace node " + id + ": " + w; return false; }
      ++S2.fixedBins;
      if (!vnode(S2, why)) return false;
    }
    if (p >= L.size() || L[p][0] != "sfail" || L[p].size() < 5 || L[p][1] != id || L[p][2] != "exhausted") { why = "trace node " + id + ": sfail exhausted expected"; return false; }
    ++p;
    if (seen.size() != E.size()) { why = "trace node " + id + ": " + std::to_string(seen.size()) + " children of " + std::to_string(E.size()) + " completions"; return false; }
    failedCanon[id] = cn;
    return true;
  }
};

bool parseMultiset(const std::vector<std::string> &t, size_t k, State &S, std::string &why) {
  S.M.clear();
  for (; k < t.size(); ++k) {
    It it;
    long m = 0;
    if (!parseItem(t[k], it, &m)) { why = "bad item " + t[k]; return false; }
    auto &e = S.M[keyOf(it)];
    e.first = it;
    e.second += m;
  }
  return true;
}

}  // namespace

XCheckResult xcheckText(const std::string &text, const Instance &in, long long dfsNodeCap) {
  XCheckResult X;
  const double t0 = nowSec();
  auto fail = [&](const std::string &w) { X.pass = false; X.why = w; X.t = nowSec() - t0; return X; };
  std::vector<std::string> lines;
  {
    std::stringstream ss(text);
    std::string l;
    while (std::getline(ss, l)) if (!l.empty()) lines.push_back(l);
  }
  State S;
  bool haveItems = false, x0 = false, sawResidual = false, sawVerdict = false, rootNA = false;
  std::string decision;
  std::vector<std::vector<It>> bins;
  std::vector<std::vector<std::string>> trace;   // the xsearch trace (between "xsearch begin" and "xsearch end")
  bool inTrace = false;
  for (size_t li = 0; li < lines.size(); ++li) {
    const std::vector<std::string> t = toks(lines[li]);
    if (t.empty()) continue;
    const std::string &h = t[0];
    if (h == "xsearch") {
      if (t.size() > 1 && t[1] == "begin") { inTrace = true; trace.clear(); }
      else inTrace = false;
      continue;
    }
    if (inTrace) { trace.push_back(t); continue; }
    if (h == "node") {   // a node block: self-contained
      State N;
      if (t.size() < 6 || t[2] != "C" || t[4] != "L") return fail("bad node header");
      N.C = std::atoll(t[3].c_str());
      N.L = std::atoll(t[5].c_str());
      ++X.node_blocks;
      bool dead = false;
      long fixedBefore = 0;
      for (++li; li < lines.size(); ++li) {
        const std::vector<std::string> u = toks(lines[li]);
        if (u.empty()) continue;
        if (u[0] == "items") {
          std::string w;
          if (!parseMultiset(u, 1, N, w)) return fail("node " + t[1] + ": " + w);
          if (N.total() != N.L * N.C) return fail("node " + t[1] + ": W != L C");
        } else if (u[0] == "apart") {
          for (size_t k = 1; k < u.size(); ++k) {
            const size_t d = u[k].find('-');
            if (d == std::string::npos) return fail("bad apart");
            const int a = std::atoi(u[k].substr(0, d).c_str()), b = std::atoi(u[k].substr(d + 1).c_str());
            N.apart.insert({std::min(a, b), std::max(a, b)});
          }
        } else if (u[0] == "endnode") {
          const std::string res = u.size() > 1 ? u[1] : "";
          if (res == "prune" && !dead) return fail("node " + t[1] + ": prune without X0");
          if (res == "fixed" && (u.size() < 3 || std::atol(u[2].c_str()) != N.fixedBins - fixedBefore)) return fail("node " + t[1] + ": fixed count");
          break;
        } else {
          if (dead) return fail("node " + t[1] + ": rule after X0");
          std::string w;
          const int r = applyRule(N, u, true, w);
          X.dps += N.dps;
          N.dps = 0;
          if (r == 0) return fail("node " + t[1] + ": " + w);
          ++X.node_rules;
          if (r == 2) dead = true;
        }
      }
      continue;
    }
    if (h == "xred" || h == "instance") continue;
    if (h == "root" && t.size() > 1 && t[1] == "n/a") { rootNA = true; continue; }   // no root presolve (σ != 0 at the root): node blocks only
    if (h == "C") {
      if (t.size() < 4 || t[2] != "L") return fail("bad C line");
      S.C = std::atoll(t[1].c_str());
      S.L = std::atoll(t[3].c_str());
      continue;
    }
    if (h == "items") {
      std::string w;
      if (!parseMultiset(t, 1, S, w)) return fail(w);
      // the instance: every class w_i:i with d_i copies, nothing else
      std::vector<long> seen(in.n(), 0);
      for (const auto &kv : S.M) {
        const It &it = kv.second.first;
        if (it.types.size() != 1) return fail("items: a composite item at the root");
        const int i = it.types[0];
        if (i < 0 || static_cast<size_t>(i) >= in.n() || in.w[static_cast<size_t>(i)] != it.w) return fail("items: " + kv.first + " not in the instance");
        seen[static_cast<size_t>(i)] += kv.second.second;
      }
      for (size_t i = 0; i < in.n(); ++i)
        if (seen[i] != in.d[i]) return fail("items: demand of type " + std::to_string(i));
      if (S.total() != S.L * S.C) return fail("items: W != L C");
      haveItems = true;
      continue;
    }
    if (h == "X0" || h == "X1" || h == "X2" || h == "X3" || h == "X4") {
      if (!haveItems) return fail("rule before items");
      if (x0) return fail("rule after X0");
      std::string w;
      const int r = applyRule(S, t, false, w);
      X.dps += S.dps;
      S.dps = 0;
      if (r == 0) return fail(w);
      ++X.rules;
      if (r == 2) x0 = true;
      continue;
    }
    if (h == "end" || h == "note") continue;   // note: information (e.g. a capped DFS), nothing to verify
    if (h == "residual") {
      State Rs;
      std::string w;
      if (t.size() < 2 || !parseMultiset(t, 2, Rs, w)) return fail("bad residual " + w);
      std::map<std::string, long> a, b;
      for (const auto &kv : S.M) a[kv.first] = kv.second.second;
      for (const auto &kv : Rs.M) b[kv.first] = kv.second.second;
      if (a != b) return fail("residual differs from the replay");
      sawResidual = true;
      continue;
    }
    if (h == "decision") {
      decision = t.size() > 1 ? t[1] + (t.size() > 2 ? " " + t[2] : "") : "";
      continue;
    }
    if (h == "bin") {
      std::vector<It> b;
      if (!ruleItems(t, 1, b)) return fail("bad bin");
      bins.push_back(b);
      continue;
    }
    if (h == "verdict") {
      X.verdict = t.size() > 1 ? t[1] : "";
      sawVerdict = true;
      continue;
    }
    return fail("unknown line: " + lines[li]);
  }
  if (!sawVerdict) return fail("no verdict");
  if (rootNA) {
    if (haveItems || X.rules > 0 || decision != "none" || X.verdict != "open") return fail("root n/a with a root block");
    X.decided = "none";
    X.pass = true;
    X.t = nowSec() - t0;
    return X;
  }
  if (!haveItems || !sawResidual) return fail("incomplete log");
  const int64_t Lres = S.L - S.fixedBins;
  if (S.total() != Lres * S.C) return fail("residual weight != (L - fixed) C");
  // a packing of the residual, checked on the original items: every bin item's weight is the sum of its original types' weights (items
  // merged inside xsearch are not items of R), every bin full, and the original types of the bins = those of R
  auto checkBins = [&]() -> std::string {
    if (static_cast<int64_t>(bins.size()) != Lres) return "bins: " + std::to_string(bins.size()) + " != L - fixed " + std::to_string(Lres);
    std::map<int, long> want, got;
    for (const auto &kv : S.M)
      for (int t : kv.second.first.types) want[t] += kv.second.second;
    for (const auto &b : bins) {
      int64_t s = 0;
      for (const auto &x : b) {
        int64_t tw = 0;
        for (int t : x.types) {
          if (t < 0 || static_cast<size_t>(t) >= in.n()) return "bins: type " + std::to_string(t) + " not in the instance";
          tw += in.w[static_cast<size_t>(t)];
          ++got[t];
        }
        if (tw != x.w) return "bins: item " + keyOf(x) + " weighs " + std::to_string(x.w) + ", its types " + std::to_string(tw);
        s += x.w;
      }
      if (s != S.C) return "bins: a bin of load " + std::to_string(s);
    }
    if (got != want) return "bins: the original items differ from the residual's";
    return "";
  };
  if (decision == "x0") {
    X.decided = "x0";
    if (!x0 || X.verdict != "nopacking") return fail("x0 decision without X0 / verdict");
  } else if (decision == "empty") {
    X.decided = "empty";
    if (!S.M.empty() || X.verdict != "packing") return fail("empty decision with items left / verdict");
  } else if (decision == "xsearch infeasible") {
    X.decided = "xsearch";
    if (inTrace || trace.empty()) return fail("xsearch infeasible without a complete trace");
    TraceCheck V;
    V.L = trace;
    State S0 = S;
    std::string why;
    if (!V.vnode(S0, why)) return fail(why);
    if (V.p != V.L.size()) return fail("trace: lines after the root node");
    X.dps += V.dps;
    X.dfs_nodes = V.nodes;
    if (X.verdict != "nopacking") return fail("xsearch infeasible, verdict " + X.verdict);
  } else if (decision == "dfs found" || decision == "solver packing" || decision == "xsearch found" || decision == "backdoor found") {
    X.decided = decision == "dfs found" ? "dfs" : decision == "xsearch found" ? "xsearch" : decision == "backdoor found" ? "backdoor" : "solver";
    const std::string e = checkBins();
    if (!e.empty()) return fail(e);
    if (X.verdict != "packing") return fail("packing decision, verdict " + X.verdict);
  } else if (decision == "dfs infeasible") {
    X.decided = "dfs";
    Brute B;
    B.C = S.C;
    B.cap = dfsNodeCap;
    std::map<int64_t, int64_t, std::greater<int64_t>> byW;
    for (const auto &kv : S.M) byW[kv.second.first.w] += kv.second.second;
    std::vector<int64_t> cnt;
    for (const auto &kv : byW) { B.w.push_back(kv.first); cnt.push_back(kv.second); }
    const bool ok = B.solve(cnt);
    X.dfs_nodes = B.nodes;
    if (B.capped) return fail("brute-force DFS capped");
    if (ok) return fail("brute-force DFS finds a packing of the residual");
    if (X.verdict != "nopacking") return fail("dfs infeasible, verdict " + X.verdict);
  } else if (decision == "solver nopacking") {
    X.decided = "solver";
    if (X.verdict != "nopacking") return fail("solver nopacking, verdict " + X.verdict);
  } else {
    X.decided = decision.empty() ? "none" : decision;
    if (X.verdict != "open") return fail("undecided, verdict " + X.verdict);
  }
  X.pass = true;
  X.t = nowSec() - t0;
  return X;
}

XCheckResult xcheckFile(const std::string &path, const Instance &in, long long dfsNodeCap) {
  std::ifstream f(path);
  if (!f) { XCheckResult X; X.why = "cannot read " + path; return X; }
  std::stringstream ss;
  ss << f.rdbuf();
  return xcheckText(ss.str(), in, dfsNodeCap);
}

}  // namespace lbp::bp
