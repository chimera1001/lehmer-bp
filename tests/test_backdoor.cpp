// test_backdoor.cpp — (Backdoor.h).
//  lemma    10^4 random small σ = 0 instances with a planted perfect packing (bins with one large item, bins of small items only) and a random
//           reserved multiset D drawn from the small-only bins (H(D) holds for the planted packing): the reserved cascade (kernel 0 or random)
//           never exempts, every fixed bin is full with exactly one large item, and its residual has a perfect packing whose large items'
//           bins use no reserved copy (brute force) — so every bin the cascade fixed belongs to a perfect packing whose large items' bins
//           avoid D (the conditional-exchange lemma); power: with D drawn from the large items' bins the same check fails on some instances
//  proto    learn4.solve's decisions (the Python prototype; fixture data/backdoor_reference.csv: status, D, evals) with rollout off, beam 3,
//           maxD 6, from the raw items, no expansion cache
//  ai20     the 20 smallest AI instances (201_2500_DI_0..19) in the solver's configuration on the presolve's residual: packed, the packing
//           checked on the original items; D found vs the split pieces (read from the ANI counterpart: tests only) reported, and vs the
// golden D of (regression)
//  xcheck   a backdoor closure's xred log passes xcheck; with an item of one bin changed, or a bin dropped, it fails
//  solve    the solver on random σ = 0 instances and AI-like generator instances: tools-after-portfolio; the default = tools-after-portfolio + bd + pf_sigma0_first; the default with xsearch
//           capped at one node (the backdoor decides); the default with a 0.01 s backdoor budget (the fallback: rest of the portfolio, the reduced
//           instance); bd_only; tools-after-portfolio with bd = off, pf_sigma0_first = off (nodes_hash = tools-after-portfolio's): optimum = exact cover, every xred closure
//           certified by xcheck, bd_only never reports a packing where none exists
// Argument: scale factor (default 1). TEST24_ONLY=name runs one test.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unistd.h>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "lbp/Backdoor.h"
#include "lbp/BranchPrice.h"
#include "lbp/ExactCover.h"
#include "lbp/Pricer.h"
#include "lbp/Readers.h"
#include "lbp/XCheck.h"
#include "lbp/Xred.h"

using namespace lbp;
using bp::XItem;

static long fails = 0, checks = 0;
#define FAIL(...) do { std::fprintf(stderr, "FAIL " __VA_ARGS__); std::fputc('\n', stderr); ++fails; } while (0)

static std::mt19937_64 rng(2424);
static int64_t uni(int64_t lo, int64_t hi) { return lo + (int64_t) (rng() % (uint64_t) (hi - lo + 1)); }

static std::string jl(const std::vector<int64_t> &v) {
  std::string s;
  for (int64_t x : v) s += (s.empty() ? "" : " ") + std::to_string(x);
  return s;
}

// ---------------------------------------------------------------- brute force: a perfect packing whose large items' bins use at most
// cap[w] items of weight w in total (cap = R - D: no reserved copy)
struct HBrute {
  int64_t C = 0;
  std::vector<int64_t> W;     // distinct weights, decreasing
  std::vector<int64_t> cap;   // per weight: copies allowed in the large items' bins
  long long nodes = 0;
  std::set<std::vector<int64_t>> failed;
  bool solve(std::vector<int64_t> &cnt, std::vector<int64_t> &used) {
    size_t a = 0;
    while (a < W.size() && cnt[a] == 0) ++a;
    if (a == W.size()) return true;
    ++nodes;
    std::vector<int64_t> key = cnt;
    key.insert(key.end(), used.begin(), used.end());
    if (failed.count(key)) return false;
    const bool large = 2 * W[a] > C;
    --cnt[a];
    std::vector<int64_t> take(W.size(), 0);
    bool ok = complete(a + 0, C - W[a], cnt, used, take, large, 0);
    ++cnt[a];
    if (!ok) failed.insert(key);
    return ok;
  }
  // the completions of the anchor (the items of weights W[j], j >= from, copies within cnt; large: within cap - used)
  bool complete(size_t anchor, int64_t rem, std::vector<int64_t> &cnt, std::vector<int64_t> &used, std::vector<int64_t> &take, bool large, size_t from) {
    if (rem == 0) {
      for (size_t j = 0; j < W.size(); ++j) { cnt[j] -= take[j]; if (large) used[j] += take[j]; }
      const bool ok = solve(cnt, used);
      for (size_t j = 0; j < W.size(); ++j) { cnt[j] += take[j]; if (large) used[j] -= take[j]; }
      return ok;
    }
    for (size_t j = from; j < W.size(); ++j) {
      if (W[j] > rem || cnt[j] - take[j] <= 0) continue;
      if (large && used[j] + take[j] + 1 > cap[j]) continue;
      ++take[j];
      const bool ok = complete(anchor, rem - W[j], cnt, used, take, large, j);
      --take[j];
      if (ok) return true;
    }
    return false;
  }
};
static bool hPacking(const std::vector<int64_t> &items, const std::vector<int64_t> &D, int64_t C, long long *nodes = nullptr) {
  HBrute B;
  B.C = C;
  std::map<int64_t, int64_t, std::greater<int64_t>> m, d;
  for (int64_t w : items) ++m[w];
  for (int64_t w : D) ++d[w];
  std::vector<int64_t> cnt;
  for (const auto &kv : m) { B.W.push_back(kv.first); cnt.push_back(kv.second); B.cap.push_back(kv.second - d[kv.first]); }
  std::vector<int64_t> used(B.W.size(), 0);
  const bool ok = B.solve(cnt, used);
  if (nodes) *nodes = B.nodes;
  return ok;
}

// ---------------------------------------------------------------- lemma
static void split(int64_t total, int parts, int64_t maxPart, std::vector<int64_t> &out) {   // total into `parts` positive parts <= maxPart
  for (int tries = 0; tries < 100; ++tries) {
    std::vector<int64_t> cut;
    for (int q = 0; q < parts - 1; ++q) cut.push_back(uni(1, total - 1));
    std::sort(cut.begin(), cut.end());
    std::vector<int64_t> p;
    int64_t prev = 0;
    bool ok = true;
    for (int64_t v : cut) { p.push_back(v - prev); prev = v; }
    p.push_back(total - prev);
    for (int64_t x : p) ok &= x >= 1 && x <= maxPart;
    if (ok) { out.insert(out.end(), p.begin(), p.end()); return; }
  }
  out.push_back(total);   // one part (callers keep total <= maxPart or accept it)
}
static void testLemma(int iters) {
  long ran = 0, fixedBins = 0, withRules = 0, power = 0, powerRuns = 0, rejected = 0, kernelRuns = 0, unique = 0, x2 = 0;
  for (int it = 0; it < iters; ++it) {
    const int64_t C = uni(16, 48);
    const int L = (int) uni(3, 7);
    std::vector<int64_t> items, smallBinItems, largeBinSmalls;
    for (int b = 0; b < L; ++b) {
      if (uni(0, 9) < 6) {   // one large item (C/2 < w <= C - 1) and 1-3 small ones
        const int64_t a = uni(C / 2 + 1, C - 1);
        items.push_back(a);
        std::vector<int64_t> p;
        split(C - a, (int) std::min<int64_t>(uni(1, 3), C - a), C - a, p);
        for (int64_t x : p) { items.push_back(x); largeBinSmalls.push_back(x); }
      } else {   // small items only (each <= C / 2)
        std::vector<int64_t> p;
        split(C, (int) uni(2, 4), C / 2, p);
        bool ok = true;
        for (int64_t x : p) ok &= 2 * x <= C;
        if (!ok) {   // C / 2 + C / 2 (+ 1 for an odd C): every part <= C / 2 (a pair C / 2, C - C / 2 would hold a large item at an odd C)
          p.clear();
          p.push_back(C / 2);
          p.push_back(C / 2);
          if (C % 2) p.push_back(1);
        }
        for (int64_t x : p) { items.push_back(x); smallBinItems.push_back(x); }
      }
    }
    std::shuffle(items.begin(), items.end(), rng);
    for (int pw = 0; pw < 2; ++pw) {   // pw = 0: D from the small-only bins (H holds); pw = 1: D from the large items' bins (power check)
      const std::vector<int64_t> &pool = pw == 0 ? smallBinItems : largeBinSmalls;
      std::vector<int64_t> D;
      for (int64_t x : pool) if (uni(0, 9) < 4) D.push_back(x);
      if (pw == 1 && D.empty()) continue;
      bp::BackdoorOptions o;
      o.kernel = it % 4 == 3 ? (int) uni(1, 8) : 0;
      o.time = 0;
      std::vector<std::vector<int64_t>> bins;
      std::vector<int64_t> resid, ex;
      const bool ok = bp::backdoorCascade(items, D, C, o, bins, resid, ex);
      bool good = ok && ex.empty();
      // every bin full, one large item, built from the items
      std::map<int64_t, int64_t> left;
      for (int64_t w : items) ++left[w];
      for (const auto &b : bins) {
        int64_t s = 0, lg = 0;
        for (int64_t w : b) { s += w; lg += 2 * w > C; --left[w]; }
        if (s != C || lg != 1) { if (pw == 0) FAIL("lemma %d: bin load %lld, large items %lld", it, (long long) s, (long long) lg); good = false; }
        if (b.size() == 3) ++x2;
      }
      std::vector<int64_t> rest;
      for (const auto &kv : left) {
        if (kv.second < 0) { if (pw == 0) FAIL("lemma %d: an item used twice (weight %lld)", it, (long long) kv.first); good = false; }
        for (int64_t r = 0; r < kv.second; ++r) rest.push_back(kv.first);
      }
      std::sort(rest.begin(), rest.end());
      std::vector<int64_t> rs = resid;
      std::sort(rs.begin(), rs.end());
      if (rest != rs) { if (pw == 0) FAIL("lemma %d: residual differs from the items minus the bins", it); good = false; }
      std::map<int64_t, int64_t> dm, rm;   // D stays in the residual (no bin of a large item took a reserved copy)
      for (int64_t w : D) ++dm[w];
      for (int64_t w : resid) ++rm[w];
      for (const auto &kv : dm) if (rm[kv.first] < kv.second) { if (pw == 0) FAIL("lemma %d: reserved copies of %lld fixed", it, (long long) kv.first); good = false; }
      if (good) good = hPacking(resid, D, C);
      ++checks;
      if (pw == 0) {
        ++ran;
        fixedBins += static_cast<long>(bins.size());
        withRules += !bins.empty();
        kernelRuns += o.kernel > 0;
        if (!ok) ++rejected;
        if (!ok || !ex.empty()) {
          FAIL("lemma %d: H(D) holds but the cascade %s (exempt %zu)", it, ok ? "exempted" : "rejected D", ex.size());
          if (std::getenv("TEST24_VERBOSE")) {
            std::fprintf(stderr, "  C %lld items {%s} D {%s} exempt {%s} residual {%s}\n", (long long) C, jl(items).c_str(), jl(D).c_str(), jl(ex).c_str(), jl(resid).c_str());
            for (const auto &b : bins) std::fprintf(stderr, "  bin {%s}\n", jl(b).c_str());
          }
        }
        else if (!good) FAIL("lemma %d: no perfect packing avoiding D in the large bins after the cascade (C %lld, %zu items, D {%s}, %zu bins fixed)", it,
                             (long long) C, items.size(), jl(D).c_str(), bins.size());
      } else {
        ++powerRuns;
        power += !good;
      }
    }
    (void) unique;
  }
  std::printf("lemma: %ld runs (H holds), %ld with rules, %ld bins fixed (%ld triples), kernel > 0 in %ld; power check: %ld of %ld runs with D in the "
              "large bins fail the same check\n", ran, withRules, fixedBins, x2, kernelRuns, power, powerRuns);
  if (withRules < ran / 4) FAIL("lemma: the cascade fixed bins in only %ld of %ld runs", withRules, ran);
  if (power == 0) FAIL("lemma: the check never failed with D in the large bins (no power)");
}

// ---------------------------------------------------------------- the instances
static std::string bench(const std::string &rel) { return std::string(LBP_BENCH_DIR) + "/BPP_Benchmarks/ANI_AI_CSP/" + rel; }
static bool load(const std::string &path, Instance &in) {
  std::string err;
  if (!loadInstance(path, in, &err)) { FAIL("load %s: %s", path.c_str(), err.c_str()); return false; }
  return true;
}
static std::vector<XItem> itemsOf(const Instance &in) {
  std::vector<XItem> v;
  for (size_t i = 0; i < in.n(); ++i)
    for (int64_t k = 0; k < in.d[i]; ++k) { XItem it; it.w = in.w[i]; it.types = {static_cast<int32_t>(i)}; v.push_back(it); }
  return v;
}
// the bins (over the instance's types) form a perfect packing of the instance into L bins of load M1 <= c
static bool verifyPacking(const Instance &in, const std::vector<std::vector<XItem>> &bins, int64_t M1, int64_t L, std::string &why) {
  std::vector<int64_t> used(in.n(), 0);
  if (static_cast<int64_t>(bins.size()) != L) { why = "bins " + std::to_string(bins.size()) + " != L " + std::to_string(L); return false; }
  for (const auto &b : bins) {
    int64_t s = 0;
    for (const auto &it : b) {
      int64_t tw = 0;
      for (int32_t t : it.types) { if (t < 0 || static_cast<size_t>(t) >= in.n()) { why = "type"; return false; } tw += in.w[static_cast<size_t>(t)]; ++used[static_cast<size_t>(t)]; }
      if (tw != it.w) { why = "item weight"; return false; }
      s += tw;
    }
    if (s != M1 || s > in.c) { why = "load " + std::to_string(s); return false; }
  }
  for (size_t i = 0; i < in.n(); ++i) if (used[i] != in.d[i]) { why = "type " + std::to_string(i) + " used " + std::to_string(used[i]); return false; }
  return true;
}

// ---------------------------------------------------------------- proto: learn4's decisions
static void testProto() {
  std::ifstream f(std::string(LBP_REPO_DIR) + "/tests/data/backdoor_reference.csv");
  if (!f) { FAIL("proto: fixture missing"); return; }
  std::string line;
  long n = 0, same = 0;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> t;
    std::stringstream ss(line);
    std::string x;
    while (std::getline(ss, x, ',')) t.push_back(x);
    if (t.size() < 4) { FAIL("proto: bad line %s", line.c_str()); continue; }
    Instance in;
    if (!load(bench("AI/" + t[0] + ".txt"), in)) continue;
    const int64_t M1 = cg::maxPatternLoad(in), W = in.totalWeight();
    bp::BackdoorOptions o;
    o.rollout = false;
    o.beam = 3;
    o.maxD = 6;
    o.time = 600;
    o.cache = false;
    const bp::BackdoorResult R = bp::backdoorRun(itemsOf(in), M1, W / M1, o);
    ++n;
    ++checks;
    const bool eq = R.status == t[1] && jl(R.D) == t[2] && std::to_string(R.evals) == t[3];
    same += eq;
    if (!eq) FAIL("proto %s: learn4 %s {%s} evals %s, C++ %s {%s} evals %ld", t[0].c_str(), t[1].c_str(), t[2].c_str(), t[3].c_str(), R.status.c_str(),
                  jl(R.D).c_str(), R.evals);
    if (R.status == "found") {
      std::string why;
      ++checks;
      if (!verifyPacking(in, R.bins, M1, W / M1, why)) FAIL("proto %s: packing: %s", t[0].c_str(), why.c_str());
    }
  }
  std::printf("proto: %ld instances, decisions identical to learn4 on %ld\n", n, same);
  if (n == 0) FAIL("proto: no instance");
}

// ---------------------------------------------------------------- ai20
static void testAi20() {
  // golden D
  const char *gold[20] = {"8 8", "", "20", "8 8", "4", "8 8", "16 16 20", "16 32", "8 8", "", "", "", "4 4", "16 32", "16 20", "4 4 16", "228", "8 8 20",
                          "16 20", "20"};
  long packed = 0, equal = 0, empty = 0, sub = 0, golden = 0;
  for (int k = 0; k < 20; ++k) {
    Instance A, N;
    if (!load(bench("AI/201_2500_DI_" + std::to_string(k) + ".txt"), A) || !load(bench("ANI/201_2500_NR_" + std::to_string(k) + ".txt"), N)) continue;
    std::map<int64_t, int64_t> ca, cn;   // the split pieces: AI minus ANI (tests only)
    for (size_t i = 0; i < A.n(); ++i) ca[A.w[i]] += A.d[i];
    for (size_t i = 0; i < N.n(); ++i) cn[N.w[i]] += N.d[i];
    std::vector<int64_t> pieces;
    for (const auto &kv : ca) for (int64_t r = 0; r < kv.second - cn[kv.first]; ++r) pieces.push_back(kv.first);
    const int64_t M1 = cg::maxPatternLoad(A), W = A.totalWeight(), L = W / M1;
    bp::XredOptions xo;
    xo.log = false;
    const bp::XredResult Q = bp::xredRun(itemsOf(A), M1, L, xo);
    bp::BackdoorOptions o;   // the solver's defaults (bd = on)
    const bp::BackdoorResult R = bp::backdoorRun(Q.residual, M1, L - static_cast<int64_t>(Q.fixed.size()), o);
    ++checks;
    if (R.status != "found") { FAIL("ai20 %d: status %s", k, R.status.c_str()); continue; }
    std::vector<std::vector<XItem>> all = Q.fixed;
    all.insert(all.end(), R.bins.begin(), R.bins.end());
    std::string why;
    ++checks;
    if (!verifyPacking(A, all, M1, L, why)) { FAIL("ai20 %d: packing: %s", k, why.c_str()); continue; }
    ++packed;
    const std::string d = jl(R.D);
    ++checks;
    if (d == gold[k]) ++golden;
    else FAIL("ai20 %d: D {%s}, golden {%s}", k, d.c_str(), gold[k]);
    std::map<int64_t, int64_t> cd, cp;
    for (int64_t w : R.D) ++cd[w];
    for (int64_t w : pieces) ++cp[w];
    bool isSub = true;
    for (const auto &kv : cd) isSub &= cp[kv.first] >= kv.second;
    equal += d == jl(pieces);
    empty += R.D.empty();
    sub += isSub && !R.D.empty() && d != jl(pieces);
    std::printf("ai20 201_2500_DI_%d: D {%s} pieces {%s}%s\n", k, d.c_str(), jl(pieces).c_str(), d == jl(pieces) ? " (equal)" : "");
  }
  std::printf("ai20: %ld / 20 packed (checked on the original items), D = golden on %ld; spec check \"D found equals the split pieces\": %ld / 20 "
              "(D empty %ld, a proper part of the pieces %ld, other %ld)\n", packed, golden, equal, empty, sub, 20 - equal - empty - sub);
}

// ---------------------------------------------------------------- the solver
static bp::BpResult runBp(const Instance &in, const std::vector<std::string> &kv, double tl = 60) {
  bp::BpOptions o;
  o.time_limit = tl;
  o.threads = 1;
  o.deterministic = true;
  for (const auto &s : kv) {
    const size_t eq = s.find('=');
    if (!o.set(s.substr(0, eq), s.substr(eq + 1))) FAIL("option %s", s.c_str());
  }
  return bp::solve(in, o);
}
static std::string x21(const bp::BpResult &R, const char *k) { auto f = R.x21.find(k); return f == R.x21.end() ? std::string() : f->second; }

static void testXcheck() {
  Instance in;
  if (!load(bench("AI/201_2500_DI_0.txt"), in)) return;
  const std::string dir = "/tmp/test_backdoor_xlog_" + std::to_string(::getpid());
  if (std::system(("mkdir -p " + dir).c_str()) != 0) { FAIL("xcheck: mkdir"); return; }
  const bp::BpResult R = runBp(in, {"preset=tools-after-portfolio", "bd=on", "pf_sigma0_first=on", "xsearch_nodes=1", "xred_log=" + dir});
  ++checks;
  if (R.status != "optimal" || x21(R, "xred_decided_by") != "backdoor" || x21(R, "xcheck") != "pass") {
    FAIL("xcheck: status %s decided %s xcheck %s", R.status.c_str(), x21(R, "xred_decided_by").c_str(), x21(R, "xcheck").c_str());
    return;
  }
  std::ifstream f(dir + "/xred_" + in.name + ".log");
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string text = ss.str();
  const bp::XCheckResult X = bp::xcheckText(text, in);
  ++checks;
  if (!X.pass || X.decided != "backdoor") FAIL("xcheck: the log fails (%s) or decided %s", X.why.c_str(), X.decided.c_str());
  // corruptions: the first bin line's first item weight +1 (and its partner -1: loads kept) / a bin dropped
  std::vector<std::string> L;
  {
    std::stringstream t(text);
    std::string l;
    while (std::getline(t, l)) L.push_back(l);
  }
  size_t b0 = 0;
  while (b0 < L.size() && L[b0].rfind("bin ", 0) != 0) ++b0;
  if (b0 == L.size()) { FAIL("xcheck: no bin line"); return; }
  for (int mode = 0; mode < 2; ++mode) {
    std::vector<std::string> M = L;
    if (mode == 0) {   // swap the type of the first item for another type of the same weight class? use a weight change on the type: item w+1
      std::istringstream is(M[b0]);
      std::string tok, out = "bin";
      is >> tok;
      bool first = true;
      while (is >> tok) {
        if (first) {
          const size_t c = tok.find(':');
          tok = std::to_string(std::atoll(tok.substr(0, c).c_str()) + 1) + tok.substr(c);
          first = false;
        }
        out += " " + tok;
      }
      M[b0] = out;
    } else {
      M.erase(M.begin() + static_cast<long>(b0));
    }
    std::string t2;
    for (const auto &l : M) t2 += l + "\n";
    const bp::XCheckResult Y = bp::xcheckText(t2, in);
    ++checks;
    if (Y.pass) FAIL("xcheck: corrupted log (mode %d) passes", mode);
  }
  std::printf("xcheck: a backdoor log passes (decided %s, %ld rules), two corruptions fail\n", X.decided.c_str(), X.rules);
  if (std::system(("rm -rf " + dir).c_str()) != 0) {}
}

static std::vector<int64_t> kernel(int64_t s) {   // the 15-item non-IRUP kernel x s, c = 27 s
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
static void addTriplets(std::vector<int64_t> &ws, int64_t c, int h) {   // 's generator rule (ANI-like)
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
static Instance instOf(const std::vector<int64_t> &ws, int64_t C) {
  std::map<int64_t, int64_t, std::greater<int64_t>> cnt;
  for (int64_t w : ws) ++cnt[w];
  Instance in;
  in.name = "t24";
  in.c = C;
  for (const auto &kv : cnt) { in.w.push_back(kv.first); in.d.push_back(kv.second); }
  return in;
}
static void testSolve(int iters) {
  const std::vector<std::vector<std::string>> arms = {
      {"preset=tools-after-portfolio"},
      {"preset=tools-after-portfolio", "bd=on", "pf_sigma0_first=on"},
      {"preset=tools-after-portfolio", "bd=on", "pf_sigma0_first=on", "xsearch_nodes=1"},
      {"preset=tools-after-portfolio", "bd=on", "pf_sigma0_first=on", "xsearch_nodes=1", "bd_s=0.000001"},
      {"preset=tools-after-portfolio", "bd=on", "xsearch_nodes=1"},
      {"preset=tools-after-portfolio", "xred=root", "bd_only=on"},
      {"preset=tools-after-portfolio", "bd=off", "pf_sigma0_first=off"}};
  long runs = 0, good = 0, byBd = 0, early = 0, fallback = 0, onlyRuns = 0, onlyFound = 0, s0 = 0;
  for (int it = -2; it < iters; ++it) {
    int64_t C = 0;
    std::vector<int64_t> ws;
    if (it < 0) {   // two benchmark instances: 201_2500_NR_10 (the backdoor finds no packing: the rest of the portfolio, the reduced instance) and
      // 201_2500_DI_0 (a backdoor closure when xsearch is capped)
      Instance bi;
      if (!load(bench(it == -2 ? "ANI/201_2500_NR_10.txt" : "AI/201_2500_DI_0.txt"), bi)) continue;
      C = cg::maxPatternLoad(bi);
      for (size_t i = 0; i < bi.n(); ++i) for (int64_t k = 0; k < bi.d[i]; ++k) ws.push_back(bi.w[i]);
    } else if (it % 2 == 0) {   // the kernel x s with triplets (ANI-like) or its AI-like split (a 9 into 6 + 3)
      const int64_t s = uni(2, 6);
      C = 27 * s;
      ws = kernel(s);
      addTriplets(ws, C, (int) uni(2, 8));
      if (it % 4 == 0)
        for (auto &w : ws) if (w == 9 * s) { w = 6 * s; ws.push_back(3 * s); break; }
    } else {   // a planted perfect packing: bins of one large item + 2 small ones, or small items only
      C = uni(20, 60);
      const int L = (int) uni(3, 8);
      for (int b = 0; b < L; ++b) {
        std::vector<int64_t> p;
        if (uni(0, 3) > 0) {
          const int64_t a = uni(C / 2 + 1, C - 3);
          ws.push_back(a);
          split(C - a, 2, C - a, p);
        } else {
          split(C, (int) uni(2, 4), C, p);
        }
        ws.insert(ws.end(), p.begin(), p.end());
      }
    }
    std::shuffle(ws.begin(), ws.end(), rng);
    const Instance in = instOf(ws, C);
    int64_t W = 0;
    for (int64_t w : ws) W += w;
    if (W % C != 0) continue;
    bp::ExactCoverResult E;   // the benchmark instances: known (AI: a perfect packing, ANI: none); else the exact-cover DFS
    if (it < 0) E.status = it == -2 ? "infeasible" : "found";
    else E = bp::exactCover(in.w, in.d, C, W / C, -1, 0);
    std::string ref0;
    int64_t ref = -1;
    for (size_t ai = 0; ai < arms.size(); ++ai) {
      const bp::BpResult R = runBp(in, arms[ai]);
      ++runs;
      ++checks;
      const bool only = ai == 5;
      if (only) {   // the presolve and the backdoor only: a packing only where one exists
        ++onlyRuns;
        if (x21(R, "bd_status") == "found") {
          ++onlyFound;
          if (E.status != "found") FAIL("solve %d bd_only: a packing reported, exact cover %s", it, E.status.c_str());
          if (R.status != "optimal" || R.ub != W / C || !R.solution_valid) FAIL("solve %d bd_only: status %s UB %lld", it, R.status.c_str(), (long long) R.ub);
        }
        if (x21(R, "xcheck") == "fail") FAIL("solve %d bd_only: xcheck fails (%s)", it, x21(R, "xcheck_why").c_str());
        continue;
      }
      if (R.status != "optimal" || !R.solution_valid) { FAIL("solve %d arm %zu: status %s valid %d", it, ai, R.status.c_str(), R.solution_valid ? 1 : 0); continue; }
      if (ref < 0) { ref = R.ub; ref0 = x21(R, "nodes_hash"); }
      const bool ok = R.ub == ref && (E.status == "found" ? R.ub == W / C : R.ub > W / C);
      if (!ok) FAIL("solve %d arm %zu: UB %lld (tools-after-portfolio %lld, L %lld, exact cover %s)", it, ai, (long long) R.ub, (long long) ref, (long long) (W / C), E.status.c_str());
      good += ok;
      if (R.root_cert == "xred") {
        ++checks;
        if (x21(R, "xcheck") != "pass") FAIL("solve %d arm %zu: an xred closure without a passing xcheck (%s)", it, ai, x21(R, "xcheck_why").c_str());
      }
      if (x21(R, "xred_status") == "ran") s0 += ai == 0;
      if (x21(R, "xred_decided_by") == "backdoor") {
        ++byBd;
        ++checks;
        if (R.root_closed_by != "xred-backdoor" || R.ub != W / C) FAIL("solve %d arm %zu: backdoor closure %s UB %lld", it, ai, R.root_closed_by.c_str(), (long long) R.ub);
      }
      early += x21(R, "pf_path") == "early";
      if (std::getenv("TEST24_VERBOSE") && ai >= 1 && ai <= 4)
        std::fprintf(stderr, "solve %d arm %zu: exact cover %s, status %s UB %lld, pf_path %s, xred %s decided %s, bd %s, closed by %s\n", it, ai,
                     E.status.c_str(), R.status.c_str(), (long long) R.ub, x21(R, "pf_path").c_str(), x21(R, "xred_status").c_str(),
                     x21(R, "xred_decided_by").c_str(), x21(R, "bd_status").c_str(), R.root_closed_by.c_str());
      fallback += (ai == 2 || ai == 3) && x21(R, "pf_path") == "early" && (x21(R, "bd_status") == "limit" || x21(R, "bd_status") == "none");
      if (ai == arms.size() - 1) {   // bd = off, pf_sigma0_first = off: tools-after-portfolio bit for bit
        ++checks;
        if (x21(R, "nodes_hash") != ref0) FAIL("solve %d: bd=off nodes_hash %s vs tools-after-portfolio %s", it, x21(R, "nodes_hash").c_str(), ref0.c_str());
      }
    }
  }
  std::printf("solve: %ld runs (%zu arms), %ld optimal and correct; tools-after-portfolio σ = 0 roots %ld; backdoor closures %ld; early portfolio path %ld (backdoor without a "
              "packing, then the rest of the portfolio: %ld); bd_only %ld runs, %ld packings\n", runs, arms.size(), good, s0, byBd, early, fallback, onlyRuns, onlyFound);
  if (byBd == 0) FAIL("solve: the backdoor never closed a run");
  if (early == 0 || fallback == 0) FAIL("solve: the early path / its fallback never ran");
}

int main(int argc, char **argv) {
  const double scale = argc > 1 ? std::atof(argv[1]) : 1.0;
  const char *only = std::getenv("TEST24_ONLY");
  auto run = [&](const char *name) { return !only || !std::strcmp(only, name); };
  if (run("lemma")) testLemma(static_cast<int>(10000 * scale));
  if (run("proto")) testProto();
  if (run("ai20")) testAi20();
  if (run("xcheck")) testXcheck();
  if (run("solve")) testSolve(static_cast<int>(std::max(4.0, 60 * scale)));
  std::printf("test_backdoor: %ld checks, %ld failures\n", checks, fails);
  return fails ? 1 : 0;
}
