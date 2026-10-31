// xcheck — the independent checker of an lbp certificate.
//
//   xcheck CERTIFICATE_DIR INSTANCE [--csv-row LABEL] [--dfs-cap N]
//   xcheck --log XRED_LOG INSTANCE      a reduction certificate alone (e.g. the stored ones of paper/certificates/)
//
// CERTIFICATE_DIR is written by `lbp INSTANCE --certificate CERTIFICATE_DIR`: result.txt (the claim), packing.txt (the incumbent) and,
// when the perfect-packing tools ran, xred_<instance>.log (the reduction certificate). xcheck re-derives what it can with its own code:
//   1. the packing: every bin fits the capacity, the bins cover every demand, and their number is the claimed UB;
//   2. the lower bound, by the first argument that applies:
//      L1 / L2:     UB = max(L1, L2), both computed here (L2 of Martello and Toth);
//      reductions:  the reduction certificate is re-verified by the separate checker of lbp/XCheck.h (its own subset-sum DP, its own
//                   enumeration of completions and a brute-force search; it shares no code with the reductions), and xcheck checks that
//                   the certificate's bins have the capacity C = M1 (the largest feasible load, computed here by a bitset DP) and that
//                   W = L C: a certified "no perfect packing" proves z* >= L + 1, a certified packing proves z* = L;
//      solver:      otherwise the bound is the column generation's certified bound (Definition 1 (ii)-(iii) of the paper: exact integer
//                   pricing), which the certificate does not contain; xcheck reports it as such and checks only the packing.
// Prints "pass ..." or "fail: <reason>" (exit status 0 / 3); --csv-row prints one CSV line instead
// (label,instance,verdict,status,lb_check,time_s,ub,lb,why).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "lbp/Instance.h"
#include "lbp/Readers.h"
#include "lbp/XCheck.h"

#ifndef LBP_VERSION
#define LBP_VERSION "1.0.1"
#endif

namespace {

using i64 = long long;

struct Claim {
  std::map<std::string, std::string> kv;
  std::string get(const std::string &k) const {
    auto it = kv.find(k);
    return it == kv.end() ? std::string() : it->second;
  }
  i64 num(const std::string &k) const { return std::atoll(get(k).c_str()); }
};

bool readClaim(const std::string &path, Claim &C, std::string &why) {
  std::ifstream f(path);
  if (!f) { why = "cannot read " + path; return false; }
  std::string line;
  bool first = true;
  while (std::getline(f, line)) {
    if (first) {
      if (line.rfind("lbp-certificate", 0) != 0) { why = path + ": not an lbp certificate"; return false; }
      first = false;
      continue;
    }
    const size_t sp = line.find(' ');
    if (sp == std::string::npos) continue;
    C.kv[line.substr(0, sp)] = line.substr(sp + 1);
  }
  if (first) { why = path + ": empty"; return false; }
  return true;
}

// L1 = ceil(W / c); L2 of Martello and Toth (1990): max over k in [0, c/2] of
// |J1| + |J2| + max(0, ceil((sum_{J3} w - (|J2| c - sum_{J2} w)) / c)), J1 = {w > c - k}, J2 = {c - k >= w > c/2}, J3 = {c/2 >= w >= k}
i64 lowerL1(const std::vector<i64> &w, const std::vector<i64> &d, i64 c) {
  i64 W = 0;
  for (size_t i = 0; i < w.size(); ++i) W += w[i] * d[i];
  return (W + c - 1) / c;
}
i64 lowerL2(const std::vector<i64> &w, const std::vector<i64> &d, i64 c) {
  std::vector<i64> ks{0};
  for (i64 x : w)
    if (2 * x <= c) ks.push_back(x);
  i64 best = 0;
  for (i64 k : ks) {
    i64 n1 = 0, n2 = 0, s2 = 0, s3 = 0;
    for (size_t i = 0; i < w.size(); ++i) {
      if (w[i] > c - k) n1 += d[i];
      else if (2 * w[i] > c) { n2 += d[i]; s2 += w[i] * d[i]; }
      else if (w[i] >= k) s3 += w[i] * d[i];
    }
    const i64 room = n2 * c - s2;
    const i64 extra = s3 > room ? (s3 - room + c - 1) / c : 0;
    best = std::max(best, n1 + n2 + extra);
  }
  return best;
}

// M1 = the largest load <= c of a sub-multiset of the items (bitset subset-sum with binary splitting of the demands)
i64 maxLoad(const std::vector<i64> &w, const std::vector<i64> &d, i64 c) {
  const size_t words = static_cast<size_t>(c / 64 + 1);
  std::vector<uint64_t> b(words, 0), t(words);
  b[0] = 1;
  for (size_t i = 0; i < w.size(); ++i) {
    i64 left = std::min<i64>(d[i], c / w[i]);
    for (i64 chunk = 1; left > 0; chunk *= 2) {
      const i64 k = std::min(chunk, left);
      left -= k;
      const i64 sh = k * w[i];
      const size_t ws = static_cast<size_t>(sh / 64), bs = static_cast<size_t>(sh % 64);
      std::fill(t.begin(), t.end(), 0);
      for (size_t j = 0; j + ws < words; ++j) {
        t[j + ws] |= b[j] << bs;
        if (bs && j + ws + 1 < words) t[j + ws + 1] |= b[j] >> (64 - bs);
      }
      for (size_t j = 0; j < words; ++j) b[j] |= t[j];
    }
  }
  for (i64 v = c; v >= 0; --v)
    if (b[static_cast<size_t>(v / 64)] >> (v % 64) & 1) return v;
  return 0;
}

struct Verdict {
  bool pass = false;
  std::string why, lbCheck = "-";
  i64 ub = -1, lb = -1;
};

Verdict check(const std::string &dir, const lbp::Instance &in, long long dfsCap) {
  Verdict V;
  Claim C;
  if (!readClaim(dir + "/result.txt", C, V.why)) return V;
  if (C.get("instance") != in.name) { V.why = "result.txt is for instance " + C.get("instance") + ", not " + in.name; return V; }
  if (C.num("capacity") != in.c) { V.why = "capacity " + C.get("capacity") + " differs from the instance's " + std::to_string(in.c); return V; }
  V.ub = C.num("ub");
  V.lb = C.num("lb");
  const std::string status = C.get("status");
  std::vector<i64> w(in.w.begin(), in.w.end()), d(in.d.begin(), in.d.end());
  // 1. the packing
  std::ifstream pf(dir + "/packing.txt");
  if (!pf) { V.why = "no packing.txt"; return V; }
  std::map<i64, i64> need, got;
  for (size_t i = 0; i < w.size(); ++i) need[w[i]] += d[i];
  std::string line;
  i64 bins = 0;
  while (std::getline(pf, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    i64 x, load = 0;
    while (ss >> x) {
      if (!need.count(x)) { V.why = "packing: a bin holds weight " + std::to_string(x) + ", which is not an item of the instance"; return V; }
      ++got[x];
      load += x;
    }
    if (load > in.c) { V.why = "packing: bin " + std::to_string(bins + 1) + " has load " + std::to_string(load) + " > c"; return V; }
    ++bins;
  }
  for (const auto &kv : need)
    if (got[kv.first] < kv.second) {
      V.why = "packing: weight " + std::to_string(kv.first) + " packed " + std::to_string(got[kv.first]) + " times, demand " + std::to_string(kv.second);
      return V;
    }
  if (bins != V.ub) { V.why = "packing has " + std::to_string(bins) + " bins, result.txt claims UB " + std::to_string(V.ub); return V; }
  if (status != "optimal") {   // an open run: the packing is all there is to check
    V.pass = true;
    V.lbCheck = "open";
    return V;
  }
  if (V.lb != V.ub) { V.why = "status optimal with LB " + std::to_string(V.lb) + " != UB " + std::to_string(V.ub); return V; }
  // 2. the lower bound
  const i64 l1 = lowerL1(w, d, in.c), l2 = lowerL2(w, d, in.c);
  if (V.ub <= std::max(l1, l2)) {
    V.pass = true;
    V.lbCheck = l2 > l1 ? "L2" : "L1";
    return V;
  }
  const std::string log = dir + "/xred_" + in.name + ".log";
  std::ifstream lf(log);
  if (lf && C.get("root_cert") == "xred") {
    const lbp::bp::XCheckResult X = lbp::bp::xcheckFile(log, in, dfsCap);
    if (!X.pass) { V.why = "reduction certificate: " + X.why; return V; }
    i64 Cc = -1, L = -1;
    std::string l;
    while (std::getline(lf, l))
      if (l.rfind("C ", 0) == 0) { std::istringstream ss(l.substr(2)); std::string tagL; ss >> Cc >> tagL >> L; break; }
    i64 W = 0;
    for (size_t i = 0; i < w.size(); ++i) W += w[i] * d[i];
    if (Cc <= 0 || L <= 0 || W != L * Cc) { V.why = "reduction certificate: W != L C"; return V; }
    if (Cc != in.c && Cc != maxLoad(w, d, in.c)) { V.why = "reduction certificate: C is neither c nor the largest feasible load"; return V; }
    if (X.verdict == "nopacking" && X.decided != "solver") {
      if (V.ub != L + 1) { V.why = "no perfect packing proves z* >= " + std::to_string(L + 1) + ", the claim is " + std::to_string(V.ub); return V; }
      V.pass = true;
      V.lbCheck = "reductions:" + X.decided;
      return V;
    }
    if (X.verdict == "packing") {
      if (V.ub != L) { V.why = "a perfect packing has " + std::to_string(L) + " bins, the claim is " + std::to_string(V.ub); return V; }
      V.pass = true;
      V.lbCheck = "reductions:" + X.decided;
      return V;
    }
    // "solver nopacking": the reduced instance was closed by branch-and-price (its own certified bounds)
  }
  V.pass = true;
  V.lbCheck = "solver";
  return V;
}

}  // namespace

int main(int argc, char **argv) {
  std::string dir, inst, label, logOnly;
  long long cap = 200000000LL;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("usage: xcheck CERTIFICATE_DIR INSTANCE [--csv-row LABEL] [--dfs-cap N]\n       xcheck --log XRED_LOG INSTANCE\n");
      return 0;
    }
    if (a == "--version") { std::printf("xcheck %s\n", LBP_VERSION); return 0; }
    if (a == "--log" && i + 1 < argc) logOnly = argv[++i];
    else if (a == "--csv-row" && i + 1 < argc) label = argv[++i];
    else if (a == "--dfs-cap" && i + 1 < argc) cap = std::atoll(argv[++i]);
    else if (dir.empty()) dir = a;
    else if (inst.empty()) inst = a;
    else { std::fprintf(stderr, "xcheck: unexpected argument %s\n", a.c_str()); return 2; }
  }
  if (!logOnly.empty()) {   // a reduction certificate alone: xcheck --log LOG INSTANCE
    inst = dir;
    lbp::Instance in;
    std::string err;
    if (inst.empty() || !lbp::loadInstance(inst, in, &err)) { std::fprintf(stderr, "xcheck: %s\n", inst.empty() ? "no instance" : err.c_str()); return 2; }
    const lbp::bp::XCheckResult X = lbp::bp::xcheckFile(logOnly, in, cap);
    if (X.pass) std::printf("pass %s: reduction certificate verified, verdict %s (%s)\n", in.name.c_str(), X.verdict.c_str(), X.decided.c_str());
    else std::printf("fail %s: %s\n", in.name.c_str(), X.why.c_str());
    return X.pass ? 0 : 3;
  }
  if (dir.empty() || inst.empty()) { std::fprintf(stderr, "usage: xcheck CERTIFICATE_DIR INSTANCE | xcheck --log XRED_LOG INSTANCE\n"); return 2; }
  const auto t0 = std::chrono::steady_clock::now();
  lbp::Instance in;
  std::string err;
  if (!lbp::loadInstance(inst, in, &err)) { std::fprintf(stderr, "xcheck: %s\n", err.c_str()); return 2; }
  Verdict V = check(dir, in, cap);
  const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::string why = V.why;
  for (char &c : why) if (c == ',') c = ';';
  if (!label.empty()) {
    Claim C;
    std::string w;
    readClaim(dir + "/result.txt", C, w);
    std::printf("%s,%s,%s,%s,%s,%.4f,%lld,%lld,%s\n", label.c_str(), in.name.c_str(), V.pass ? "pass" : "fail", C.get("status").c_str(),
                V.lbCheck.c_str(), t, V.ub, V.lb, why.c_str());
  } else if (V.pass) {
    std::printf("pass %s: packing of %lld bins verified; lower bound: %s\n", in.name.c_str(), V.ub,
                V.lbCheck == "solver" ? "certified by the solver's column generation (not contained in the certificate)"
                : V.lbCheck == "open" ? "none claimed (the run is open)"
                                      : (V.lbCheck + ", verified here").c_str());
  } else {
    std::printf("fail %s: %s\n", in.name.c_str(), V.why.c_str());
  }
  return V.pass ? 0 : 3;
}
