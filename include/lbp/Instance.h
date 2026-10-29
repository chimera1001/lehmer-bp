// Instance.h — instance model shared by the readers and the driver.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace lbp {

// Cutting-stock instance I = (n, c, w, d): n distinct item types, capacity c,
// weights 0 < w_i <= c, demands d_i >= 1. Weights are kept in
// file order (all BPPLIB files list them in non-increasing order).
struct Instance {
  std::string name;  // file stem
  std::string path;  // path the instance was read from (may be empty)
  std::string cls;   // BPPLIB class (classOf(path)), e.g. "Falkenauer U", "Hard28", "GI"
  int64_t opt = -1;  // published optimum, -1 = none
  // BPPLIB's best bounds and, for open instances, the generator's expected optimum ("Expected OPT = X"), -1 = none
  int64_t best_lb = -1, best_ub = -1, opt_expected = -1;
  // where opt comes from: "bpplib" (known_optima.csv) or "construction" (AI: L1, ANI: L1 + 1), "" = none
  std::string opt_source;
  int64_t c = 0;
  std::vector<int64_t> w;
  std::vector<int64_t> d;

  size_t n() const { return w.size(); }
  int64_t totalDemand() const;  // D = sum d_i
  int64_t totalWeight() const;  // W = sum d_i w_i
  // N_max = max{k : sum of the k smallest weights (with multiplicity) <= c},
  // the exact maximum number of items in a pattern. Used in
  // the scaling lemma and the kernel configuration rule.
  int64_t nMax() const;
};

// Merges equal weights (summing demands) and sorts the types by non-increasing
// weight (BPP -> CSP). Returns the number of types removed by merging.
size_t aggregate(Instance &);

// BPPLIB class from a path under Benchmarks/BPP_Benchmarks:
// Falkenauer U/T, Scholl 1/2/3, Waescher, Schwerin 1/2, Hard28, Random, GI, ANI, AI;
// "" if the path is not recognised.
std::string classOf(const std::string &path);


struct KnownOptimum {
  int64_t opt = -1, best_lb = -1, best_ub = -1, expected = -1;
  std::string status;   // e.g. "Solved", "Open"
};
struct KnownOptima {
  std::vector<std::pair<std::string, KnownOptimum>> rows;   // sorted by instance name
  bool load(const std::string &csv, std::string *err);
  const KnownOptimum *find(const std::string &instance) const;
};
// default location of known_optima.csv (from the build's repository path)
std::string defaultKnownOptimaPath();

enum class KsConfig { Small, Large };
const char *toString(KsConfig k);
// c * N_max < 2^31 -> Small, else Large.
KsConfig requiredKsConfig(const Instance &inst);

// One 0/1 knapsack instance of Pisinger's benchmark files.
struct KnapsackInstance {
  std::string name;  // e.g. knapPI_1_50_1000_1
  int64_t c = 0;
  int64_t z = 0;        // optimum reported in the file
  double time = 0.0;    // combo time reported in the file (s)
  std::vector<int64_t> p, w;
  std::vector<uint8_t> x;  // optimal solution reported in the file

  size_t n() const { return w.size(); }
};

}  // namespace lbp
