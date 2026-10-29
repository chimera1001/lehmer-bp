// Instance.cpp — derived quantities of the instance model.
#include "lbp/Instance.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>

namespace lbp {

int64_t Instance::totalDemand() const {
  return std::accumulate(d.begin(), d.end(), int64_t{0});
}

int64_t Instance::totalWeight() const {
  int64_t s = 0;
  for (size_t i = 0; i < w.size(); ++i) s += w[i] * d[i];
  return s;
}

int64_t Instance::nMax() const {
  std::vector<size_t> idx(w.size());
  std::iota(idx.begin(), idx.end(), size_t{0});
  std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return w[a] < w[b]; });
  int64_t load = 0, k = 0;
  for (size_t i : idx) {
    int64_t room = w[i] > 0 ? (c - load) / w[i] : d[i];   // zero weights: coarse relaxations
    int64_t take = std::min(room, d[i]);
    load += take * w[i];
    k += take;
    if (take < d[i]) break;
  }
  return k;
}

size_t aggregate(Instance &in) {
  std::map<int64_t, int64_t, std::greater<int64_t>> m;
  for (size_t i = 0; i < in.w.size(); ++i) m[in.w[i]] += in.d[i];
  const size_t before = in.w.size();
  in.w.clear();
  in.d.clear();
  for (const auto &kv : m) { in.w.push_back(kv.first); in.d.push_back(kv.second); }
  return before - in.w.size();
}

std::string classOf(const std::string &path) {
  static const std::pair<const char *, const char *> map[] = {
      {"Falkenauer_CSP/Falkenauer_U/", "Falkenauer U"}, {"Falkenauer_CSP/Falkenauer_T/", "Falkenauer T"},
      {"Scholl_CSP/Scholl_1/", "Scholl 1"},             {"Scholl_CSP/Scholl_2/", "Scholl 2"},
      {"Scholl_CSP/Scholl_3/", "Scholl 3"},             {"Waescher_CSP/", "Waescher"},
      {"Schwerin_CSP/Schwerin_1/", "Schwerin 1"},       {"Schwerin_CSP/Schwerin_2/", "Schwerin 2"},
      {"Hard28_CSP/", "Hard28"},                        {"Randomly_Generated_CSP/", "Random"},
      {"Irnich CSP/", "GI"},                            {"ANI_AI_CSP/ANI/", "ANI"},
      {"ANI_AI_CSP/AI/", "AI"}};
  for (const auto &kv : map)
    if (path.find(kv.first) != std::string::npos) return kv.second;
  return "";
}

bool KnownOptima::load(const std::string &csv, std::string *err) {
  std::ifstream f(csv);
  if (!f) { if (err) *err = "cannot open " + csv; return false; }
  std::string line;
  std::getline(f, line);   // folder,instance,bpplib_sheet,opt,best_lb,best_ub,status,comment,selected
  std::map<std::string, KnownOptimum> m;
  while (std::getline(f, line)) {
    std::vector<std::string> v;
    std::string cell;
    bool q = false;
    for (char ch : line) {   // commas inside quotes belong to the cell
      if (ch == '"') q = !q;
      else if (ch == ',' && !q) { v.push_back(cell); cell.clear(); }
      else if (ch != '\r') cell += ch;
    }
    v.push_back(cell);
    if (v.size() < 7) continue;
    KnownOptimum k;
    auto num = [](const std::string &x) { return x.empty() ? int64_t{-1} : static_cast<int64_t>(std::stoll(x)); };
    k.opt = num(v[3]);
    k.best_lb = num(v[4]);
    k.best_ub = num(v[5]);
    k.status = v[6];
    if (v.size() > 7) {   // "Expected OPT = X" (open AI / ANI instances: the generator's value)
      const size_t q = v[7].find("Expected OPT =");
      if (q != std::string::npos) k.expected = std::atoll(v[7].c_str() + q + 14);
    }
    m[v[1]] = k;
  }
  rows.assign(m.begin(), m.end());
  return true;
}

const KnownOptimum *KnownOptima::find(const std::string &instance) const {
  auto it = std::lower_bound(rows.begin(), rows.end(), instance,
                             [](const std::pair<std::string, KnownOptimum> &a, const std::string &b) { return a.first < b; });
  return it != rows.end() && it->first == instance ? &it->second : nullptr;
}

std::string defaultKnownOptimaPath() {
#ifdef LBP_REPO_DIR
  return std::string(LBP_REPO_DIR) + "/paper/known_optima.csv";
#else
  return "paper/known_optima.csv";
#endif
}

const char *toString(KsConfig k) { return k == KsConfig::Small ? "small" : "large"; }

KsConfig requiredKsConfig(const Instance &inst) {
  const int64_t k = std::max<int64_t>(1, inst.nMax());
  const int64_t lim = int64_t{1} << 31;  // Small iff c * N_max < 2^31
  return inst.c < (lim + k - 1) / k ? KsConfig::Small : KsConfig::Large;
}

}  // namespace lbp
