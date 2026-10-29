// test_io_all.cpp — reads every benchmark file with the production readers and
// checks the per-folder counts recorded in
#include <filesystem>
#include <map>
#include <string>

#include "lbp/Readers.h"
#include "testutil.h"

namespace fs = std::filesystem;
using namespace lbp;

int main() {
  const fs::path B = LBP_BENCH_DIR;
  // folder (relative to Benchmarks/) -> number of instance files
  const std::map<std::string, size_t> csp = {
      {"BPP_Benchmarks/ANI_AI_CSP/AI", 250},          {"BPP_Benchmarks/ANI_AI_CSP/ANI", 250},
      {"BPP_Benchmarks/Falkenauer_CSP/Falkenauer_T", 80}, {"BPP_Benchmarks/Falkenauer_CSP/Falkenauer_U", 80},
      {"BPP_Benchmarks/Hard28_CSP", 28},              {"BPP_Benchmarks/Irnich CSP", 240},
      {"BPP_Benchmarks/Randomly_Generated_CSP", 3840}, {"BPP_Benchmarks/Scholl_CSP/Scholl_1", 720},
      {"BPP_Benchmarks/Scholl_CSP/Scholl_2", 480},    {"BPP_Benchmarks/Scholl_CSP/Scholl_3", 10},
      {"BPP_Benchmarks/Schwerin_CSP/Schwerin_1", 100}, {"BPP_Benchmarks/Schwerin_CSP/Schwerin_2", 100},
      {"BPP_Benchmarks/Waescher_CSP", 17},
  };
  const std::map<std::string, size_t> kp = {
  };
  std::string err;
  size_t totalCsp = 0, totalKp = 0;
  for (const auto &[dir, expect] : csp) {
    size_t files = 0;
    for (const auto &e : fs::directory_iterator(B / dir)) {
      if (!e.is_regular_file()) continue;
      Instance in;
      bool ok = readCsp(e.path().string(), in, &err);
      if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
      CHECK(ok);
      ++files;
    }
    if (files != expect) std::fprintf(stderr, "%s: %zu files\n", dir.c_str(), files);
    CHECK_EQ(files, expect);
    totalCsp += files;
  }
  for (const auto &[dir, expect] : kp) {
    size_t files = 0;
    for (const auto &e : fs::directory_iterator(B / dir)) {
      if (!e.is_regular_file() || e.path().extension() != ".csv") continue;
      std::vector<KnapsackInstance> v;
      bool ok = readPisinger(e.path().string(), v, &err);
      if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
      CHECK(ok);
      CHECK_EQ(v.size(), size_t{100});
      totalKp += v.size();
      ++files;
    }
    CHECK_EQ(files, expect);
  }
  std::printf("read %zu CSP files and %zu knapsack instances\n", totalCsp, totalKp);
  TEST_MAIN_END();
}
