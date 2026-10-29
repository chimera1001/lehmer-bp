// Threads.cpp — thread-count policy (see Threads.h).
#include "lbp/Threads.h"

#include <omp.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>

namespace lbp {

int hardwareThreads() {
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) {
    int n = CPU_COUNT(&set);
    if (n > 0) return n;
  }
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  return n > 0 ? static_cast<int>(n) : 1;
}

ThreadConfig threadConfigForTotal(int total) {
  ThreadConfig cfg;
  cfg.hardware = hardwareThreads();
  total = std::max(1, total);
  cfg.pricing = std::min(4, total);
  cfg.tree = std::max(1, total / cfg.pricing);
  return cfg;
}

ThreadConfig defaultThreadConfig() { return threadConfigForTotal(hardwareThreads()); }

void applyOpenMP(const ThreadConfig &cfg) {
  omp_set_dynamic(0);
  omp_set_num_threads(std::max(1, cfg.pricing));
}

std::string ThreadConfig::describe() const {
  return "hardware=" + std::to_string(hardware) + " tree=" + std::to_string(tree) +
         " pricing=" + std::to_string(pricing) + " deterministic=" + (deterministic ? "1" : "0");
}

}  // namespace lbp
