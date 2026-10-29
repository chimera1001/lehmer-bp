// Threads.h — thread-count policy (ENVIRONMENT.md "Threads and memory").
//
// Defaults are sized from the CPU affinity mask of the process
// (sched_getaffinity, so `taskset -c 0-7` gives 8), never from OMP_NUM_THREADS:
// tree workers x pricing threads = available CPUs, with 4 pricing threads per
// worker (8 x 4 on the unpinned 32-thread machine).
// The solver sets OpenMP thread counts explicitly via applyOpenMP().
#pragma once

#include <string>

namespace lbp {

struct ThreadConfig {
  int hardware = 1;       // CPUs in the affinity mask
  int tree = 1;           // std::thread tree workers
  int pricing = 1;        // OpenMP threads per worker
  bool deterministic = false;

  int total() const { return tree * pricing; }
  std::string describe() const;
};

int hardwareThreads();                   // CPU_COUNT(sched_getaffinity)
ThreadConfig defaultThreadConfig();      // from hardwareThreads()
// --threads N: pricing = min(4, N), tree = max(1, N / pricing).
ThreadConfig threadConfigForTotal(int total);
// Disables dynamic adjustment and sets the OpenMP team size to cfg.pricing,
// overriding whatever OMP_NUM_THREADS said. Call once per thread that opens
// parallel regions (OpenMP ICVs are per thread).
void applyOpenMP(const ThreadConfig &cfg);

}  // namespace lbp
