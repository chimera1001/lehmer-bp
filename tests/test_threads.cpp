// test_threads.cpp — thread policy: defaults from the CPU affinity mask, OpenMP
// team size set explicitly (ctest runs this with OMP_NUM_THREADS=3 to check the
// override, and once more under `taskset -c 0-5` when taskset exists).
#include <omp.h>
#include <sched.h>
#include <unistd.h>

#include <cstdlib>

#include "lbp/Threads.h"
#include "testutil.h"

using namespace lbp;

int main() {
  cpu_set_t set;
  CPU_ZERO(&set);
  CHECK(sched_getaffinity(0, sizeof(set), &set) == 0);
  const int hw = CPU_COUNT(&set);
  std::printf("affinity CPUs = %d\n", hw);
  if (const char *e = std::getenv("LBP_EXPECT_CPUS")) CHECK_EQ(hw, std::atoi(e));
  CHECK_EQ(hardwareThreads(), hw);
  ThreadConfig d = defaultThreadConfig();
  CHECK_EQ(d.hardware, hw);
  CHECK(d.total() <= hw);
  CHECK_EQ(d.pricing, hw >= 4 ? 4 : hw);
  if (hw == 32) {
    CHECK_EQ(d.tree, 8);
    CHECK_EQ(d.pricing, 4);
  }
  ThreadConfig one = threadConfigForTotal(1);
  CHECK_EQ(one.tree, 1);
  CHECK_EQ(one.pricing, 1);
  ThreadConfig six = threadConfigForTotal(6);
  CHECK_EQ(six.pricing, 4);
  CHECK_EQ(six.tree, 1);

  // OMP_NUM_THREADS (3 under ctest) must not decide the team size.
  if (const char *e = std::getenv("OMP_NUM_THREADS")) std::printf("OMP_NUM_THREADS=%s\n", e);
  applyOpenMP(d);
  CHECK_EQ(omp_get_max_threads(), d.pricing);
  CHECK_EQ(omp_get_dynamic(), 0);
  int team = 0;
#pragma omp parallel
  {
#pragma omp single
    team = omp_get_num_threads();
  }
  CHECK_EQ(team, d.pricing);
  applyOpenMP(one);
  CHECK_EQ(omp_get_max_threads(), 1);
  TEST_MAIN_END();
}
