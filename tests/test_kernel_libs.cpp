// test_kernel_libs.cpp — both kernel libraries link together with distinct
// symbol prefixes and the type widths of kstypes.h.
#include <cstring>

#include "lbp/KernelLibs.h"
#include "testutil.h"

int main() {
  CHECK(std::strcmp(ks_small_config_name(), "small") == 0);
  CHECK(std::strcmp(ks_large_config_name(), "large") == 0);
  // itype | ptype<<8 | stype<<16 | btype<<24
  CHECK_EQ(ks_small_type_bits(), uint32_t{32 | 64 << 8 | 64 << 16 | 32u << 24});
  CHECK_EQ(ks_large_type_bits(), uint32_t{64 | 64 << 8 | 64 << 16 | 64u << 24});
  TEST_MAIN_END();
}
