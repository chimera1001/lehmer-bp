// KernelLibs.h — the two kernel libraries linked into the driver.
//
// kstypes.h can be included with one configuration per translation unit only,
// so the driver never includes kernel headers here; per-configuration dispatch
// code lives in translation units compiled with -DKS_SMALL / -DKS_LARGE.
#pragma once

#include <cstdint>

extern "C" {
const char *ks_small_config_name(void);
uint32_t ks_small_type_bits(void);
const char *ks_large_config_name(void);
uint32_t ks_large_type_bits(void);
}
