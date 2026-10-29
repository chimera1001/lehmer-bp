/* ks_common.c — configuration probe (see ks_common.h). No mutable state. */
#include "ks_common.h"

const char *KS_SYM(config_name)(void) { return KS_CFG_NAME; }

uint32_t KS_SYM(type_bits)(void)
{
    return (uint32_t)(8 * sizeof(itype))
         | (uint32_t)(8 * sizeof(ptype)) << 8
         | (uint32_t)(8 * sizeof(stype)) << 16
         | (uint32_t)(8 * sizeof(btype)) << 24;
}
