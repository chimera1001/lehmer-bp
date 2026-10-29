/* ks_common.h — configuration probe shared by both kernel libraries.
 *
 * Compiled into ks_small (as ks_small_*) and ks_large (as ks_large_*).
 * The driver uses these to check at start-up that it links the two
 * libraries it expects (see lbp/include/lbp/KernelLibs.h).
 */
#ifndef KS_COMMON_H
#define KS_COMMON_H

#include "kstypes.h"

#ifdef __cplusplus
extern "C" {
#endif

/* "small" or "large" */
const char *KS_SYM(config_name)(void);
/* sizeof(itype), sizeof(ptype), sizeof(stype), sizeof(btype) in bits, packed
 * as 8-bit fields: itype | ptype<<8 | stype<<16 | btype<<24 */
uint32_t KS_SYM(type_bits)(void);

#ifdef __cplusplus
}
#endif
#endif /* KS_COMMON_H */
