// KsNamespace.h — wraps kernel headers in a per-configuration namespace.
//
// The kernel structs (combo_item, ...) have the same C name but different
// layouts in KS_SMALL and KS_LARGE. A C++ wrapper that instantiates templates
// over them (std::vector<combo_item>) in both configurations would violate the
// one-definition rule: the linker keeps one instantiation for both (observed in
// heap overflow because the large wrapper used 24-byte small items).
// Including the kernel headers inside a per-configuration namespace makes the
// types distinct; the extern "C" functions keep their (KS_SYM-prefixed) names.
// Include <stddef.h> and <stdint.h> before KS_NAMESPACE_BEGIN.
#pragma once

#if defined(KS_SMALL)
#define KS_NAMESPACE lbp_ks_small
#define LBP_KFN(name) name##Small
#elif defined(KS_LARGE)
#define KS_NAMESPACE lbp_ks_large
#define LBP_KFN(name) name##Large
#else
#error "define KS_SMALL or KS_LARGE"
#endif
#define KS_NAMESPACE_BEGIN namespace KS_NAMESPACE {
#define KS_NAMESPACE_END }
