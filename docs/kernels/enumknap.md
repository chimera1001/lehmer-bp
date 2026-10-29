# enumknap — enumeration of the bounded-knapsack patterns above a threshold

New code (LBP, 2026-10-07), (the enumeration finish). Integer profits and weights, `kstypes.h`, both configurations, no global state.

**Problem.** E = {x: 0 ≤ x_i ≤ m_i, w·x ≤ c, x ≠ 0, hard rules, p·x + Σ_{terms hit} v_t ≥ thr}. Terms: pair value
(x_i, x_j ≥ 1), count value (x_i ≥ k), apart and together rules (Ryan–Foster, node branching rows).

**Search.** Depth first over positions; counts from the largest down; a subtree is entered iff
value + Σ_{unresolved value terms} max(v, 0) + bound(remaining types, remaining capacity) ≥ thr.
Two bounds:
- *DP bound* (default when (n+1)(c+1) ≤ 2^23 cells): F_t(r) = exact bounded-knapsack value of positions t.. at
  capacity r, built once per call (binary chunks, 0/1 style). The order is free, so the types occurring in a term
  come first (their terms resolve at the top; the optimistic Σ max(v, 0) vanishes below).
- *Dantzig bound* (otherwise): positions in p/w order, prefix sums + binary search, products in __int128; on a
  p > 0 position without terms the bound is non-increasing in the count, so the count loop stops at the first cut.

Correctness: the bound dominates every completion (both the DP value and the Dantzig value are upper bounds of the
item part; the term part is bounded by the decided values plus Σ max(v, 0) of the undecided ones), so every pattern
of E passes every test on its path and is emitted exactly once (each leaf is one count vector).

**Why the DP bound.** At an optimal dual of a bin-packing node all ratios p_i / w_i are close to 1/c; the Dantzig
bound is then ≈ 1 for almost every partial pattern, and the search explored 2.5·10^6 nodes for 400 patterns
(Hard28 BPP359, 8 s). A positive count-row dual of 0.5 resolved at the bottom of the ratio order made every
subtree pass (1.4·10^9 nodes in 10 s, BPP_1000_750_0.1_0.8_0). With the DP bound and term types first both cost
< 0.05 s.

**Verification.** (a) brute force in `tests/test_enumknap.c` (exhaustive enumeration); (b) 12 000 random
instances with random terms and thresholds + 3 000 pricing-shaped instances (2^30-scaled duals, thresholds at
2^30 (1 − β) − N_max, β ∈ {0, 0.02, 0.05}), each with both bounds, both configurations: the emitted set equals the
brute-force set, every emitted pattern is valid with its value, no duplicates, deterministic order; cap,
callback stop, node limit, bad input, overflow (105 595 checks per configuration). (c) No paper benchmark exists
for this kernel; its use on BPPLIB nodes is logged per node in `nodes.csv` (`t_enum_kernel_s`, `enum_size`,
`enum_verdict`) and at the root in `bp.csv` (`enum_root_*`).
