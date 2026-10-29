# ssknap — notes

New kernel (not derived from an inherited source): bounded knapsack DP over **all**
capacities with `double` profits, for the suddency heuristics SS-s,
the Lehmer bound M_s and filters. The only integer-weight kernel allowed to use
double profits: no pricing certificate depends on it.

## Problem and order
`f[C] = max { Σ p_i x_i: Σ w_i x_i ≤ C, 0 ≤ x_i ≤ m_i }` for every `0 ≤ C ≤ c`, and for
every C an optimal pattern under the order
1. larger profit, 2. larger load, 3. lexicographically larger non-increasing weight sequence
(needed for SS-∞ = FFD, Theorem 2).

Pre-processing: x = 0 for m ≤ 0, p < 0 or w > c; x = m for w = 0 (they extend the
weight sequence, so they are always taken); m capped at ⌊c/w⌋; items with p = 0 are
**kept** (at large s the small items' profits underflow to 0, and FFD still packs them —
dropping them would break Theorem 2).

## DP and tie-breaking
Item types are processed in non-decreasing weight (ties by input index). For every C
the DP keeps a triple (profit P, load L, copies K of the current type) and replaces the
incumbent by a candidate iff `(p, l, k) > (P, L, K)` lexicographically.
*Why this gives the lex-largest pattern:* when type i (the largest so far) is processed,
two patterns that tie on profit and load are compared at their largest elements first;
the one with more copies of type i has w_i at a position where the other has a smaller
weight, so it is lexicographically larger; with equal copies the comparison continues
on the remainder, which the previous stage already optimized at the same residual
capacity. The order is invariant under adding the same vector to both candidates, so
the sequential 0/1 DP over binary chunks of one type computes the exact maximum
(chunk sets that give the same count give the same candidate).

## Variants (both exact; `ssknap_set_variant`)
| variant | time | backtracking memory |
|---|---|---|
| `SSKNAP_SPLIT` (default) | O(c · Σᵢ (⌊log₂ mᵢ⌋+1)) | (c+1) · Σᵢ (⌊log₂ mᵢ⌋+1) **bits** (one "take" bit per chunk and capacity) |
| `SSKNAP_QUEUE` | O(n c) (monotone deque per residue class mod wᵢ) | (c+1) · n int32 counts |
Measured (` <ts>/ssknap_variants.csv`, n = 100 types, p = w²):

| c | m ≤ 1 | m ≤ 3 | m ≤ 10 | m ≤ 100 |
|---|---|---|---|---|
| 10³ split / queue (ms) | 0.20 / 0.97 | 0.32 / 0.90 | 0.44 / 0.89 | 0.41 / 0.88 |
| 10⁴ | 1.6 / 8.2 | 2.3 / 7.7 | 3.4 / 8.0 | 3.4 / 7.8 |
| 10⁵ | 17 / 74 | 24 / 70 | 35 / 72 | 37 / 72 |
| 10⁶ | 184 / 738 | 271 / 697 | 336 / 695 | 403 / 701 |
Split is faster at every size with m ≤ 100 (the largest BPP demand is 53, Random set; ≤ 38 elsewhere) and uses
32× less backtracking memory at m = 1; it is the default. The queue variant stays for
differential testing; its key `oP[t] − t·p` is evaluated in long double, so its tie
decisions can differ from split's only through rounding (never observed with integral
or s = 1 profits in the tests).

## Other entry points
`ssknap_solve` = table + backtrack at c. `ssknap_subsetsum`: bitset of exactly reachable
loads (binary chunks, shift-or, O(c Σ log m / 64)); used to check s = 1.

## Numerical range
Profits are passed scale-free by the callers: p_i = (w_i / w_max)^s with w_max the
largest residual weight (keeps the largest item at 1). For very large s the small items
underflow to 0; ties are then resolved by load, which differs from the lex rule, so the
SS-∞ = FFD identity needs s·ln(w_max/w_min) < ~700 in double (Theorem 2 test: c ≤ 40). SS-∞
itself is computed by FFD (Theorem 2), not by ssknap.
