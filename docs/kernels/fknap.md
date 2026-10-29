# fknap — forbidden-aware bounded knapsack

New code (no inherited source). API in `fknap.h`.

## Problem
max p·x s.t. w·x ≤ c, 0 ≤ x_i ≤ m_i integer, x ∉ F (F = `nforbid` count vectors over
the caller's n items; equality as vectors). Optionally the `kbest` best distinct
non-forbidden vectors.

## Algorithm
* **Types and stages.** Items with m_i > 0, w_i ≤ c (and, in the first run, p_i > 0) become
  types, m_i capped at ⌊c/w_i⌋, sorted by non-increasing p/w (exact cross-multiplication;
  zero-weight positive-profit types first, non-positive zero-weight types last). Each type is
  split into binary chunks 1, 2, 4, …, rest; chunk j adds (t_j·w, t_j·p) of one type.
  A *state* after stage j is a partial pattern on chunks 0..j (0/1 per chunk).
* **Table.** The weight-indexed DP table is kept sparsely: a list sorted by weight; each
  weight holds ≤ K states, sorted by profit, pairwise distinct as count vectors.
  K = |F| + max(kbest, 1).
* **Stage j (merge).** Candidates at weight W are the states of weight W (chunk not taken)
  and the states of weight W − t_j w shifted by the chunk (taken). Scanning weights in
  increasing order, a min-heap holds the K largest profits kept so far (= the running
  "K-th best profit at weights < W"). At weight W the candidates are taken by decreasing
  profit; a candidate is dropped if (a) the heap is full and its profit ≤ the heap minimum
  (**cross-weight K-dominance**), (b) the group already holds K states (**same-weight
  K-dominance**), or (c) it equals, as a count vector, a state already kept at W
  (**distinctness**: equal profit and equal 64-bit hash → full comparison of the vectors,
  rebuilt from the histories).
* **Bound pruning.** After the merge, with LB_K = the K-th largest profit of the list
  (the heap minimum when the list has ≥ K states), a state (W, P) is removed if
  P + U_j(c − W) < LB_K, where U_j is the Dantzig bound of the remaining chunks
  (⌊(c − W)·p_r / w_r⌋ for the next type r, capped by the sum of the remaining positive
  chunk profits).
* **Histories.** "Parent pointer + delta": node = (chunk, parent); mark & compact garbage
  collection when the node count doubles (≥ 2²⁰). Memory O(K·|list| + live nodes).
* **Final scan.** All states of the last list, by (profit desc, weight asc); each vector is
  rebuilt and looked up in the forbidden set (hash, then full comparison); the first
  max(kbest, 1) non-forbidden ones are returned.

## Correctness
Write S ⪯ T ("T dominates S") when w(T) ≤ w(S) and p(T) ≥ p(S).

**Lemma 1 (the dropping rules are instances of).** When a state S of weight W is
dropped at stage j, there are K states kept at stage j, pairwise distinct as count vectors,
each dominating S:
* rule (a): the K heap profits belong to K kept states of weight < W with profit ≥ p(S).
  They are pairwise distinct: states of different weights differ as vectors, states of the
  same weight are distinct by construction (rule (c));
* rule (b): the K states kept at W have profit ≥ p(S) (candidates are taken by decreasing
  profit) and weight W;
* rule (c): S equals a kept state T as a vector; this is not a K-dominance step but S and T
  are the same partial pattern, so every completion of S is a completion of T and nothing is
  lost (the theorem's "distinct states" are vectors, not chunk selections).
  requires exactly this: "never discard a state because of a state at a different
weight unless that other weight has K states of profit ≥ P and weight ≤ W". The heap
implements the weaker union form "the weights ≤ W together hold K kept states with profit
≥ P"; the proof of only uses that there are K pairwise-distinct kept states
S_1..S_K with w(S_r) ≤ w(S) and p(S_r) ≥ p(S), not that they share one weight, so the union
form is covered. Applying the rule at every chunk is also
covered: the theorem is stated for an arbitrary stage.

**Lemma 2 (bound pruning).** If P + U_j(c − W) < LB_K then every completion S + E has profit
< LB_K, while the K kept states realising LB_K are K pairwise-distinct complete patterns with
profit ≥ LB_K (every state is itself a feasible pattern: the empty completion). At most
|F| = K − max(kbest,1) of them are forbidden, so at least max(kbest,1) non-forbidden patterns
beat every completion of S; S is not needed for the answer.

**Chunks and distinctness.** A completion E of a state after stage j uses only chunks > j.
Two chunk selections S, S′ with the same count vector differ only in the *rest* chunk of a
type (the sums of 1, 2, …, 2^k are unique), and the rest chunk is the last chunk of its type,
so E contains no chunk of that type and S + E, S′ + E are both valid chunk selections with the
same vector. Hence rule (c) never removes a vector that only S could complete. For the
proof of: if S is dropped and S_1..S_K dominate it, the patterns S_r + E are
feasible (weight ≤ w(S + E) ≤ c; the counts respect m_i because the per-type chunks of S_r
and E are disjoint and sum to at most m_i), pairwise distinct, and have profit ≥ p(S + E).

**Theorem (what fknap returns).** For kbest ≤ 1 the returned pattern is a best
non-forbidden pattern.
For kbest ≥ 2, K = |F| + kbest: an induction identical to the theorem's shows that the final
list contains a realisation of the top-K values of A (the K-best DP result); deleting the at
most |F| forbidden vectors from a top-K realisation leaves the top-kbest values of A \ F
(if v_i ≤ r_K, the K-th value, the ≥ kbest remaining entries are all ≥ r_K ≥ v_i; if v_i > r_K
the pattern is in every top-K realisation). Tested against enumeration (`test_fknap`).

**Non-positive profits.** The first run omits items with p_i ≤ 0. A pattern b using such
items has p(b) ≤ p(b|R) (b|R = b without them), and b|R is a feasible pattern of the first
run. If b|R ∉ F then p(b) ≤ the restricted optimum v_r. So the full optimum can exceed v_r only
if some feasible forbidden f without non-positive items has p(f) > v_r; fknap reruns with all
items exactly in that case (or when the first run found fewer than max(kbest,1) patterns).
This is exact for kbest ≤ 1. (The rule "rerun when the restricted run returns
nothing non-forbidden" misses the case f ∈ F, b = f + one zero-profit item, p(b) = p(f) > v_r:
in LBP zero duals are frequent, so the stronger trigger is implemented.)
For kbest ≥ 2 equal-value duplicates through zero-profit items are not enumerated unless the
rerun is triggered; with nforbid = 0 there is never a rerun (vectors over items with p > 0,
as in combo/bouknap; zero-weight items, however, are ordinary types with all counts).

**Branch-and-bound fallback (`fknap_bb`).** DFS over the types (same order), counts from the
largest down; prune when P + Dantzig(remaining) ≤ incumbent; a leaf is accepted only if it is
not forbidden. The Dantzig bound bounds every pattern in the subtree, forbidden or not, so
pruning is exact; all items take part (no p ≤ 0 rule). Used when nforbid > 64 and kbest ≤ 1.

## Cost
O(K · Σ_j |list_j|) merge work plus hashing; |list| ≤ K·(distinct weights) ≤ K(c+1). With K = 1
and no forbids it is the classical sparse (Pareto) DP with bound pruning, the "standard DP" of
the theorem's cost statement. Memory budget (default 2 GiB) on states + histories → KS_LIMIT.
