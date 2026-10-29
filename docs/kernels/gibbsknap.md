# gibbsknap — sum-product bounded knapsack

New code. (sum-product knapsack, Gibbs identity),
  (smoothed dual, escort marginals),. API in `gibbsknap.h`;
driver side in `src/solver/cg/Entropic.cpp` (`Ensemble`, `entropicBound`,
`entropicAscent`, `freezingOrder`).

## Recursion
Layer k (types 1..k) in log-space, loads exactly C:
A_k[C] = LSE_{t=0..min(m_k, C/w_k)} (A_{k−1}[C − t w_k] + s t p_k), A_0 = (0, −∞, …).
Each term is a distinct count of type k, so each count vector of types 1..k with load C is
counted exactly once. Cost O(c · Σ_k min(m_k, c/w_k)) per pass (the `ops` statistic counts the
terms; it is also the K of the floating-point remark).

**Why not binary splitting.** With chunks 1, 2, …, rest the counts of a type are the subset sums
of the chunks; for m = 4 (chunks 1, 2, 1) the counts 1 and 3 have two representations each. In
(max, +) only the best representation matters, so splitting is exact there (ssknap, fknap). In
(+, ×) every representation is a separate term, so those count vectors are counted twice and Φ is
overestimated. `test_gibbsknap` builds the split instance and shows Φ differs on 135 of the 199
random cases with some m ≥ 3 (exactly the cases where a count has two representations).

## Statistics of one forward pass
* log Φ over nonzero patterns: LSE over C ≥ 1 of A_n[C], plus the nonzero zero-load mass
  log(expm1(A_n[0])) (only with zero-weight types) — the empty pattern is removed without the
  cancellation of log(e^{log Z} − 1).
* Mean and variance of v = p·a: per load C the forward pass carries the conditional mean and
  central second moment, combined with the parallel-axis rule (no E[v²] − E[v]² cancellation).
* Entropy by the Gibbs identity H = log Φ − s E[v] (1).
* log(1 + Φ e^{−s}) (= s g_s) and log(1 + Φ) by log1p.

## Marginals (forward–backward)
Backward tables R_k[C] = log Σ over patterns on types k+1..n with load ≤ c − C of e^{s p·b},
R_n ≡ 0, R_{k−1}[C] = LSE_t (s t p_k + R_k[C + t w_k]). Then
Σ_a a_k e^{s v_a} = Σ_{t≥1} t Σ_C exp(A_{k−1}[C] + s t p_k + R_k[C + t w_k]) and E_{P_s}[a_k] is that
divided by Φ (the empty pattern contributes 0 to the numerator). For the cost-shifted ensemble on
A ∪ {0}: E_{P~}[a_k] = P~(A) E_{P_s}[a_k] with P~(A) = Φe^{−s}/(1 + Φe^{−s}) (the tilt is the same on A).

## Sampling
The final load C is drawn from the nonzero-pattern load distribution, then counts are drawn
backwards, t_k ∝ exp(A_{k−1}[C − t w_k] + s t p_k). This is exact sampling from P_s (forward
filtering, backward sampling). An empty draw (possible only at load 0 with zero-weight types) is
rejected and redrawn. RNG xoshiro256** seeded by splitmix64(seed); all samples of one call are
processed type by type, so a checkpointed table recomputes each segment once.

## Checkpointing
Above `max_table_bytes` (default 1 GiB) every 8th layer is stored and the layers in between are
recomputed per segment of 8 during the backward passes (time ×2, memory /8). The recomputation uses
the same step function and the same operation order, so a checkpointed run is bit-identical to a
full-table run (tested with forced spacings 3..7: forward statistics, marginals, samples).

## What is (not) rigorous
The kernel is double precision: bounds, gradients and samples only. The driver
rounds every bound by the margin (ops + 2)·u·(1 + |F|) (remark); certificates of CG
optimality always come from the integer kernels.
