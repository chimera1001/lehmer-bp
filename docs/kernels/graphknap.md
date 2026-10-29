# graphknap — reduced-cost arc fixing on the layered knapsack graph

New kernel (no inherited source). the patterns with reduced cost <= β are
paths of the layered knapsack graph that survive the keep test F(v) + p_e + B(v') >= thr; for
π = w / M1 the test is "a path through e has load >= M1 - σ" (two bitset passes, exact integers).

- Arcs (i, u) -> (i + 1, u + k w_i), k = 0..m_i (k = 0 skip). Every bounded pattern is exactly one path.
- Value mode: F stored for all layers ((n + 1)(c + 1) stype), B as two rows; the test is applied to the
  arcs of layer i when B_{i+1} is known. The kept set is exactly the union of the passing paths.
- Load mode: reachability bitsets R_i (all layers) and completion rows Q_i (word-parallel shifts).
- reuse = 1 filters the previous call's graph (the driver's intersection over Π, members in order).
- Compression: vertices = source, endpoints of kept item arcs, terminal; skip chains of one load merged;
  ids topological. Its paths are the paths of the kept-arc subgraph (a superset of the passing paths in
  value mode; in load mode every kept path passes, since the last arc's test fixes the final load).
- Memory: arc mask Σ (m_i + 1)(c + 1) bits + F or R; estimate checked against mem_bytes (8 GiB default)
  before allocating; the compressed arc array is counted as it grows.
- Tests: tests/test_graphknap.c (both configurations): 12 000 random instances, kept arcs = brute force in
  value and load mode, reuse = brute force on the reduced graph, compressed paths = kept-arc paths,
  memory cap / bad input. Mutations of the keep test and of the skip-chain rule are caught (checked by hand).
