# Third-party code

Two knapsack codes of the solver come from their authors' original sources and were modified for this solver. Each file keeps the
original header and licence notice unchanged at the top, followed by a changelog block that lists every modification. They keep their
original notices and terms; they are not covered by the MIT licence of the rest of the repository.

| directory | code | authors | reference | notice |
|---|---|---|---|---|
| `combo/` | COMBO, the 0-1 knapsack algorithm with dynamic programming and strong bounds (combo.c, combo.h) | S. Martello, D. Pisinger, P. Toth (1997, revised 2002) | S. Martello, D. Pisinger, P. Toth, "Dynamic programming and strong bounds for the 0-1 knapsack problem", Management Science 45 (1999) 414–424 | "(c) copyright S.Martello, D.Pisinger, P.Toth. The code may only be used for academic or non-commercial purposes." |
| `bouknap/` | BOUKNAP, the minimal algorithm for the bounded knapsack problem (bouknap.c; bouknap.h is a new header for it) | D. Pisinger (1993, 1994, revised 1999) | D. Pisinger, "A minimal algorithm for the bounded knapsack problem", IPCO 1995, LNCS 920, 95–109 | "The algorithm may be used for academic, non-commercial purposes only." |

The modifications (see the changelog block of each file) give the codes a reentrant interface with explicit workspaces, the integer types
of `src/kernels/include/kstypes.h` with exact 128-bit products, a memory budget, K-best solutions, an incumbent callback, and replace
the original exits on errors by status codes; `bouknap_solve_split` (binary splitting of the bounded problem, solved by COMBO) is new.
Notes on both codes: `docs/kernels/combo.md`, `docs/kernels/bouknap.md`.

HiGHS (https://github.com/ERGO-Code/HiGHS, MIT licence) is not stored here: CMake fetches the tag v1.11.0 at configure time and checks its
commit.
