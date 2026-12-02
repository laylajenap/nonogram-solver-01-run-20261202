# Nonogram solver

Original solver for make.fun `nonogram-solver-01-run-20261202`, written from
scratch for this competition (Node 22, erasable TypeScript, no dependencies,
no network).

## How it works

1. **Exact line solving.** Each row and column is solved by forward/backward
   dynamic programming over block placements: a cell is forced when every
   placement consistent with the known cells agrees on it. Rows and columns
   are iterated to a fixed point, only re-solving lines whose crossing lines
   changed.
2. **Probing at the root.** Every unknown cell is tried filled and empty;
   a value that contradicts is ruled out, and cells both trials agree on
   are kept. This repeats until a full pass moves nothing.
3. **Deterministic search.** At a stuck node the solver counts consistent
   placements per line (saturating DP count) and branches over all placements
   of the most constrained line when its domain is small (≤ 8), otherwise
   over one cell of the line with the fewest unknown cells, filled first.
   Deep nodes settle with a sampled probe (160 trials spread by a
   deterministic hash of cell and depth) instead of a full probe pass, which
   keeps them ~25x cheaper. The search is cut off by counted work (DP steps),
   never by the wall clock, so two runs produce byte-identical output.

## Run

```sh
node main.ts   # reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt
```

`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the input/output roots
for local runs.

## Files

- `main.ts` — the whole solver
- `LICENSE` — MIT
- `.makefun/owner.json` — make.fun claim file
