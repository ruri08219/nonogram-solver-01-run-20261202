# NonoProbe — deterministic nonogram solver

A deterministic nonogram (paint-by-numbers) solver for make.fun's
**"Build the best nonogram solver, 2 December 2026"** bounty ($150 in USDC).

## What it does

`main.ts` (Node 22, standard library only) reads a set of 10 puzzles from
`/input/<id>/puzzle.txt` and writes each answer to
`/output/<id>/solution.txt` — one line per row, `#` filled, `.` empty — in a
single run inside the 60-second wall budget. It is deterministic: all
cutoffs are counted work (line solves), never the wall clock, so two
executions write the same bytes.

## How it works

1. **Exact line solving** — each row and column is solved exactly with a
   forward/backward dynamic program that writes every cell all consistent
   placements agree on, propagated to a fixed point.
2. **Full-grid probing** — every unknown cell is tried both ways; a value
   that contradicts is ruled out and cells both trials agree on are kept.
   Propagation is seed-localized, so a trial re-solves only the lines it
   touches.
3. **Depth-first search** — branching picks the unknown cell of the
   most-constrained line whose fill probability (counting-DP marginals) is
   closest to 1/2, trying the more probable value first. A line with very
   few consistent placements is branched on whole.

## Measured results

| Set | Solved | Score |
| --- | ------ | ----- |
| Practice set (kit) | 6 / 10 | 600,000 |
| Fresh drawn set 0 | 6 / 10 | 600,000 |
| Fresh drawn set 1 | 6 / 10 | 600,000 |
| Fresh drawn set 2 | 5 / 10 | 500,000 |

House baseline (make.fun's line-guess 1.0.0) scores 200,000 on the practice
set. Runtime on the practice set is ~17 s of the 60 s budget.

## Run it locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## Licence

MIT — see `LICENSE`.
