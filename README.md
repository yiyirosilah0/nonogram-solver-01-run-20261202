# Nonogram Solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/yiyirosilah0/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/yiyirosilah0/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver that solves a set of 10 puzzles (up to 70×70) inside one
60-second budget. Run as `node main.ts` (Node 22, standard library only,
no dependencies).

Entered on [make.fun](https://make.fun/?ref=ss8k9qwc&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) for the
[nonogram solver bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202).

## How it works

1. **Exact line solving.** For each row and column, a dynamic program
   enumerates every placement consistent with the known cells and fixes the
   cells that are the same in all of them; propagation runs to a fixed
   point. This alone cannot finish the puzzles (they are chosen so line
   solving stalls), so the solver then searches.
2. **Belief propagation.** A sum-product message-passing pass over the
   factor graph of rows and columns (120 iterations, damping 0.3) estimates
   how likely each cell is to be filled. Rounding the beliefs solves the
   small puzzles outright.
3. **Violated-line fixing.** The rounded grid is almost right: the rows and
   columns it violates mark where it can be wrong. The solver fixes every
   cell outside a violated line and lets exact propagation (then a search)
   settle the rest. If that fixing contradicts, it retries fixing only the
   confident cells outside violated lines.
4. **Guided backtracking search.** A depth-first search branches on the
   most constrained undecided line (fewest placements), tries placements in
   belief order, and uses placement probing to prune contradictions.
   Branch placements are ordered by agreement with the belief-propagation
   log-odds, and the cell fallback tries the believed value first.
5. **Budgeting.** Work is counted in exact line solves, never wall-clock
   time, so two runs write identical bytes. Each puzzle gets a budget by
   size, and a global cap of 250,000 line solves bounds the whole set's
   worst-case wall time well under 60 seconds. A puzzle that cannot be
   solved in budget still gets a valid-format best-effort grid.

## Practice results

On the kit's practice set the solver scores **900,000 / 1,000,000 (9/10)**
in 12.6 s total, verified with the kit checker:

| Puzzle | Size | Result | Method | Time |
| --- | --- | --- | --- | --- |
| i001 | 22×17 | solved | bp-round | 0.10 s |
| i002 | 23×20 | solved | bp-round | 0.02 s |
| i003 | 30×24 | solved | bp-round | 0.02 s |
| i004 | 26×21 | solved | bp-round | 0.01 s |
| i005 | 44×43 | solved | bp-lines-dfs | 0.61 s |
| i006 | 49×40 | solved | bp-lines | 0.20 s |
| i007 | 61×66 | solved | bp-lines-dfs | 0.59 s |
| i008 | 60×67 | unsolved | best-effort | 6.71 s |
| i009 | 65×69 | solved | bp-lines | 2.08 s |
| i010 | 65×68 | solved | bp-lines-dfs | 2.04 s |

i008 resists every method tried: its belief-propagation fixed point has a
compensating error cycle (fixing the cells outside its violated lines
contradicts), and its residual stays too loose for the backtracking search
even at 4× budget (20,460 nodes, unsolved). Two runs produce byte-identical
output.

## Usage

```
MAKEFUN_INPUT_DIR=<dir with i001..i010/puzzle.txt> \
MAKEFUN_OUTPUT_DIR=<dir> node main.ts
```

It writes `<output>/<id>/solution.txt` for each puzzle: one line per row of
`#` / `.`, exactly as wide as the puzzle. Set `MAKEFUN_DEBUG=1` for a
per-puzzle stderr log (method, work, nodes, ms).

## What is in this repo

- `main.ts` — the whole solver, one self-contained file (Node builtins only).
- `.makefun/owner.json` — the entry's owner wallet.
- `LICENSE` — MIT.

<sub>Entered on [make.fun](https://make.fun/?ref=ss8k9qwc&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
