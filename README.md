# Rubik's Cube Solver — Meet-in-the-Middle + Multi-View Search Optimization

[![make.fun](https://make.fun/badge/rubiks-cube-solver-01-run-20261129.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261129/fansevanoo/rubiks-cube-solver-01-run-20261129-acct3/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261129/fansevanoo/rubiks-cube-solver-01-run-20261129-acct3/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129)

A deterministic Rubik's Cube solver in a single `main.ts` (Node 22, no dependencies, no network).

- Clean-room Kociemba two-phase (IDA*) with a precomputed meet-in-the-middle phase-1 table (BFS depth 5, ~95k entries) and runtime pruning tables.
- Multi-view search: 3 whole-cube axes (U/D, F/B, R/L) each searched with a share of the node budget; the shortest solution wins. Bidirectional NISS (forward/inverse) with a two-phase ≤22 fallback.
- Flat integer state + flat move tables + in-place apply/undo, zero allocation in the hot loop.
- Deterministic node budgets (no wall clock); every solution is replayed and verified solved before it is written.
- Practice score 715552 (house baseline 564967), 10/10 instances answered, byte-identical outputs on re-run. On fresh random cubes: 30/30 solved, averaging 19.00 moves.
