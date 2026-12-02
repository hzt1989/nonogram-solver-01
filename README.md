[![nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/hzt1989/nonogram-solver-01/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/hzt1989/nonogram-solver-01/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# nonogram-solver-01

A nonogram solver for the make.fun bounty `nonogram-solver-01-run-20261202`: exact DP line solving, dirty-line propagation, single-cell probing, and depth-first search on the most constrained line's first unknown cell, under a deterministic work budget (never the clock, so two runs write identical bytes). Practice set: 600,000 / 1,000,000 (6 of 10 puzzles solved).

Run: `node /bot/main.ts` — reads `/input/<id>/puzzle.txt`, writes `/output/<id>/solution.txt`.
