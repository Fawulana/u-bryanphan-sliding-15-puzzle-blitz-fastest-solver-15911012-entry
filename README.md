# Sliding 15-Puzzle Blitz: Fastest Solver

[![make.fun · u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun/c/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/Fawulana/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012-entry/rank.svg)](https://make.fun/c/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/Fawulana/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012-entry/reward.svg)](https://make.fun/c/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

A Python 3 program (standard library only, no network, deterministic) that
finds the provably fewest tile slides for each 4x4 sliding 15-puzzle board
in the input file, as fast as it can.

## How it works

The 15 tiles are split three different ways into three disjoint groups of
five tiles. For each group, `tables.txt` holds a pattern database table
computed beforehand by 0-1 BFS in the abstract space that tracks only the
positions of the group's five tiles: sliding a group tile costs 1, sliding
any other tile costs 0. A table entry is the fewest group-tile moves that
bring those five tiles home, whatever the other tiles do. Because the
groups of a partition are disjoint and every real move slides a tile of
exactly one group, the sum of the three table values for a partition is a
lower bound on the moves still needed. Reflecting the board across its
main diagonal maps the goal to itself and turns each partition into a
different partition whose tables are the same tables read at transposed
positions, giving a second lower bound per partition for free.

The search is IDA* (iterative-deepening A*) guided by the maximum of the
six resulting lower bounds. The bound never overshoots the true distance,
so an answer is only reported once a search at that bound has reached the
goal and every smaller bound has been exhausted: every answer is proven
optimal by the program's own exact search. A transposition table records,
only after a board's subtree has been explored to exhaustion, a proven
lower bound on that board's remaining distance; a pruned revisit reports
a candidate bound derived from that record, so pruning can neither hide a
shorter solution nor push the next IDA* bound past the optimum. Early
abandonment of children whose partition bound already exceeds the current
IDA* bound likewise reports that partition bound as a candidate. The
depth-first search is generated as unrolled Python source at start-up,
one straight-line handler per tile that applies the move and recurses
directly, purely to avoid per-node loop and call overhead.

Boards with Manhattan distance at most 21 are first attempted with an
exact Manhattan-guided IDA* under a fixed budget of 8,000 search nodes
(a node count, never a clock); boards it finishes need no tables, and a
board that exhausts the budget is re-solved by the pattern-database
search. The program is fully deterministic: no clock, no randomness, no
hash-order dependence, and no time-based cutoff anywhere, so the same
input always produces byte-identical output regardless of machine speed.

Each group table is indexed by the five group-tile positions packed as
nibbles (16^5 = 1,048,576 entries); `tables.txt` holds the nine tables
lzma-compressed and base64-encoded, unpacked once per run.

## Running

The program reads the single input file from `MAKEFUN_INPUT_DIR` (or
`/input`) and writes the matching file in `MAKEFUN_OUTPUT_DIR` (or
`/output`) when such a directory holds an `.in` file. Otherwise it reads
boards from stdin and writes answers to stdout, so the brief's sample
works locally:

```
printf '2 3 7 4\n1 5 0 8\n9 6 10 12\n13 14 11 15\n' | python3 -P -s main.py
# 9
```

A file holds one or more boards back to back, 16 integers each; one
optimal move count is written per board, in order.
