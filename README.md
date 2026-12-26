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
optimal by the program's own exact search. A transposition table (largest
remaining budget already explored per board) and early abandonment of
children whose partition bound already exceeds the current IDA* bound keep
the search small without hiding any shorter solution. The depth-first
search is generated as unrolled Python source at start-up, one
straight-line handler per tile, purely to avoid per-node loop overhead.

Each group table is indexed by the five group-tile positions packed as
nibbles (16^5 = 1,048,576 entries); `tables.txt` holds the nine tables
lzma-compressed and base64-encoded, unpacked once per run.

## Running

The program reads the single `/input/<id>.in` file and writes
`/output/<id>.out` when `/input` is present. Without `/input` it reads
boards from stdin and writes answers to stdout, so the brief's sample
works locally:

```
printf '2 3 7 4\n1 5 0 8\n9 6 10 12\n13 14 11 15\n' | python3 -P -s main.py
# 9
```

A file holds one or more boards back to back, 16 integers each; one
optimal move count is written per board, in order.
