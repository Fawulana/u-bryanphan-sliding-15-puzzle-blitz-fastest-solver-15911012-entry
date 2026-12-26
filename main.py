"""Optimal 15-puzzle solver: IDA* guided by additive pattern databases.

Method
------
The 15 tiles are split three different ways into three disjoint groups of
five tiles (PARTITIONS below).  For each group, tables.txt holds a pattern
database (PDB) table computed beforehand: the entry for an abstract state
(the positions of the group's five tiles) is the fewest moves of group
tiles needed to bring those five tiles home, whatever the other tiles and
the blank do.  Because the three groups of a partition are disjoint and
every real move slides a tile of exactly one group, the sum of the three
table values is a lower bound on the number of moves still needed.
Reflecting the board across its main diagonal maps the goal to itself and
turns each partition into a different partition whose group tables are the
same tables read at transposed positions, giving a second lower bound per
partition for free.  The search heuristic is the maximum of the resulting
six lower bounds; it never overshoots the true distance.

The search is IDA* (iterative-deepening A*): a depth-first search bounded
by f = moves made + heuristic, repeated with the bound raised to the
smallest f that exceeded the previous bound (adjusted to the parity the
blank colour forces on any solution length).  Every candidate bound the
search reports is a proven lower bound on the true optimum -- an
early-abandoned child reports g + 1 + (one partition bound), and a child
pruned by the transposition table reports g + old + 2 where old is a
proven lower bound recorded for that board (see below) -- so the bound
never jumps over the optimum, and a goal reached at a given bound proves
that bound optimal: every smaller bound has been exhausted.

The transposition table maps a packed board code to a number `old` with
the proven meaning "this board needs more than `old` further moves".  An
entry is written only after the board's subtree has been explored to
exhaustion at the current bound (never on entry, so an aborted search
leaves no false entry), and it records the strongest such bound the
exploration proved: the remaining budget it failed within, or one less
than the smallest candidate bound its children reported, whichever is
larger.  A revisit whose remaining budget does not exceed `old` is
pruned and reports the candidate bound above, so pruning can neither hide
a shorter solution nor inflate the next bound past the optimum.

Boards whose Manhattan distance is at most 21 are first attempted with a
plain Manhattan-guided IDA* under a fixed node budget (8,000 nodes, a
count of search nodes, not a time limit).  That search is itself exact,
so a board it finishes is answered optimally without unpacking the
tables; a board that exhausts the budget falls through to the PDB search
below, which re-solves it from scratch.  The gate and the budget depend
only on the input board, so the path taken is the same on every run.

Determinism: the program uses no clock, no randomness, and no iteration
order that can vary between runs (the transposition table is only looked
up by key, never iterated; input file names are sorted).  Same input,
byte-identical output, regardless of machine speed.  There is no
wall-clock cutoff anywhere: a search always runs to its proven optimum.

Speed: the depth-first search is generated as unrolled Python source at
start-up, one straight-line handler per tile that applies the move,
updates the six partition bounds in place, checks each bound against the
IDA* limit as soon as it is updated (early abandonment), and recurses
directly -- one function call per search node, no per-node loops over
groups.  The generated code is a direct transcription of the search
described above.  Tables are unpacked once per run, and only if some
board actually needs them.

Table layout: a group table is indexed by the five group-tile positions
packed as nibbles, pos[tile0] | pos[tile1]<<4 | ... | pos[tile4]<<20, so
it has 16**5 = 1048576 entries.  tables.txt holds the nine tables (three
partitions x three groups), each lzma-compressed and base64-encoded, one
per line.

Input/output: reads the single input file from MAKEFUN_INPUT_DIR (or
/input) and writes the matching file in MAKEFUN_OUTPUT_DIR (or /output)
when such a directory holds an .in file; otherwise reads boards from
stdin and writes answers to stdout (for the brief's sample).  A file
holds one or more boards back to back, 16 integers each; one optimal
move count is written per board, in order.
"""

import gc
import os
import sys

# Three partitions of the 15 tiles into disjoint groups of five.  Each
# partition is deliberately asymmetric so that its transpose (below) is a
# genuinely different partition.
PARTITIONS = (
    ((1, 2, 3, 6, 7), (4, 8, 11, 12, 15), (5, 9, 10, 13, 14)),
    ((1, 5, 9, 13, 14), (2, 6, 10, 11, 15), (3, 4, 7, 8, 12)),
    ((2, 3, 4, 7, 8), (1, 5, 6, 9, 13), (10, 11, 12, 14, 15)),
)

# TRANSPOSE[cell] = cell reflected across the main diagonal.
TRANSPOSE = tuple((c % 4) * 4 + c // 4 for c in range(16))

# TRANSPOSE_DELTA[blank * 16 + cell] = TRANSPOSE[blank] - TRANSPOSE[cell],
# the change in a tile's transposed position when it slides into the blank.
TRANSPOSE_DELTA = tuple(
    TRANSPOSE[blank] - TRANSPOSE[cell] for blank in range(16) for cell in range(16)
)

# NEIGHBORS[cell] = cells orthogonally adjacent to cell, in a fixed order.
NEIGHBORS = tuple(
    tuple(
        c + d
        for d in (-4, 4, -1, 1)
        if 0 <= c + d < 16 and abs((c + d) % 4 - c % 4) + abs((c + d) // 4 - c // 4) == 1
    )
    for c in range(16)
)

# GOAL = the solved board packed as nibbles, tile of cell i at bits 4*i.
GOAL = sum((i + 1) << (4 * i) for i in range(15))

# MANHATTAN[tile][cell] = Manhattan distance from cell to tile's home cell.
MANHATTAN = tuple(
    tuple(
        abs(cell // 4 - (tile - 1) // 4) + abs(cell % 4 - (tile - 1) % 4)
        if tile
        else 0
        for cell in range(16)
    )
    for tile in range(16)
)


def _views():
    """The six heuristic views: each partition and its transpose.

    A view is a tuple of three groups; a group is a tuple of five tiles in
    the order their positions are packed into the table key.  For the
    transpose view of a partition, the group tiles are the images of the
    original tiles under the diagonal reflection, and positions are read
    transposed, so the original group's table applies unchanged.
    """
    views = []
    for partition in PARTITIONS:
        views.append((partition, False))
        transposed = tuple(
            tuple(TRANSPOSE[t - 1] + 1 for t in group) for group in partition
        )
        views.append((transposed, True))
    return views


VIEWS = _views()
NGROUPS = len(VIEWS) * 3  # group instances across all views
NVIEWS = len(VIEWS)


def _tile_info():
    """For each tile, the (group instance, key shift, transposed, view)
    it affects in each view: exactly one group per view."""
    info = [[] for _ in range(16)]
    gid = 0
    for vi, (view, transposed) in enumerate(VIEWS):
        for group in view:
            for index, tile in enumerate(group):
                info[tile].append((gid, index * 4, transposed, vi))
            gid += 1
    return info


TILE_INFO = _tile_info()


def load_tables():
    """Unpack the nine group tables, expanded to one reference per group
    instance (transpose views share the original partition's tables).
    Imported lazily so runs solved by the Manhattan attempt alone never
    pay for the decompression modules."""
    import base64
    import lzma

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.txt")
    with open(path, "rb") as handle:
        chunks = handle.read().split()
    tables = [lzma.decompress(base64.b64decode(chunk)) for chunk in chunks]
    expanded = []
    for partition_index in range(len(PARTITIONS)):
        expanded.extend(tables[partition_index * 3 : partition_index * 3 + 3])
        expanded.extend(tables[partition_index * 3 : partition_index * 3 + 3])
    return expanded


def build_solver(tables):
    """Generate and compile the unrolled IDA* search; return solve(board).

    State kept in closure variables: K<gid> packed position key, H<gid>
    table value and S<view> bound sum for every group instance / view, the
    board list, and the transposition table tt mapping a packed board code
    to a proven lower bound on its remaining distance (see module
    docstring).  handler<tile>(g, bound, blank, c, code) slides `tile`
    from cell c into the blank, then expands the resulting board; it
    returns -1 if the goal was reached in its subtree, else the smallest
    candidate bound exceeding `bound` found there.
    """
    lines = []
    add = lines.append
    add("def make_solver(tabs, NB, TD, GOAL):")
    for gid in range(NGROUPS):
        add(f"    K{gid} = 0; H{gid} = 0")
    for vi in range(NVIEWS):
        add(f"    S{vi} = 0")
    add("    bd = [0] * 16; tt = {}")
    for tile in range(1, 16):
        infos = TILE_INFO[tile]
        add(f"    def handler{tile}(g, bound, blank, c, code):")
        names = []
        for gid, _shift, _tr, vi in infos:
            names += [f"K{gid}", f"H{gid}", f"S{vi}"]
        add("        nonlocal " + ", ".join(dict.fromkeys(names)))
        add("        db = blank - c; tdb = TD[(blank << 4) | c]; limit = bound - g - 1")
        for j, (gid, shift, transposed, vi) in enumerate(infos):
            delta = "tdb" if transposed else "db"
            add(
                f"        K{gid} += {delta} << {shift}; o{gid} = H{gid}; "
                f"H{gid} = tabs[{gid}][K{gid}]; S{vi} += H{gid} - o{gid}"
            )
            add(f"        if S{vi} > limit:")
            add(f"            cand = g + 1 + S{vi}")
            for gid2, shift2, transposed2, vi2 in infos[: j + 1]:
                delta2 = "tdb" if transposed2 else "db"
                add(
                    f"            S{vi2} += o{gid2} - H{gid2}; H{gid2} = o{gid2}; "
                    f"K{gid2} -= {delta2} << {shift2}"
                )
            add("            return cand")
        add(
            f"        ncode = code ^ ({tile} << (4 * c)) ^ ({tile} << (4 * blank))"
        )
        # Goal reached: unwind without restoring state; solve() resets
        # every closure variable from its arguments on the next board.
        add("        if ncode == GOAL: return -1")
        add("        old = tt.get(ncode)")
        add("        if old is not None and old >= limit:")
        for gid, shift, transposed, vi in infos:
            delta = "tdb" if transposed else "db"
            add(
                f"            S{vi} += o{gid} - H{gid}; H{gid} = o{gid}; "
                f"K{gid} -= {delta} << {shift}"
            )
        add("            return g + old + 2")
        add(f"        bd[blank] = {tile}; bd[c] = 0; nxt = 1000000000; ng = g + 1")
        add("        for nc in NB[c]:")
        add("            if nc == blank: continue")
        add("            r = HANDLERS[bd[nc]](ng, bound, c, nc, ncode)")
        add("            if r == -1: return -1")
        add("            if r < nxt: nxt = r")
        add(f"        bd[blank] = 0; bd[c] = {tile}")
        for gid, shift, transposed, vi in infos:
            delta = "tdb" if transposed else "db"
            add(
                f"        S{vi} += o{gid} - H{gid}; H{gid} = o{gid}; "
                f"K{gid} -= {delta} << {shift}"
            )
        # Subtree exhausted: record the strongest proven lower bound on
        # this board's remaining distance (it exceeds `limit`, and it is
        # at least nxt - g - 1 when a finite candidate was reported).
        add("        lb = nxt - g - 2")
        add("        tt[ncode] = lb if limit < lb < 1000000000 else limit")
        add("        return nxt")
    add("    HANDLERS = [None, " + ", ".join(f"handler{t}" for t in range(1, 16)) + "]")
    add("    def solve(board, init_keys, init_hs, init_sums, blank, code):")
    add(
        "        nonlocal "
        + ", ".join(
            [f"K{i}" for i in range(NGROUPS)]
            + [f"H{i}" for i in range(NGROUPS)]
            + [f"S{i}" for i in range(NVIEWS)]
        )
    )
    for gid in range(NGROUPS):
        add(f"        K{gid} = init_keys[{gid}]; H{gid} = init_hs[{gid}]")
    for vi in range(NVIEWS):
        add(f"        S{vi} = init_sums[{vi}]")
    add("        bd[:] = board; tt.clear()")
    add("        if code == GOAL: return 0")
    add("        bound = max(init_sums); par = (blank // 4 + blank % 4) & 1")
    add("        if bound & 1 != par: bound += 1")
    add("        while True:")
    add("            nxt = 1000000000")
    add("            for c in NB[blank]:")
    add("                r = HANDLERS[bd[c]](0, bound, blank, c, code)")
    add("                if r == -1: return bound")
    add("                if r < nxt: nxt = r")
    add("            bound = nxt if nxt & 1 == par else nxt + 1")
    add("    return solve")

    namespace = {}
    exec("\n".join(lines), namespace)
    generated_solve = namespace["make_solver"](
        tables, NEIGHBORS, TRANSPOSE_DELTA, GOAL
    )

    def solve(board):
        pos = [0] * 16
        for cell, tile in enumerate(board):
            pos[tile] = cell
        keys = [0] * NGROUPS
        hs = [0] * NGROUPS
        sums = [0] * NVIEWS
        gid = 0
        for vi, (view, transposed) in enumerate(VIEWS):
            total = 0
            for group in view:
                key = 0
                if transposed:
                    for index, tile in enumerate(group):
                        key |= TRANSPOSE[pos[tile]] << (index * 4)
                else:
                    for index, tile in enumerate(group):
                        key |= pos[tile] << (index * 4)
                keys[gid] = key
                hs[gid] = tables[gid][key]
                total += hs[gid]
                gid += 1
            sums[vi] = total
        code = 0
        for cell, tile in enumerate(board):
            code |= tile << (cell * 4)
        return generated_solve(board, keys, hs, sums, pos[0], code)

    return solve


# Deterministic gate for the Manhattan attempt: boards at or below this
# Manhattan distance are tried with at most this many search nodes before
# falling through to the pattern-database search.
MANHATTAN_GATE = 21
MANHATTAN_NODE_BUDGET = 8000


class _BudgetExceeded(Exception):
    pass


def solve_manhattan(board, heuristic, node_budget):
    """Exact Manhattan-guided IDA*; return the optimum, or None if the
    fixed node budget is exhausted first (the caller then re-solves the
    board with the pattern-database search).  The budget counts search
    nodes only, so the outcome depends solely on the board."""
    bd = list(board)
    blank = bd.index(0)
    nodes = [0]

    def dfs(g, bound, blank, prev, h):
        nodes[0] += 1
        if nodes[0] > node_budget:
            raise _BudgetExceeded
        if h == 0:
            return -1
        f = g + h
        if f > bound:
            return f
        nxt = 1000000000
        for c in NEIGHBORS[blank]:
            if c == prev:
                continue
            tile = bd[c]
            bd[blank] = tile
            bd[c] = 0
            r = dfs(
                g + 1,
                bound,
                c,
                blank,
                h + MANHATTAN[tile][blank] - MANHATTAN[tile][c],
            )
            bd[blank] = 0
            bd[c] = tile
            if r == -1:
                return -1
            if r < nxt:
                nxt = r
        return nxt

    bound = heuristic
    try:
        while True:
            r = dfs(0, bound, blank, -1, heuristic)
            if r == -1:
                return bound
            bound = r
    except _BudgetExceeded:
        return None


def main():
    gc.disable()
    sys.setrecursionlimit(10000)
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = []
    if os.path.isdir(input_dir):
        names = sorted(name for name in os.listdir(input_dir) if name.endswith(".in"))
    if names:
        with open(os.path.join(input_dir, names[0]), "rb") as handle:
            data = handle.read()
    else:
        data = sys.stdin.buffer.read()
    numbers = list(map(int, data.split()))
    boards = [numbers[i : i + 16] for i in range(0, len(numbers) - 15, 16)]
    answers = []
    solve = None
    for board in boards:
        heuristic = sum(MANHATTAN[tile][cell] for cell, tile in enumerate(board))
        answer = None
        if heuristic <= MANHATTAN_GATE:
            answer = solve_manhattan(board, heuristic, MANHATTAN_NODE_BUDGET)
        if answer is None:
            if solve is None:
                solve = build_solver(load_tables())
            answer = solve(board)
        answers.append(str(answer))
    output = "\n".join(answers)
    if output:
        output += "\n"
    if names:
        os.makedirs(output_dir, exist_ok=True)
        out_name = names[0][:-3] + ".out"
        with open(os.path.join(output_dir, out_name), "w", encoding="utf-8") as handle:
            handle.write(output)
    else:
        sys.stdout.write(output)


if __name__ == "__main__":
    main()
