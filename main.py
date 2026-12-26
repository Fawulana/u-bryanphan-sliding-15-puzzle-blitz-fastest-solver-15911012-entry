"""Optimal 15-puzzle solver: IDA* guided by additive pattern databases.

Method
------
The 15 tiles are split three different ways into three disjoint groups of
five tiles (PARTITIONS below).  For each group, tables.txt holds a pattern
database (PDB) table computed beforehand by 0-1 BFS in the abstract space
that tracks only the positions of the group's five tiles: sliding a tile of
the group costs 1, sliding any other tile costs 0 (the blank may move
freely through cells not holding a group tile).  The table entry for an
abstract state is therefore the fewest moves of group tiles needed to bring
those five tiles home, whatever the other tiles do.  Because the three
groups of a partition are disjoint and every real move slides a tile of
exactly one group, the sum of the three table values is a lower bound on
the number of moves still needed.  Reflecting the board across its main
diagonal maps the goal to itself and turns each partition into a different
partition whose group tables are the same tables read at transposed
positions, giving a second lower bound per partition for free.  The search
heuristic is the maximum of the resulting six lower bounds; it never
overshoots the true distance, so IDA* (iterative-deepening A*) with this
heuristic proves optimality: it only reports a bound once a search at that
bound has reached the goal and every smaller bound has been exhausted.

Two standard exact-search refinements are used, neither of which can hide a
shorter solution: a transposition table recording the largest remaining
budget with which each board has already been explored (a revisit with no
larger budget is pruned), and early abandonment of a child as soon as one
partition bound already exceeds the current IDA* bound (the exceeded bound
is still reported as a candidate for the next iteration).  The initial
bound and every later bound are adjusted to the parity forced by the blank
colour, which the optimal length must match.

Table layout: a group table is indexed by the five group-tile positions
packed as nibbles, pos[tile0] | pos[tile1]<<4 | ... | pos[tile4]<<20, so it
has 16**5 = 1048576 entries.  tables.txt holds the nine tables (three
partitions x three groups), each lzma-compressed and base64-encoded, one
per line.  They are unpacked once per run.

The depth-first search is generated as unrolled Python source at start-up
(one straight-line handler per tile, with the six partition bounds updated
in place) purely to avoid per-node loop and tuple overhead in the
interpreter; the generated code is a direct transcription of the search
described above.

Input/output: reads the single /input/<id>.in file and writes
/output/<id>.out when /input is present; otherwise reads boards from stdin
and writes answers to stdout (for the brief's sample).  A file holds one or
more boards back to back, 16 integers each; one optimal move count is
written per board, in order.
"""

import base64
import gc
import lzma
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

# NEIGHBORS[cell] = cells orthogonally adjacent to cell.
NEIGHBORS = tuple(
    tuple(
        c + d
        for d in (-4, 4, -1, 1)
        if 0 <= c + d < 16 and abs((c + d) % 4 - c % 4) + abs((c + d) // 4 - c // 4) == 1
    )
    for c in range(16)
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
    instance (transpose views share the original partition's tables)."""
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
    to the largest remaining budget it has been explored with.
    """
    lines = []
    add = lines.append
    add("def make_solver(tabs, NB, TD):")
    for gid in range(NGROUPS):
        add(f"    K{gid} = 0; H{gid} = 0")
    for vi in range(NVIEWS):
        add(f"    S{vi} = 0")
    add("    bd = [0] * 16; tt = {}")
    add("    def dfs(g, bound, blank, prev, code):")
    add("        h = S0")
    for vi in range(1, NVIEWS):
        add(f"        if S{vi} > h: h = S{vi}")
    add("        if h == 0: return -1")
    add("        rem = bound - g")
    add("        old = tt.get(code)")
    add("        if old is not None and old >= rem: return 1000000000")
    add("        tt[code] = rem")
    add("        nxt = 1000000000")
    add("        for c in NB[blank]:")
    add("            if c == prev: continue")
    add("            r = HANDLERS[bd[c]](g, bound, blank, c, code)")
    add("            if r == -1: return -1")
    add("            if r < nxt: nxt = r")
    add("        return nxt")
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
        add(f"        bd[blank] = {tile}; bd[c] = 0")
        add(f"        r = dfs(g + 1, bound, c, blank, code ^ ({tile} << (4 * c)) ^ ({tile} << (4 * blank)))")
        add(f"        bd[blank] = 0; bd[c] = {tile}")
        for gid, shift, transposed, vi in infos:
            delta = "tdb" if transposed else "db"
            add(
                f"        S{vi} += o{gid} - H{gid}; H{gid} = o{gid}; "
                f"K{gid} -= {delta} << {shift}"
            )
        add("        return r")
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
    add("        bound = max(init_sums); par = (blank // 4 + blank % 4) & 1")
    add("        if bound & 1 != par: bound += 1")
    add("        while True:")
    add("            r = dfs(0, bound, blank, -1, code)")
    add("            if r == -1: return bound")
    add("            bound = r if r & 1 == par else r + 1")
    add("    return solve")

    namespace = {}
    exec("\n".join(lines), namespace)
    generated_solve = namespace["make_solver"](tables, NEIGHBORS, TRANSPOSE_DELTA)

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


def main():
    gc.disable()
    sys.setrecursionlimit(10000)
    input_dir = "/input"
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
    if boards:
        solve = build_solver(load_tables())
        answers = [str(solve(board)) for board in boards]
    output = "\n".join(answers)
    if output:
        output += "\n"
    if names:
        os.makedirs("/output", exist_ok=True)
        out_name = names[0][:-3] + ".out"
        with open(os.path.join("/output", out_name), "w", encoding="utf-8") as handle:
            handle.write(output)
    else:
        sys.stdout.write(output)


if __name__ == "__main__":
    main()
