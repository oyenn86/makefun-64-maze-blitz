#!/usr/bin/env python3
"""64-Maze Blitz: exact shortest-path solver for batches of grid mazes.

Reads a batch of mazes and writes one line per maze: the fewest
4-directional steps from 'S' to 'E', or -1 when 'E' cannot be reached.

Two input modes (the grader uses the file mode):
  * File mode: when /input holds exactly one *.in file, read it and
    write the answers to /output/<same id>.out.
  * Fallback: otherwise read standard input and print to stdout.

Algorithm: bidirectional breadth-first search over a flat grid padded
with a wall border, so a neighbour is just index +/- 1 or +/- width
with no bounds checks. Both fronts expand one layer at a time in
turn; whenever a newly reached cell was already reached from the
other side, the two distances sum to a real S-E path length and the
smallest such sum is kept. The search stops once the deepest layers
expanded on the two sides (a and b) satisfy a + b + 2 >= best, because
any path not found yet is at least a + b + 3 long and cannot beat the
best path already found. That stopping rule (not the first meeting)
is what keeps the bidirectional search exact.

Python 3.13, standard library only.
"""

import os
import sys

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"


def solve_one(rows, width, height):
    """Shortest S-E distance in one maze, or -1.

    `rows` is a list of byte strings, each exactly `width` long.
    """
    stride = width + 2
    # Flat grid with a '#' border, so neighbours never leave the grid.
    grid = bytearray(b"#" * (stride * (height + 2)))
    for r, line in enumerate(rows):
        start = (r + 1) * stride + 1
        grid[start:start + width] = line
    flat = bytes(grid)

    s = flat.find(b"S")
    e = flat.find(b"E")

    # Distances from each end; -1 means unreached from that side.
    n = len(flat)
    dist_f = [-1] * n
    dist_b = [-1] * n
    dist_f[s] = 0
    dist_b[e] = 0

    front_f = [s]
    front_b = [e]
    depth_f = 0
    depth_b = 0
    best = None

    # Local bindings: the hot neighbour loop runs once per visited cell.
    grid_b = flat
    df = dist_f
    db = dist_b
    st = stride

    while True:
        # --- expand one forward layer (cells at depth_f) ---
        if not front_f:
            break
        nxt_f = []
        nd = depth_f + 1
        for cell in front_f:
            for nb in (cell - 1, cell + 1, cell - st, cell + st):
                if grid_b[nb] == 35 or df[nb] != -1:  # '#' or seen
                    continue
                df[nb] = nd
                nxt_f.append(nb)
                other = db[nb]
                if other != -1:
                    cand = nd + other
                    if best is None or cand < best:
                        best = cand
        front_f = nxt_f
        depth_f = nd
        if best is not None and depth_f + depth_b + 2 >= best:
            break
        if not front_f:
            break

        # --- expand one backward layer (cells at depth_b) ---
        if not front_b:
            break
        nxt_b = []
        nd = depth_b + 1
        for cell in front_b:
            for nb in (cell - 1, cell + 1, cell - st, cell + st):
                if grid_b[nb] == 35 or db[nb] != -1:  # '#' or seen
                    continue
                db[nb] = nd
                nxt_b.append(nb)
                other = df[nb]
                if other != -1:
                    cand = nd + other
                    if best is None or cand < best:
                        best = cand
        front_b = nxt_b
        depth_b = nd
        if best is not None and depth_f + depth_b + 2 >= best:
            break
        if not front_b:
            break

    return -1 if best is None else best


def solve_all(data):
    """Parse the whole batch and return the answer lines."""
    lines = data.split(b"\n")
    pos = 0
    total = int(lines[pos])
    pos += 1
    answers = []
    for _ in range(total):
        dims = lines[pos].split()
        pos += 1
        height = int(dims[0])
        width = int(dims[1])
        rows = lines[pos:pos + height]
        pos += height
        answers.append(str(solve_one(rows, width, height)))
    return "\n".join(answers) + "\n"


def main():
    in_files = []
    try:
        in_files = [name for name in os.listdir(INPUT_DIR)
                    if name.endswith(".in")]
    except OSError:
        in_files = []

    if len(in_files) == 1:
        name = in_files[0]
        with open(os.path.join(INPUT_DIR, name), "rb") as fh:
            data = fh.read()
        out = solve_all(data)
        stem = name[:-3]
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(os.path.join(OUTPUT_DIR, stem + ".out"), "w") as fh:
            fh.write(out)
    else:
        data = sys.stdin.buffer.read()
        sys.stdout.write(solve_all(data))


if __name__ == "__main__":
    main()
