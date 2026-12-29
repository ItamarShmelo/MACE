"""Summarize `compton_points trace` files.

    python trace_summary.py trace.csv...

A bin is one (g, gp, angle).  "Serial gp chain" of a group g is the time its
target groups need when they wait for each other: the sum over gp of the
slowest angle bin.
"""

import csv
import sys
from collections import defaultdict


def summarize(path: str) -> None:
    with open(path) as file:
        rows = list(csv.DictReader(file))
    bins: dict[tuple[int, int, int], float] = defaultdict(float)
    nodes: dict[tuple[int, int, int, str], float] = defaultdict(float)
    for row in rows:
        key = (int(row["g"]), int(row["gp"]), int(row["angle"]))
        elapsed = 1e3 * (float(row["end"]) - float(row["start"]))
        bins[key] += elapsed
        nodes[(*key, row["E"])] += elapsed
    threads = 1 + max(int(row["thread"]) for row in rows)
    begin = min(float(row["start"]) for row in rows)
    wall = 1e3 * (max(float(row["end"]) for row in rows) - begin)
    work = sum(bins.values())
    print(f"{path}: {threads} threads")
    print(f"  wall {wall:.1f} ms, work {work:.1f} ms, mean busy threads {work / wall:.1f}")
    for g in sorted({key[0] for key in bins}):
        targets = sorted({key[1] for key in bins if key[0] == g})
        chain = sum(max(v for k, v in bins.items() if k[:2] == (g, gp)) for gp in targets)
        total = sum(v for k, v in bins.items() if k[0] == g)
        print(f"  g={g}: work {total:6.1f} ms, serial gp chain {chain:5.1f} ms")
    largest = max(bins, key=bins.__getitem__)
    print(f"  largest bin {bins[largest]:.1f} ms at (g, gp, angle) = {largest}")
    print(f"  largest E node {max(nodes.values()):.2f} ms, {len(nodes)} nodes")


for name in sys.argv[1:]:
    summarize(name)
