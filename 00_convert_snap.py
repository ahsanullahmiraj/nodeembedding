"""Step 00: Convert the raw SNAP files into a clean edge list and one venue label per author."""
from collections import Counter

import pandas as pd

DATA = "data"
RAW_EDGES = f"{DATA}/com-dblp.ungraph.txt"
RAW_CMTY = f"{DATA}/com-dblp.top5000.cmty.txt"
OUT_EDGES = f"{DATA}/dblp_edges.txt"
OUT_LABELS = f"{DATA}/dblp_labels.csv"

print("1. Edges")
edges = []
with open(RAW_EDGES) as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue
        u, v = line.split()[:2]
        edges.append((int(u), int(v)))

graph_nodes = {n for e in edges for n in e}
with open(OUT_EDGES, "w") as f:
    for u, v in edges:
        f.write(f"{u} {v}\n")
print(f"   {len(edges)} edges between {len(graph_nodes)} authors")
print(f"   Wrote {OUT_EDGES}")

print("\n2. Venue labels (keep each author's FIRST venue in file order)")
first_venue = {}
n_venues_of = Counter()
n_lines = 0
with open(RAW_CMTY) as f:
    for line_no, line in enumerate(f):
        n_lines += 1
        for author in map(int, line.split()):
            first_venue.setdefault(author, line_no)
            n_venues_of[author] += 1

labels = pd.DataFrame(sorted(first_venue.items()), columns=["node", "community"])
labels.to_csv(OUT_LABELS, index=False)

n_multi = sum(c >= 2 for c in n_venues_of.values())
print(f"   {n_lines} venues, {len(first_venue)} authors, "
      f"{sum(n_venues_of.values())} memberships")
print(f"   Authors in 2+ venues (only their first venue is kept): {n_multi}")
print(f"   Venues left with at least one author: "
      f"{labels['community'].nunique()} of {n_lines}")
print(f"   Labelled authors missing from the edge list: "
      f"{len(set(first_venue) - graph_nodes)}")
print(f"   Wrote {OUT_LABELS}")

print("\nDone.")
