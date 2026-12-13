"""Step 12: Re-check H2 using each author's true (possibly multiple) venue memberships."""
from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd

DATA = "data"
N_COMMUNITIES = 15

print("A. Replaying step 01 to rebuild the ID mapping (may take a minute)...")
G = nx.read_edgelist(f"{DATA}/dblp_edges.txt", nodetype=int)
labels = pd.read_csv(f"{DATA}/dblp_labels.csv")

top = labels["community"].value_counts().head(N_COMMUNITIES).index
keep = labels[labels["community"].isin(top)]
core = nx.k_core(G, k=5)
sub_nodes = set(core.nodes()) & set(keep["node"])
H = G.subgraph(sub_nodes).copy()
H.remove_nodes_from(list(nx.isolates(H)))
H = nx.k_core(H, k=3)

orig_ids = sorted(H.nodes())
old_to_new = {old: i for i, old in enumerate(orig_ids)}

saved = nx.read_edgelist(f"{DATA}/subgraph_edges.txt", nodetype=int)
rebuilt_edges = {frozenset((old_to_new[u], old_to_new[v])) for u, v in H.edges()}
saved_edges = {frozenset(e) for e in saved.edges()}
edges_ok = rebuilt_edges == saved_edges

label_of = labels.set_index("node")["community"]
node_labels = (
    pd.read_csv(f"{DATA}/node_labels.csv").set_index("node")["community"].sort_index()
)
labels_ok = len(node_labels) == len(orig_ids) and bool(
    (label_of.loc[orig_ids].to_numpy() == node_labels.to_numpy()).all()
)

print(f"   Rebuilt subgraph: {H.number_of_nodes()} nodes, {H.number_of_edges()} edges")
print(f"   Edges match subgraph_edges.txt:  {edges_ok}")
print(f"   Labels match node_labels.csv:    {labels_ok}")
if not (edges_ok and labels_ok):
    raise SystemExit("Mapping does not match step 01. Check 01_get_data.py and rerun it.")

print("\nB. Reading the raw SNAP community file...")
raw = []
with open(f"{DATA}/com-dblp.top5000.cmty.txt") as f:
    for line in f:
        raw.append(set(map(int, line.split())))
sizes = np.array([len(s) for s in raw])

member_of = defaultdict(list)
for j, members in enumerate(raw):
    for a in members:
        member_of[a].append(j)

n_multi_raw = sum(len(js) >= 2 for js in member_of.values())
print(f"   Raw file: {len(raw)} venues, {len(member_of)} unique authors, "
      f"{int(sizes.sum())} memberships in total")
print(f"   Authors in 2+ venues in the RAW file: {n_multi_raw} "
      f"({n_multi_raw / len(member_of):.1%})")
print(f"   Authors in dblp_labels.csv:           {len(label_of)}")

groups = labels.groupby("community")["node"].apply(set)
best_offset, best_rate = None, -1.0
for offset in (0, -1, 1):
    ok = sum(
        1 for c, authors in groups.items()
        if 0 <= c + offset < len(raw) and authors <= raw[c + offset]
    )
    rate = ok / len(groups)
    if rate > best_rate:
        best_offset, best_rate = offset, rate

print(f"   Venue ID -> raw line: line = ID {best_offset:+d} (0-based)")
print(f"   Venues whose labeled authors all appear on that line: {best_rate:.2%}")
if best_rate < 0.99:
    raise SystemExit("Venue IDs are not raw line numbers. Check 00_convert_snap.py.")


def line_of(venue_id):
    return int(venue_id) + best_offset


def venue_of(line):
    return line - best_offset


print("\nC. Which venue did the flattening keep for multi-venue authors?")
kept = label_of.to_dict()
multi_authors = [a for a, js in member_of.items() if len(js) >= 2 and a in kept]
rules = {
    "first venue in file order": lambda js: min(js),
    "last venue in file order": lambda js: max(js),
    "largest venue": lambda js: max(js, key=lambda j: sizes[j]),
    "smallest venue": lambda js: min(js, key=lambda j: sizes[j]),
}
for name, pick in rules.items():
    hits = sum(pick(member_of[a]) == line_of(kept[a]) for a in multi_authors)
    print(f"   {name:<28} matches {hits / len(multi_authors):7.2%} of "
          f"{len(multi_authors)} multi-venue authors")

print("\nD. The 15 chosen venues: flattened size vs true size")
true_rank = pd.Series(sizes).rank(ascending=False, method="min").astype(int)
flat_size = labels["community"].value_counts()
venue_table = pd.DataFrame([
    {
        "venue": int(c),
        "raw_line": line_of(c),
        "flattened_size": int(flat_size[c]),
        "true_size": int(sizes[line_of(c)]),
        "true_rank_of_5000": int(true_rank[line_of(c)]),
        "in_subgraph": int((node_labels == c).sum()),
    }
    for c in top
])
print(venue_table.to_string(index=False))
true_top15 = set(np.argsort(-sizes, kind="stable")[:N_COMMUNITIES])
chosen_lines = {line_of(c) for c in top}
print(f"   Chosen venues that are also among the 15 truly largest: "
      f"{len(true_top15 & chosen_lines)} of {N_COMMUNITIES}")

print("\nE. True memberships of the subgraph authors")
rows = []
for i, o in enumerate(orig_ids):
    js = member_of.get(o, [])
    v15 = sorted(venue_of(j) for j in js if j in chosen_lines)
    rows.append({
        "node": i,
        "label": int(node_labels[i]),
        "n_top15_venues": len(v15),
        "n_all_venues": len(js),
        "top15_venues": ";".join(map(str, v15)),
    })
mem = pd.DataFrame(rows).set_index("node")

own_label_ok = all(
    str(lbl) in v.split(";") for lbl, v in zip(mem["label"], mem["top15_venues"])
)
print(f"   Every author's label is among their true venues: {own_label_ok}")
print("   Number of the 15 venues each author truly belongs to:")
print(mem["n_top15_venues"].value_counts().sort_index().to_string())
share_multi = (mem["n_top15_venues"] >= 2).mean()
share_outside = (mem["n_all_venues"] > mem["n_top15_venues"]).mean()
print(f"   Authors in 2+ of the 15 venues:          {share_multi:.1%}")
print(f"   Authors also in a venue outside the 15:  {share_outside:.1%}")

print("\nF. H2 re-check (giant component, nodes from results_failure_nodes.csv)")
fail = pd.read_csv("results_failure_nodes.csv")
needed = {"node", "neighbor_agreement", "true", "cluster_venue"}
missing = needed - set(fail.columns)
if missing:
    raise SystemExit(f"results_failure_nodes.csv is missing columns: {missing}")

fail = fail.join(mem[["n_top15_venues", "top15_venues"]], on="node")
fail["multi"] = fail["n_top15_venues"] >= 2
fail["strict_error"] = fail["true"] != fail["cluster_venue"]
fail["lenient_error"] = [
    str(cv) not in venues.split(";")
    for cv, venues in zip(fail["cluster_venue"], fail["top15_venues"])
]
fail["single_error"] = np.where(fail["multi"], np.nan, fail["strict_error"])
fail["agreement_bin"] = pd.cut(
    fail["neighbor_agreement"], bins=[0, 0.25, 0.5, 0.75, 1.0], include_lowest=True
)

print(f"   Sanity check - strict error overall: {fail['strict_error'].mean():.1%}"
      "  (step 10 reported 47.1%)")
print(f"   Lenient error overall:               {fail['lenient_error'].mean():.1%}")

table = fail.groupby("agreement_bin", observed=True).agg(
    nodes=("node", "size"),
    multi_share=("multi", "mean"),
    strict_error=("strict_error", "mean"),
    lenient_error=("lenient_error", "mean"),
    single_nodes=("single_error", "count"),
    single_error=("single_error", "mean"),
)
print("\n" + table.round(3).to_string())

mem = mem.join(
    fail.set_index("node")[["strict_error", "lenient_error"]], how="left"
)
mem.to_csv("results_true_membership.csv")
table.to_csv("results_h2_recheck.csv")
print("\nSaved results_true_membership.csv and results_h2_recheck.csv")
