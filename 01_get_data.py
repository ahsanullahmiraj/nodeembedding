"""Step 01: Build the venue-labelled co-author subgraph from the DBLP data."""
import os
import networkx as nx
import pandas as pd

DATA = "data"
os.makedirs(DATA, exist_ok=True)

print("Loading edge list...")
G = nx.read_edgelist(f"{DATA}/dblp_edges.txt", nodetype=int)
print(f"Full graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

print("Loading venue labels...")
labels = pd.read_csv(f"{DATA}/dblp_labels.csv")
print("Top 15 communities by node count:")
print(labels["community"].value_counts().head(15))

print("Pruning 5-core and filtering top 15 communities...")
core = nx.k_core(G, k=5)
top_15_comm = labels["community"].value_counts().head(15).index
keep = labels[labels["community"].isin(top_15_comm)]

sub_nodes = set(core.nodes()) & set(keep["node"])
H = G.subgraph(sub_nodes).copy()
H.remove_nodes_from(list(nx.isolates(H)))
H = nx.k_core(H, k=3)

print("Relabeling nodes to contiguous indices and exporting")
final_nodes = sorted(H.nodes())
old_to_new = {old: i for i, old in enumerate(final_nodes)}
H = nx.relabel_nodes(H, old_to_new)

nx.write_edgelist(H, f"{DATA}/subgraph_edges.txt", data=False)

lab_dict = keep.set_index("node")["community"].to_dict()
rows = [(old_to_new[n], lab_dict[n]) for n in final_nodes if n in lab_dict]
pd.DataFrame(rows, columns=["node", "community"]).to_csv(
    f"{DATA}/node_labels.csv", index=False
)

print(
    f"Subgraph ready: {H.number_of_nodes()} nodes, "
    f"{H.number_of_edges()} edges, "
    f"{len(top_15_comm)} communities"
)
