"""Step 15: Export the giant component with venue, degree and k-Means result as a Gephi file (.gexf)."""
import networkx as nx
import pandas as pd

DATA = "data"

H = nx.read_edgelist(f"{DATA}/subgraph_edges.txt", nodetype=int)
lcc = max(nx.connected_components(H), key=len)
G = nx.Graph(H.subgraph(lcc))
print(f"Giant component: {G.number_of_nodes()} authors, {G.number_of_edges()} co-authorships")

labels = pd.read_csv(f"{DATA}/node_labels.csv").set_index("node")["community"]
fail = pd.read_csv("results_failure_nodes.csv").set_index("node")
mem = pd.read_csv("results_true_membership.csv").set_index("node")

for n in G.nodes():
    G.nodes[n]["venue"] = f"V{int(labels[n])}"
    G.nodes[n]["degree"] = int(G.degree(n))
    ok = int(fail.loc[n, "true"]) == int(fail.loc[n, "cluster_venue"])
    G.nodes[n]["kmeans_result"] = "correct" if ok else "wrong"
    G.nodes[n]["agreement"] = round(float(fail.loc[n, "neighbor_agreement"]), 3)
    G.nodes[n]["multi_venue"] = "yes" if int(mem.loc[n, "n_top15_venues"]) >= 2 else "no"

nx.write_gexf(G, "gephi_giant_component.gexf")

wrong = sum(G.nodes[n]["kmeans_result"] == "wrong" for n in G)
print(f"k-Means wrong: {wrong} of {G.number_of_nodes()} ({wrong / G.number_of_nodes():.1%}) "
      f"- should match step 10's 47.1%")
print("Saved gephi_giant_component.gexf")
