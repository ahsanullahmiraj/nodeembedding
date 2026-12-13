"""Step 16: Network statistics: size, density, degree, clustering, components and path lengths."""
import random

import networkx as nx
import numpy as np
import pandas as pd

DATA = "data"
H = nx.read_edgelist(f"{DATA}/subgraph_edges.txt", nodetype=int)
G = H.subgraph(max(nx.connected_components(H), key=len)).copy()

print("Network statistics (takes about a minute)")


def describe(graph, name):
    deg = np.array([d for _, d in graph.degree()])
    return {
        "network": name,
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "density": nx.density(graph),
        "avg_degree": deg.mean(),
        "median_degree": float(np.median(deg)),
        "min_degree": int(deg.min()),
        "max_degree": int(deg.max()),
        "transitivity": nx.transitivity(graph),
        "avg_clustering": nx.average_clustering(graph),
        "random_graph_clustering": nx.density(graph),
        "components": nx.number_connected_components(graph),
    }


stats = [describe(H, "all 14,188 (subgraph)"), describe(G, "giant component")]

random.seed(42)
starts = random.sample(list(G.nodes()), 500)
dists = []
for s in starts:
    dists.extend(d for d in nx.single_source_shortest_path_length(G, s).values() if d > 0)
stats[1]["avg_shortest_path_est"] = float(np.mean(dists))
stats[1]["diameter_lower_bound"] = nx.approximation.diameter(G, seed=42)
stats[1]["max_distance_in_sample"] = int(max(dists))

stats_df = pd.DataFrame(stats).set_index("network").T
pd.set_option("display.float_format",
              lambda v: f"{v:,.0f}" if float(v).is_integer() else f"{v:,.4f}")
print(stats_df.to_string())
stats_df.to_csv("results_network_stats.csv")
print("\nSaved results_network_stats.csv")
