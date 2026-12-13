"""Count the connected components of the subgraph and show the largest ones."""
import networkx as nx

DATA = "data"
H = nx.read_edgelist(f"{DATA}/subgraph_edges.txt", nodetype=int)

components = list(nx.connected_components(H))
components.sort(key=len, reverse=True)

print(f"Total connected components: {len(components)}")
print(f"Largest component size: {len(components[0])} nodes ({100*len(components[0])/H.number_of_nodes():.1f}% of graph)")
print(f"Sizes of top 10 components: {[len(c) for c in components[:10]]}")
