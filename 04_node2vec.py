"""Train Node2Vec (p=1, q=0.5) and save embeddings."""
import networkx as nx
import numpy as np
from node2vec import Node2Vec

DATA = "data"

print("Loading subgraph...")
H = nx.read_edgelist(f"{DATA}/subgraph_edges.txt", nodetype=int)
nodes = sorted(H.nodes())
print(f"Graph loaded: {len(nodes)} nodes, {H.number_of_edges()} edges")

print("Precomputing transition probabilities and generating walks...")
n2v = Node2Vec(
    H,
    dimensions=128,
    walk_length=80,
    num_walks=10,
    p=1.0,
    q=0.5,
    workers=8,
    seed=42,
)

print("Training Skip-Gram model on Node2Vec walks...")
model = n2v.fit(window=10, min_count=1, epochs=5)

emb = np.array([model.wv[str(n)] for n in nodes])
np.save(f"{DATA}/emb_node2vec.npy", emb)
print(
    f"Saved Node2Vec embeddings to {DATA}/emb_node2vec.npy: shape {emb.shape}"
)
