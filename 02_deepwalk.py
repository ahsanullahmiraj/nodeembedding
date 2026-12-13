"""Train a DeepWalk embedding on the subgraph."""
import os
import random
import networkx as nx
import numpy as np
from gensim.models import Word2Vec

DATA = "data"

H = nx.read_edgelist(f"{DATA}/subgraph_edges.txt", nodetype=int)
nodes = sorted(H.nodes())
print(f"Loaded graph with {len(nodes)} nodes and {H.number_of_edges()} edges")


def random_walk(G, start, length, rng):
    walk = [start]
    while len(walk) < length:
        cur = walk[-1]
        nbrs = list(G.neighbors(cur))
        if not nbrs:
            break
        walk.append(rng.choice(nbrs))
    return [str(n) for n in walk]


WALKS_PER_NODE = 10
WALK_LEN = 80
DIM = 128
WINDOW = 10

rng = random.Random(42)
walks = []

print("Generating random walks...")
for epoch in range(WALKS_PER_NODE):
    for n in rng.sample(nodes, len(nodes)):
        walks.append(random_walk(H, n, WALK_LEN, rng))

print(f"Total walks generated: {len(walks)}")

print("Training Word2Vec model on walks...")
model = Word2Vec(
    sentences=walks,
    vector_size=DIM,
    window=WINDOW,
    min_count=0,
    sg=1,
    workers=8,
    epochs=5,
    negative=5,
)

emb = np.array([model.wv[str(n)] for n in nodes])
np.save(f"{DATA}/emb_deepwalk.npy", emb)

with open(f"{DATA}/emb_deepwalk_nodes.txt", "w") as f:
    f.write("\n".join(map(str, nodes)))

print(f"Success! Saved {DATA}/emb_deepwalk.npy with shape: {emb.shape}")
print(f"Saved node ordering to {DATA}/emb_deepwalk_nodes.txt")
