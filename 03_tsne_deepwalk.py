"""Run t-SNE and generate the plot directly from saved DeepWalk embeddings."""
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

DATA = "data"

print("Loading graph structure and saved embeddings...")
H = nx.read_edgelist(f"{DATA}/subgraph_edges.txt", nodetype=int)
nodes = sorted(H.nodes())
emb = np.load(f"{DATA}/emb_deepwalk.npy")

print("Running t-SNE on a sample of 5000 nodes...")
rng = np.random.RandomState(42)
sample_size = min(5000, len(nodes))
idx = rng.choice(len(nodes), size=sample_size, replace=False)
sub_emb = emb[idx]

tsne = TSNE(
    n_components=2,
    perplexity=30,
    init="pca",
    random_state=42,
    max_iter=1000,
)
xy = tsne.fit_transform(sub_emb)

labels = pd.read_csv(f"{DATA}/node_labels.csv").set_index("node")
sampled_labels = [labels.loc[nodes[i], "community"] for i in idx]

print("Generating scatter plot...")
plt.figure(figsize=(10, 8))

unique_comms = sorted(set(sampled_labels))
cmap = plt.colormaps["tab20"]

for i, comm in enumerate(unique_comms):
  mask = [lbl == comm for lbl in sampled_labels]
  plt.scatter(
      xy[mask, 0],
      xy[mask, 1],
      s=6,
      alpha=0.6,
      color=cmap(i % 20),
      label=f"Venue {comm}",
  )

plt.legend(markerscale=3, bbox_to_anchor=(1.05, 1), loc="upper left")
plt.title("DeepWalk Embedding Space (t-SNE 2D Projection)")
plt.xlabel("Dimension 1")
plt.ylabel("Dimension 2")
plt.tight_layout()

output_fig = "tsne_deepwalk.png"
plt.savefig(output_fig, dpi=200)
print(f"Plot saved successfully as {output_fig}")
