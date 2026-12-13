"""Step 07: Sweep p and q values to find the best walk parameters."""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from node2vec import Node2Vec
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import normalized_mutual_info_score as NMI

DATA = "data"

print("Loading graph and labels...")
H = nx.read_edgelist(f"{DATA}/subgraph_edges.txt", nodetype=int)
nodes = sorted(H.nodes())

labels_df = pd.read_csv(f"{DATA}/node_labels.csv").set_index("node")
y_true = labels_df.loc[nodes, "community"].values
K = len(np.unique(y_true))
print(f"Loaded {len(nodes)} nodes across {K} communities.")

grid = [
    (1.0, 0.25),
    (1.0, 0.5),
    (1.0, 1.0),
    (1.0, 2.0),
    (1.0, 4.0),
    (0.5, 0.5),
    (0.5, 1.0),
    (2.0, 0.5),
    (2.0, 2.0),
    (2.0, 0.25),
]

results = []

for i, (p, q) in enumerate(grid, start=1):
  print(f"\n[{i}/{len(grid)}] Testing p={p}, q={q}...")

  n2v = Node2Vec(
      H,
      dimensions=128,
      walk_length=80,
      num_walks=10,
      p=p,
      q=q,
      workers=8,
      seed=42,
      quiet=True,
  )
  model = n2v.fit(window=10, min_count=1, epochs=5)

  emb = np.array([model.wv[str(n)] for n in nodes])

  kmeans = KMeans(n_clusters=K, n_init=10, random_state=42)
  y_pred = kmeans.fit_predict(emb)

  nmi_score = round(NMI(y_true, y_pred), 4)
  ari_score = round(ARI(y_true, y_pred), 4)

  results.append({"p": p, "q": q, "NMI": nmi_score, "ARI": ari_score})
  print(f"   -> NMI: {nmi_score} | ARI: {ari_score}")

df_results = pd.DataFrame(results)
df_results.to_csv("results_pq.csv", index=False)
print("\n--- All Combinations Tested ---")
print(df_results)
print("Saved scores to results_pq.csv")

print("\nGenerating sweep plot...")
plt.figure(figsize=(8, 6))

for p_val, group in df_results.groupby("p"):
  group = group.sort_values("q")
  plt.plot(group["q"], group["NMI"], marker="o", linewidth=2, label=f"p = {p_val}")

plt.xscale("log")
plt.xlabel("Parameter q (log scale)")
plt.ylabel("NMI Score")
plt.title("Community Recovery vs. Walk Bias (p and q)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("results_pq.png", dpi=200)
print("Saved plot to results_pq.png") 
