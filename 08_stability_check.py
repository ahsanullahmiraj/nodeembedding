"""Step 08: Re-run the best (p, q) setting with three seeds and report mean +/- std of NMI and ARI."""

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

BEST_P, BEST_Q = 1.0, 0.25
SEEDS = [42, 43, 44]

print(f"\n=== Stability check: p={BEST_P}, q={BEST_Q} across {len(SEEDS)} seeds ===")

stability_results = []
for seed in SEEDS:
  print(f"\n[seed={seed}] Training Node2Vec...")
  n2v = Node2Vec(
      H,
      dimensions=128,
      walk_length=80,
      num_walks=10,
      p=BEST_P,
      q=BEST_Q,
      workers=8,
      seed=seed,
      quiet=True,
  )
  model = n2v.fit(window=10, min_count=1, epochs=5)
  emb = np.array([model.wv[str(n)] for n in nodes])

  kmeans = KMeans(n_clusters=K, n_init=10, random_state=42)
  y_pred = kmeans.fit_predict(emb)

  nmi_score = round(NMI(y_true, y_pred), 4)
  ari_score = round(ARI(y_true, y_pred), 4)
  stability_results.append({"seed": seed, "NMI": nmi_score, "ARI": ari_score})
  print(f"  -> NMI: {nmi_score} | ARI: {ari_score}")

stability_df = pd.DataFrame(stability_results)
stability_df.to_csv("results_best_stability.csv", index=False)

nmi_mean, nmi_std = stability_df["NMI"].mean(), stability_df["NMI"].std()
ari_mean, ari_std = stability_df["ARI"].mean(), stability_df["ARI"].std()

print("\n================ STABILITY RESULT ================")
print(f"Config: p={BEST_P}, q={BEST_Q}")
print(stability_df.to_string(index=False))
print(f"\nNMI = {nmi_mean:.4f} +/- {nmi_std:.4f}")
print(f"ARI = {ari_mean:.4f} +/- {ari_std:.4f}")
print("====================================================")
print("Saved per-seed results to results_best_stability.csv")
