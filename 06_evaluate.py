"""Step 06: Cluster embeddings using k-Means and evaluate with NMI and ARI."""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import normalized_mutual_info_score as NMI

DATA = "data"

print("Loading ground-truth venue labels...")
labels_df = pd.read_csv(f"{DATA}/node_labels.csv")

labels_df = labels_df.sort_values("node").reset_index(drop=True)
y_true = labels_df["community"].values
num_nodes = len(y_true)

K = len(np.unique(y_true))
print(f"Loaded {num_nodes} nodes across K={K} venue communities.")

models_to_test = ["deepwalk", "node2vec"]
results = {}

for name in models_to_test:
  file_path = f"{DATA}/emb_{name}.npy"

  if not os.path.exists(file_path):
    print(f"Warning: {file_path} not found. Skipping.")
    continue

  print(f"\n--- Testing {name.upper()} ---")
  emb = np.load(file_path)

  if len(emb) != num_nodes:
    raise ValueError(
        f"Row count mismatch! Embedding has {len(emb)} rows, but labels have"
        f" {num_nodes} rows."
    )

  print(f"Running k-Means with {K} clusters...")
  kmeans = KMeans(n_clusters=K, n_init=10, random_state=42)
  y_pred = kmeans.fit_predict(emb)

  nmi_score = NMI(y_true, y_pred)
  ari_score = ARI(y_true, y_pred)

  results[name] = {"NMI": round(nmi_score, 4), "ARI": round(ari_score, 4)}

  print(f"Result for {name}:")
  print(f"  NMI = {nmi_score:.4f}")
  print(f"  ARI = {ari_score:.4f}")

summary_df = pd.DataFrame(results).T
summary_df.index.name = "Method"
summary_df.to_csv("results_main.csv")

print("\n================ FINAL SCORES ================")
print(summary_df)
print("==============================================")
print("Saved summary table to results_main.csv")
