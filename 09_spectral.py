"""Step 09: Spectral clustering baseline, compared with both embeddings on the giant component."""

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import normalized_mutual_info_score as NMI

DATA = "data"

print("Loading graph structure and venue labels...")
H = nx.read_edgelist(f"{DATA}/subgraph_edges.txt", nodetype=int)
nodes = sorted(H.nodes())
labels_df = pd.read_csv(f"{DATA}/node_labels.csv").set_index("node")

giant = max(nx.connected_components(H), key=len)
G = H.subgraph(giant).copy()
lcc_nodes = sorted(G.nodes())
print(f"Giant component: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges "
      f"({100 * len(lcc_nodes) / len(nodes):.1f}% of all nodes)")

y_true = labels_df.loc[lcc_nodes, "community"].values
K = len(np.unique(y_true))
print(f"Communities present in giant component: K={K}")

pos = {n: i for i, n in enumerate(nodes)}
idx = [pos[n] for n in lcc_nodes]

results = []

print("\nBuilding adjacency matrix...")
A = sp.csr_matrix(nx.to_scipy_sparse_array(G, nodelist=lcc_nodes, dtype=float))
A.indices = A.indices.astype(np.int32)
A.indptr = A.indptr.astype(np.int32)

print(f"Running spectral clustering (k={K})...")
sc = SpectralClustering(n_clusters=K, affinity="precomputed",
                        assign_labels="kmeans", random_state=42)
y_pred = sc.fit_predict(A)
print("Spectral cluster sizes:", sorted(np.bincount(y_pred), reverse=True))
print("True community sizes:  ", sorted(np.unique(y_true, return_counts=True)[1], reverse=True))
results.append({"Method": "spectral",
                "NMI": round(NMI(y_true, y_pred), 4),
                "ARI": round(ARI(y_true, y_pred), 4)})
print(f"  spectral -> NMI: {results[-1]['NMI']} | ARI: {results[-1]['ARI']}")

for name in ["deepwalk", "node2vec"]:
  emb = np.load(f"{DATA}/emb_{name}.npy")[idx]
  y_pred = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(emb)
  results.append({"Method": name,
                  "NMI": round(NMI(y_true, y_pred), 4),
                  "ARI": round(ARI(y_true, y_pred), 4)})
  print(f"  {name} -> NMI: {results[-1]['NMI']} | ARI: {results[-1]['ARI']}")

df = pd.DataFrame(results)
df.to_csv("results_baseline_lcc.csv", index=False)
print("\n" + df.to_string(index=False))
print("Saved to results_baseline_lcc.csv")
