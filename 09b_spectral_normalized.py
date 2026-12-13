"""Step 09b: Spectral clustering with and without row normalization, on the giant component."""
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.manifold import spectral_embedding
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import normalized_mutual_info_score as NMI

DATA = "data"

H = nx.read_edgelist(f"{DATA}/subgraph_edges.txt", nodetype=int)
lcc = sorted(max(nx.connected_components(H), key=len))
G = H.subgraph(lcc)
y_true = pd.read_csv(f"{DATA}/node_labels.csv").set_index("node")["community"].loc[lcc].to_numpy()
K = len(np.unique(y_true))
print(f"Giant component: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges, K={K}")

A = nx.to_scipy_sparse_array(G, nodelist=lcc, format="csr").astype(float)
A.indices = A.indices.astype(np.int32)
A.indptr = A.indptr.astype(np.int32)
print("Computing spectral coordinates (may take a minute)...")
U = spectral_embedding(A, n_components=K, norm_laplacian=True,
                       drop_first=False, random_state=42)

variants = {
    "spectral (no row normalization, as step 09)": U,
    "spectral (row-normalized, Ng-Jordan-Weiss)": U / np.linalg.norm(U, axis=1, keepdims=True),
}
rows = []
for name, X in variants.items():
    y_pred = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(X)
    sizes = sorted(np.bincount(y_pred).tolist(), reverse=True)
    rows.append({"method": name, "NMI": round(NMI(y_true, y_pred), 4),
                 "ARI": round(ARI(y_true, y_pred), 4), "largest_cluster": sizes[0]})
    print(f"\n{name}")
    print(f"   NMI {rows[-1]['NMI']:.4f} | ARI {rows[-1]['ARI']:.4f}")
    print(f"   cluster sizes: {sizes}")

out = pd.DataFrame(rows)
out.to_csv("results_spectral_variants.csv", index=False)
print("\n" + out.to_string(index=False))
print("For comparison, step 09: spectral 0.0951, DeepWalk 0.4210, Node2Vec 0.4454 (NMI)")
print("Saved results_spectral_variants.csv")
