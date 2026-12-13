"""Step 10: Which authors are misplaced, by number of co-authors (H1) and neighbour agreement (H2)."""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score as NMI

DATA = "data"

print("Loading graph, labels, and Node2Vec embedding...")
H = nx.read_edgelist(f"{DATA}/subgraph_edges.txt", nodetype=int)
nodes = sorted(H.nodes())
labels = pd.read_csv(f"{DATA}/node_labels.csv").set_index("node")["community"]

giant = max(nx.connected_components(H), key=len)
G = H.subgraph(giant).copy()
lcc_nodes = sorted(G.nodes())
y_true = labels.loc[lcc_nodes].values
K = len(np.unique(y_true))

pos = {n: i for i, n in enumerate(nodes)}
emb = np.load(f"{DATA}/emb_node2vec.npy")[[pos[n] for n in lcc_nodes]]

y_pred = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(emb)
print(f"Sanity check - NMI should match step 09 (0.4454): {NMI(y_true, y_pred):.4f}")

df = pd.DataFrame({"node": lcc_nodes, "true": y_true, "cluster": y_pred})
majority = df.groupby("cluster")["true"].agg(lambda s: s.value_counts().idxmax())
df["cluster_venue"] = df["cluster"].map(majority)
df["correct"] = df["true"] == df["cluster_venue"]

lab = labels.to_dict()
df["degree"] = [G.degree(n) for n in lcc_nodes]
df["neighbor_agreement"] = [
    np.mean([lab[m] == lab[n] for m in G.neighbors(n)]) for n in lcc_nodes
]

df["degree_bin"] = pd.qcut(df["degree"], q=4, duplicates="drop")
df["agreement_bin"] = pd.cut(df["neighbor_agreement"],
                             bins=[0, 0.25, 0.5, 0.75, 1.0], include_lowest=True)

by_degree = df.groupby("degree_bin", observed=True)["correct"].agg(
    nodes="size", error_rate=lambda s: 1 - s.mean())
by_agree = df.groupby("agreement_bin", observed=True)["correct"].agg(
    nodes="size", error_rate=lambda s: 1 - s.mean())

print(f"\nOverall misclustering rate: {1 - df['correct'].mean():.1%} of {len(df)} nodes")
print("\nH1 - by degree quartile:")
print(by_degree.to_string())
print("\nH2 - by neighbor agreement:")
print(by_agree.to_string())
print(f"\nCorrelation between degree and neighbor agreement: "
      f"{df['degree'].corr(df['neighbor_agreement']):.3f}")

print("\nTop 10 hub authors:")
print(df.nlargest(10, "degree")[
    ["node", "degree", "neighbor_agreement", "true", "cluster_venue", "correct"]
].to_string(index=False))

df.drop(columns=["degree_bin", "agreement_bin"]).to_csv(
    "results_failure_nodes.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].bar([str(b) for b in by_degree.index], by_degree["error_rate"])
axes[0].set_title("Misclustering rate by degree quartile")
axes[0].set_xlabel("Degree range")
axes[0].set_ylabel("Fraction misclustered")
axes[1].bar([str(b) for b in by_agree.index], by_agree["error_rate"], color="tab:orange")
axes[1].set_title("Misclustering rate by neighbor agreement")
axes[1].set_xlabel("Fraction of co-authors in the same venue")
for ax in axes:
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.savefig("failure_analysis.png", dpi=200)
print("\nSaved results_failure_nodes.csv and failure_analysis.png")
