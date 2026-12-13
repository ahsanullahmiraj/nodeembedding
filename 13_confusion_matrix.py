"""Step 13: Venue x cluster confusion matrix, showing where k-Means mistakes come from."""
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score as NMI

DATA = "data"

print("1. Rebuilding the step 10 clustering...")
H = nx.read_edgelist(f"{DATA}/subgraph_edges.txt", nodetype=int)
nodes = sorted(H.nodes())
row_of = {n: i for i, n in enumerate(nodes)}
lcc = sorted(max(nx.connected_components(H), key=len))

labels = pd.read_csv(f"{DATA}/node_labels.csv").set_index("node")["community"]
y_true = labels.loc[lcc].to_numpy()
emb = np.load(f"{DATA}/emb_node2vec.npy")[[row_of[n] for n in lcc]]
K = len(np.unique(y_true))

y_pred = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(emb)
print(f"   Giant component: {len(lcc)} nodes, K={K}")
print(f"   NMI = {NMI(y_true, y_pred):.4f}   (steps 09/10 reported 0.4454)")

ct = pd.crosstab(pd.Series(y_true, name="venue"), pd.Series(y_pred, name="cluster"))
majority = ct.idxmax(axis=0).to_dict()
r, c = linear_sum_assignment(-ct.to_numpy())
one_to_one = {ct.columns[j]: ct.index[i] for i, j in zip(r, c)}

fail = pd.read_csv("results_failure_nodes.csv").set_index("node")
step10 = fail.loc[lcc, "cluster_venue"].to_numpy()
candidates = {"majority vote": majority, "one-to-one matching": one_to_one}
match = {
    name: (np.array([m[k] for k in y_pred]) == step10).mean()
    for name, m in candidates.items()
}
for name, rate in match.items():
    print(f"   Cluster->venue rule '{name}' agrees with step 10 on {rate:.1%} of nodes")
rule = max(match, key=match.get)
if match[rule] < 0.99:
    print("   WARNING: neither rule reproduces step 10 exactly. Rerun step 10.")
mapping = candidates[rule]
print(f"   Using: {rule}")

pred_venue = np.array([mapping[k] for k in y_pred])
error = pred_venue != y_true
agreement = fail.loc[lcc, "neighbor_agreement"].to_numpy()
print(f"   Error rate: {error.mean():.1%}   (step 10 reported 47.1%)")

venues = ct.sum(axis=1).sort_values(ascending=False).index.tolist()
venue_rank = {v: i for i, v in enumerate(venues)}
cluster_size = ct.sum(axis=0)
clusters = sorted(
    ct.columns, key=lambda k: (venue_rank[mapping[k]], -cluster_size[k])
)
cm = ct.loc[venues, clusters]
cm.to_csv("results_confusion_counts.csv")

print("\n3. Per venue (sorted by error rate)")
owned = pd.Series(mapping).value_counts()
rows = []
for v in venues:
    mask = y_true == v
    wrong_dest = pd.Series(pred_venue[mask & error]).value_counts()
    rows.append({
        "venue": v,
        "nodes": int(mask.sum()),
        "error": error[mask].mean(),
        "clusters_owned": int(owned.get(v, 0)),
        "best_cluster_share": (cm.loc[v] / mask.sum()).max(),
        "main_wrong_dest": wrong_dest.index[0] if len(wrong_dest) else None,
        "share_of_its_errors": wrong_dest.iloc[0] / wrong_dest.sum()
        if len(wrong_dest) else 0.0,
    })
venue_df = pd.DataFrame(rows).set_index("venue")
venue_df["main_wrong_dest"] = venue_df["main_wrong_dest"].astype("Int64")

v_idx = {v: i for i, v in enumerate(venues)}
venue_of = dict(zip(lcc, y_true))
E = np.zeros((K, K))
for u, w in H.subgraph(lcc).edges():
    a, b = v_idx[venue_of[u]], v_idx[venue_of[w]]
    E[a, b] += 1
    E[b, a] += 1
edge_share = E / E.sum(axis=1, keepdims=True)
venue_df["internal_edges"] = np.diag(edge_share)

print(venue_df.sort_values("error", ascending=False).round(3).to_string())

print("\n4. Per cluster (sorted by purity)")
crow = []
for k in clusters:
    col = ct[k].sort_values(ascending=False)
    crow.append({
        "cluster": k,
        "size": int(col.sum()),
        "mapped_venue": mapping[k],
        "purity": col.iloc[0] / col.sum(),
        "2nd_venue": col.index[1] if col.iloc[1] > 0 else None,
        "2nd_share": col.iloc[1] / col.sum(),
    })
cluster_df = pd.DataFrame(crow)
cluster_df["2nd_venue"] = cluster_df["2nd_venue"].astype("Int64")
print(cluster_df.sort_values("purity").round(3).to_string(index=False))

print("\n5. Where the errors come from")
n_err = int(error.sum())
orphans = [v for v in venues if owned.get(v, 0) == 0]
split = [v for v in venues if owned.get(v, 0) >= 2]
orphan_err = int(error[np.isin(y_true, orphans)].sum())
print(f"   Total errors: {n_err}")
print(f"   Venues owning NO cluster (all their authors count as errors): "
      f"{orphans if orphans else 'none'}")
print(f"      -> {orphan_err} errors ({orphan_err / n_err:.1%} of all)")
print(f"   Venues owning 2+ clusters: {split if split else 'none'}")

pairs = (
    pd.DataFrame({"true": y_true[error], "placed_with": pred_venue[error]})
    .value_counts()
    .rename("errors")
    .reset_index()
)
pairs["share_of_all_errors"] = pairs["errors"] / n_err
pairs["cumulative"] = pairs["share_of_all_errors"].cumsum()
pairs["edge_share_true_to_placed"] = [
    edge_share[v_idx[a], v_idx[b]] for a, b in zip(pairs["true"], pairs["placed_with"])
]
print("\n   Top 10 (true venue -> venue it was placed with):")
print(pairs.head(10).round(3).to_string(index=False))

high = agreement > 0.75
print(f"\n   High-agreement authors (>75% of neighbours share their venue): "
      f"{int(high.sum())}")
print(f"      errors: {int(error[high].sum())} "
      f"({error[high].sum() / n_err:.1%} of all errors), "
      f"error rate {error[high].mean():.1%}")
print(f"      of these, from venues owning no cluster: "
      f"{int(error[high & np.isin(y_true, orphans)].sum())}")
top5 = set(zip(pairs["true"].head(5), pairs["placed_with"].head(5)))
in_top5 = np.array([(t, p) in top5 for t, p in zip(y_true, pred_venue)])
print(f"      of these, inside the top-5 confused pairs: "
      f"{int(error[high & in_top5].sum())}")

print("\n6. Do confused venue pairs share more co-authorship edges?")
off = ~np.eye(K, dtype=bool)
placed = np.zeros((K, K))
for t, p in zip(y_true[error], pred_venue[error]):
    placed[v_idx[t], v_idx[p]] += 1
confusion_rate = placed / np.array([(y_true == v).sum() for v in venues])[:, None]
rho, pval = spearmanr(confusion_rate[off], edge_share[off])
print(f"   Across all {off.sum()} venue pairs: Spearman rho = {rho:.2f} (p = {pval:.1e})")
print(f"   Median edge share between two different venues: "
      f"{np.median(edge_share[off]):.3f}")
rho_v, p_v = spearmanr(venue_df["internal_edges"], venue_df["error"])
print(f"   Per venue, internal-edge share vs error rate: "
      f"Spearman rho = {rho_v:.2f} (p = {p_v:.1e})")

venue_df.to_csv("results_venue_summary.csv")

share = cm.div(cm.sum(axis=1), axis=0).to_numpy()
cmap = LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)
fig, ax = plt.subplots(figsize=(11, 8.5))
im = ax.imshow(share, cmap=cmap, vmin=0, vmax=1, aspect="auto")

for i in range(K):
    for j in range(K):
        if share[i, j] >= 0.05:
            ax.text(j, i, f"{share[i, j] * 100:.0f}", ha="center", va="center",
                    fontsize=8, color="white" if share[i, j] > 0.45 else "#1f2328")
        if mapping[clusters[j]] == venues[i]:
            ax.add_patch(Rectangle((j - 0.44, i - 0.44), 0.88, 0.88, fill=False,
                                   edgecolor="#e8590c", linewidth=2.2, zorder=3))

ax.set_xticks(range(K))
ax.set_xticklabels([f"C{k}\n→{mapping[k]}" for k in clusters], fontsize=8)
ax.set_yticks(range(K))
ax.set_yticklabels([f"{v} (n={int(cm.loc[v].sum())})" for v in venues], fontsize=8)
ax.set_xlabel("k-Means cluster  (→ venue it is mapped to)")
ax.set_ylabel("True venue (largest at top)")
ax.set_title("Where each venue's authors end up: % of the venue in each cluster\n"
             "Node2Vec (p=1, q=0.5) + k-Means, giant component; "
             "outlined = counted as correct", fontsize=11)
ax.set_xticks(np.arange(-0.5, K, 1), minor=True)
ax.set_yticks(np.arange(-0.5, K, 1), minor=True)
ax.grid(which="minor", color="white", linewidth=2)
ax.tick_params(which="minor", length=0)
for s in ax.spines.values():
    s.set_visible(False)
cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cbar.set_label("Share of the venue's authors")
cbar.outline.set_visible(False)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=200)

print("\nSaved results_confusion_counts.csv, results_venue_summary.csv, "
      "confusion_matrix.png")
