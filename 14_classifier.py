"""Step 14: Predict venues with logistic regression on the embeddings vs. k-Means and a neighbour vote."""
import os
import time
from collections import Counter

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = "data"

print("0. Loading giant component, labels and embeddings...")
H = nx.read_edgelist(f"{DATA}/subgraph_edges.txt", nodetype=int)
nodes = sorted(H.nodes())
lcc = sorted(max(nx.connected_components(H), key=len))
pos = {n: i for i, n in enumerate(lcc)}

labels = pd.read_csv(f"{DATA}/node_labels.csv").set_index("node")["community"]
y = labels.loc[lcc].to_numpy()
n = len(y)


def load_embedding(name):
    emb = np.load(f"{DATA}/emb_{name}.npy")
    order_file = f"{DATA}/emb_{name}_nodes.txt"
    order = np.loadtxt(order_file, dtype=int) if os.path.exists(order_file) else nodes
    row = {int(node): i for i, node in enumerate(order)}
    return emb[[row[node] for node in lcc]]


X = {"DeepWalk": load_embedding("deepwalk"), "Node2Vec": load_embedding("node2vec")}

G_lcc = H.subgraph(lcc)
nbrs = [[pos[m] for m in G_lcc.neighbors(node)] for node in lcc]

mem = pd.read_csv("results_true_membership.csv").set_index("node")
true_sets = [set(map(int, str(s).split(";"))) for s in mem.loc[lcc, "top15_venues"]]

fail = pd.read_csv("results_failure_nodes.csv").set_index("node")
y_kmeans = fail.loc[lcc, "cluster_venue"].to_numpy()

print(f"   {n} nodes, {len(np.unique(y))} venues, "
      f"embedding dims: {X['DeepWalk'].shape[1]} / {X['Node2Vec'].shape[1]}")


def make_classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def neighbour_vote(train_idx, test_idx):
    is_train = np.zeros(n, dtype=bool)
    is_train[train_idx] = True
    fallback = Counter(y[train_idx]).most_common(1)[0][0]
    pred = []
    for i in test_idx:
        seen = [y[j] for j in nbrs[i] if is_train[j]]
        pred.append(Counter(seen).most_common(1)[0][0] if seen else fallback)
    return np.array(pred)


def scores(y_true, y_pred, idx):
    return {
        "accuracy": np.mean(y_true == y_pred),
        "macro_F1": f1_score(y_true, y_pred, average="macro"),
        "lenient_accuracy": np.mean([p in true_sets[i] for p, i in zip(y_pred, idx)]),
    }


print("\n1. 5-fold cross-validation on the giant component...")
t0 = time.time()
folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X["Node2Vec"], y))
cv_pred = {name: np.empty(n, dtype=y.dtype) for name in ["Neighbour vote", "DeepWalk", "Node2Vec"]}
for train_idx, test_idx in folds:
    cv_pred["Neighbour vote"][test_idx] = neighbour_vote(train_idx, test_idx)
    for name in ["DeepWalk", "Node2Vec"]:
        clf = make_classifier().fit(X[name][train_idx], y[train_idx])
        cv_pred[name][test_idx] = clf.predict(X[name][test_idx])

all_idx = np.arange(n)
majority = Counter(y).most_common(1)[0][0]
rows = {
    "Majority class": scores(y, np.full(n, majority), all_idx),
    "k-Means (step 10, no labels)": scores(y, y_kmeans, all_idx),
    "Neighbour vote (no embedding)": scores(y, cv_pred["Neighbour vote"], all_idx),
    "LogReg on DeepWalk": scores(y, cv_pred["DeepWalk"], all_idx),
    "LogReg on Node2Vec": scores(y, cv_pred["Node2Vec"], all_idx),
}
main = pd.DataFrame(rows).T
main.index.name = "method"
print(main.round(3).to_string())
print(f"   ({time.time() - t0:.0f}s)")
for name in ["DeepWalk", "Node2Vec"]:
    if main.loc[f"LogReg on {name}", "accuracy"] < 0.2:
        print(f"   WARNING: {name} is near chance - embedding rows may be misaligned.")
main.to_csv("results_classifier.csv")

print("\n2. Per venue: share of each venue's authors predicted correctly")
owned = set(y_kmeans)
venue_rows = []
for v in pd.Series(y).value_counts().index:
    m = y == v
    venue_rows.append({
        "venue": v,
        "nodes": int(m.sum()),
        "owns_cluster": v in owned,
        "kmeans": np.mean(y_kmeans[m] == v),
        "neighbour_vote": np.mean(cv_pred["Neighbour vote"][m] == v),
        "logreg_deepwalk": np.mean(cv_pred["DeepWalk"][m] == v),
        "logreg_node2vec": np.mean(cv_pred["Node2Vec"][m] == v),
    })
venue_df = pd.DataFrame(venue_rows).set_index("venue")
print(venue_df.round(3).to_string())
venue_df.to_csv("results_classifier_venues.csv")

orph = venue_df[~venue_df["owns_cluster"]]
print(f"   Venues with no k-Means cluster: {list(orph.index)}")
print(f"      k-Means gets {orph['kmeans'].mean():.1%} of them right on average; "
      f"LogReg on Node2Vec gets {orph['logreg_node2vec'].mean():.1%}")

print("\n3. Most common mistakes: LogReg on Node2Vec vs k-Means")
wrong = cv_pred["Node2Vec"] != y
clf_pairs = Counter(zip(y[wrong], cv_pred["Node2Vec"][wrong]))
km_pairs = Counter(zip(y[y_kmeans != y], y_kmeans[y_kmeans != y]))
pair_rows = [
    {
        "true": t,
        "predicted": p,
        "logreg_errors": c,
        "share_of_logreg_errors": c / wrong.sum(),
        "kmeans_errors": km_pairs.get((t, p), 0),
    }
    for (t, p), c in clf_pairs.most_common(8)
]
print(pd.DataFrame(pair_rows).round(3).to_string(index=False))
print(f"   Total errors: LogReg {int(wrong.sum())} vs k-Means {int((y_kmeans != y).sum())}")

print("\n4. Score vs. fraction of labelled training nodes (5 random splits each)...")
t0 = time.time()
curve = []
for frac in [0.1, 0.3, 0.5, 0.7, 0.9]:
    splitter = StratifiedShuffleSplit(n_splits=5, train_size=frac, random_state=0)
    for split, (train_idx, test_idx) in enumerate(splitter.split(X["Node2Vec"], y)):
        preds = {"Neighbour vote": neighbour_vote(train_idx, test_idx)}
        for name in ["DeepWalk", "Node2Vec"]:
            clf = make_classifier().fit(X[name][train_idx], y[train_idx])
            preds[name] = clf.predict(X[name][test_idx])
        for method, p in preds.items():
            curve.append({
                "train_fraction": frac, "split": split, "method": method,
                "micro_F1": f1_score(y[test_idx], p, average="micro"),
                "macro_F1": f1_score(y[test_idx], p, average="macro"),
            })
curve = pd.DataFrame(curve)
summary = curve.groupby(["method", "train_fraction"])[["micro_F1", "macro_F1"]].agg(["mean", "std"])
print(summary.round(3).to_string())
print(f"   ({time.time() - t0:.0f}s)")
curve.to_csv("results_classifier_curve.csv", index=False)

colors = {"DeepWalk": "#2a78d6", "Node2Vec": "#eb6834", "Neighbour vote": "#1baf7a"}
kmeans_ref = {"micro_F1": main.loc["k-Means (step 10, no labels)", "accuracy"],
              "macro_F1": main.loc["k-Means (step 10, no labels)", "macro_F1"]}
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
fig.patch.set_facecolor("#fcfcfb")
for ax, metric, title in zip(axes, ["micro_F1", "macro_F1"], ["Micro-F1 (= accuracy)", "Macro-F1"]):
    ax.set_facecolor("#fcfcfb")
    ends = {}
    for method, color in colors.items():
        s = summary.loc[method][metric]
        ax.errorbar(s.index, s["mean"], yerr=s["std"], color=color, linewidth=2,
                    marker="o", markersize=6, capsize=3, label=method)
        ends[method] = s["mean"].iloc[-1]
    ax.axhline(kmeans_ref[metric], color="#52514e", linestyle="--", linewidth=1.2,
               label="k-Means (step 10, no labels)")
    placed = []
    for method, yv in sorted(ends.items(), key=lambda kv: kv[1]):
        if placed and yv - placed[-1] < 0.04:
            yv = placed[-1] + 0.04
        placed.append(yv)
        ax.annotate(method, (0.9, ends[method]), xytext=(0.935, yv),
                    textcoords="data", va="center", fontsize=8, color="#52514e")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Fraction of nodes with known venue (training set)")
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    ax.set_xlim(0.05, 1.12)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
axes[0].set_ylabel("Score on held-out nodes")
handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.suptitle("Venue prediction on the giant component: logistic regression on embeddings "
             "vs. baselines (mean ± std over 5 splits)", fontsize=11)
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig("classifier_curve.png", dpi=200, facecolor=fig.get_facecolor())

print("\nSaved results_classifier.csv, results_classifier_venues.csv, "
      "results_classifier_curve.csv, classifier_curve.png")
