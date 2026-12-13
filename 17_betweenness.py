"""Step 17: Test whether authors with high betweenness (bridges) are misplaced more often."""
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DATA = "data"
H = nx.read_edgelist(f"{DATA}/subgraph_edges.txt", nodetype=int)
G = H.subgraph(max(nx.connected_components(H), key=len)).copy()
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

print("Betweenness centrality (sampled, a few minutes)...")
t0 = time.time()
btw = nx.betweenness_centrality(G, k=1500, seed=42, normalized=True)
print(f"   done in {time.time() - t0:.0f}s")

fail = pd.read_csv("results_failure_nodes.csv").set_index("node")
df = pd.DataFrame({
    "betweenness": pd.Series(btw),
    "degree": fail["degree"],
    "agreement": fail["neighbor_agreement"],
    "wrong": fail["true"] != fail["cluster_venue"],
}).dropna()
print(f"   {len(df)} authors, overall error {df['wrong'].mean():.1%} (step 10: 47.1%)")

rho_deg, _ = spearmanr(df["betweenness"], df["degree"])
rho_agr, p_agr = spearmanr(df["betweenness"], df["agreement"])
print(f"   Betweenness vs degree:    Spearman rho = {rho_deg:.2f}")
print(f"   Betweenness vs agreement: Spearman rho = {rho_agr:.2f} (p = {p_agr:.1e})")

df["btw_quartile"] = pd.qcut(df["betweenness"].rank(method="first"), 4,
                             labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
by_btw = df.groupby("btw_quartile", observed=True).agg(
    authors=("wrong", "size"), error=("wrong", "mean"),
    median_degree=("degree", "median"), mean_agreement=("agreement", "mean"))
print("\n   Error by betweenness quartile:")
print(by_btw.to_string())

df["deg_quartile"] = pd.qcut(df["degree"].rank(method="first"), 4,
                             labels=["D1 (fewest)", "D2", "D3", "D4 (most)"])
df["btw_half"] = df.groupby("deg_quartile", observed=True)["betweenness"].transform(
    lambda s: np.where(s.rank(method="first") > len(s) / 2, "high", "low"))
within = (df.groupby(["deg_quartile", "btw_half"], observed=True)["wrong"]
            .mean().unstack())[["low", "high"]]
within["difference"] = within["high"] - within["low"]
print("\n   Error for low vs high betweenness, within each degree quartile:")
print(within.to_string())

by_btw.to_csv("results_betweenness.csv")
within.to_csv("results_betweenness_within_degree.csv")
print("\nSaved results_betweenness.csv, results_betweenness_within_degree.csv")
