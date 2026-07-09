import pandas as pd
from pathlib import Path

case = "UPENN-GBM-00006_11"
runs = {
    "k20": Path(f"outputs/{case}_n64000_s0_k20_cuda/{case}"),
    "k80": Path(f"outputs/{case}_n64000_s0_k80_cuda/{case}"),
}

for name, d in runs.items():
    nodes_path = d / "nodes.csv"
    cluster_path = d / "modules_kmeans_c16_s0.csv"

    print("\n==", name, "==")
    print("dir:", d)
    print("nodes exists:", nodes_path.exists())
    print("cluster exists:", cluster_path.exists())

    nodes = pd.read_csv(nodes_path)
    clus = pd.read_csv(cluster_path)

    print("nodes shape:", nodes.shape)
    print("nodes columns:", list(nodes.columns))
    print("nodes head:")
    print(nodes.head())

    print("cluster shape:", clus.shape)
    print("cluster columns:", list(clus.columns))
    print("cluster head:")
    print(clus.head())
    print("cluster tail:")
    print(clus.tail())

    for col in clus.columns:
        if pd.api.types.is_numeric_dtype(clus[col]):
            print(f"cluster numeric col {col}: min={clus[col].min()} max={clus[col].max()} nunique={clus[col].nunique()}")

    for col in nodes.columns:
        if col.lower() in {"label", "node_id", "id", "index"} or "label" in col.lower() or "node" in col.lower():
            print(f"nodes id-like col {col}: min={nodes[col].min()} max={nodes[col].max()} nunique={nodes[col].nunique()}")