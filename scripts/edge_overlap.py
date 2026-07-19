import pandas as pd
from pathlib import Path

d = Path("deepcytocave_exports/UPENN_GBM_00013_C16_KCOMPARE/data/UPENN_GBM_00013_C16_KCOMPARE")

e20 = pd.read_csv(d / "UPENN-GBM-00013_11__n21760_s0_k20_edges.csv", header=None, names=["s","t","w"])
e40 = pd.read_csv(d / "UPENN-GBM-00013_11__n21760_s0_k40_edges.csv", header=None, names=["s","t","w"])

set20 = set(map(tuple, e20[["s","t"]].to_numpy()))
set40 = set(map(tuple, e40[["s","t"]].to_numpy()))

inter = len(set20 & set40)
union = len(set20 | set40)

print("k20 edges:", len(set20))
print("k40 edges:", len(set40))
print("shared edges:", inter)
print("edge Jaccard:", inter / union if union else None)