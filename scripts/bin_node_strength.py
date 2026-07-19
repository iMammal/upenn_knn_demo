import pandas as pd
from pathlib import Path

lut = Path("deepcytocave_exports/UPENN_GBM_00013_C16_KCOMPARE/data/LookupTable_upenn_gbm_00013_c16_kcompare.csv")
df = pd.read_csv(lut, sep=";")

cols = [c for c in df.columns if "strength" in c.lower() or "degree" in c.lower()]
print("metric columns:", cols)

for c in cols:
    x = pd.to_numeric(df[c], errors="coerce")
    print("\n", c)
    print(x.describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]))

if "strength_export_k20" in df.columns and "strength_export_k40" in df.columns:
    a = pd.to_numeric(df["strength_export_k20"], errors="coerce")
    b = pd.to_numeric(df["strength_export_k40"], errors="coerce")
    print("\ncorrelation strength k20/k40:", a.corr(b))
    d = b - a
    print("\ndelta strength k40-k20")
    print(d.describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]))
    print("\nTop absolute changes:")
    out = df[["label","node_id","x","y","z","KMeans_k20_c16_s0_Clustering","KMeans_k40_c16_s0_Clustering","strength_export_k20","strength_export_k40"]].copy()
    out["delta_strength_k40_minus_k20"] = d
    print(out.reindex(d.abs().sort_values(ascending=False).index).head(20).to_string(index=False))
