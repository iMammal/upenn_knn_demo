#!/usr/bin/env python3
import csv
import re
from pathlib import Path

ROOT = Path("outputs")
print(f"Scanning ROOT={ROOT.resolve()}")
print(f"ROOT exists: {ROOT.exists()}")
print("First run dirs:")
for p in sorted(ROOT.glob("*"))[:10]:
    print(" ", p, "dir=", p.is_dir())
print("First module files:")
for p in sorted(ROOT.rglob("modules_kmeans*.csv"))[:20]:
    print(" ", p)

run_re = re.compile(
    r"(?P<case>UPENN-GBM-[^_]+_\d+)_n(?P<n>\d+)_s(?P<seed>\d+)_k(?P<k>\d+)"
)

cluster_re = re.compile(r"modules_kmeans_c(?P<c>\d+)_s(?P<cseed>\d+)\.csv$")

rows = []

for run_dir in sorted(ROOT.glob("UPENN-GBM-*")):
    if not run_dir.is_dir():
        continue

    m = run_re.search(run_dir.name)
    case_id = m.group("case") if m else ""
    n = int(m.group("n")) if m else None
    seed = int(m.group("seed")) if m else None
    k = int(m.group("k")) if m else None



    for cluster_file in sorted(run_dir.rglob("modules_kmeans_c*_s*.csv")):
        analysis_dir = cluster_file.parent
        nodes = analysis_dir / "nodes.csv"
        node_rows = None
        if nodes.exists():
            try:
                with nodes.open("r", newline="") as f:
                    node_rows = max(0, sum(1 for _ in f) - 1)
            except Exception:
                node_rows = None

        edge_files = sorted(p.name for p in analysis_dir.glob("edges*.csv"))

        cm = cluster_re.match(cluster_file.name)
        if not cm:
            continue

        c = int(cm.group("c"))
        cseed = int(cm.group("cseed"))

        if c != 16:
            continue

        rows.append({
            "case_id": case_id,
            "run_dir": str(run_dir),
            "analysis_dir": str(analysis_dir),
            "run_name": run_dir.name,
            "node_count_folder": n,
            "node_count_rows": node_rows,
            "seed": seed,
            "knn_k": k,
            "cluster_count": c,
            "cluster_seed": cseed,
            "cluster_file": cluster_file.name,
            "edges_k_file": f"edges_k{k}.csv" if k is not None and f"edges_k{k}.csv" in edge_files else "",
            "edge_files": "|".join(edge_files),
            "nodes_exists": nodes.exists(),
            "cluster_size_bytes": cluster_file.stat().st_size,
        })

out = Path("c16_run_inventory.csv")
with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "case_id",
        "run_dir",
        "analysis_dir",
        "run_name",
        "node_count_folder",
        "node_count_rows",
        "seed",
        "knn_k",
        "cluster_count",
        "cluster_seed",
        "cluster_file",
        "edges_k_file",
        "edge_files",
        "nodes_exists",
        "cluster_size_bytes",
    ])
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {out} with {len(rows)} c16 candidate runs")

# Print useful groups.
from collections import defaultdict
groups = defaultdict(list)
for r in rows:
    key = (r["node_count_folder"], r["seed"], r["knn_k"], r["cluster_count"], r["cluster_seed"], bool(r["edges_k_file"]))
    groups[key].append(r)

print()
print("Top compatible C16 groups:")
for key, members in sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)[:20]:
    n, seed, k, c, cseed, has_edge = key
    print(f"n={n} seed={seed} k={k} c={c} cseed={cseed} has_edges_k={has_edge}: {len(members)} runs")
    for r in members[:8]:
        print(f"  {r['case_id']}  {r['run_name']}")
    if len(members) > 8:
        print(f"  ... {len(members) - 8} more")
