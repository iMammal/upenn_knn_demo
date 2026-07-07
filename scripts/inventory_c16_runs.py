#!/usr/bin/env python3
import csv
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path("outputs")

run_re = re.compile(
    r"(?P<case>UPENN-GBM-[^_]+_\d+)_n(?P<n>\d+)_s(?P<seed>\d+)_k(?P<k>\d+)"
)

cluster_re = re.compile(r"modules_kmeans_c(?P<c>\d+)_s(?P<cseed>\d+)\.csv$")

rows = []

print(f"Scanning ROOT={ROOT.resolve()}")
print(f"ROOT exists: {ROOT.exists()}")

for outer_run_dir in sorted(ROOT.glob("UPENN-GBM-*")):
    if not outer_run_dir.is_dir():
        continue

    m = run_re.search(outer_run_dir.name)
    case_id = m.group("case") if m else ""
    n = int(m.group("n")) if m else None
    seed = int(m.group("seed")) if m else None
    k = int(m.group("k")) if m else None

    for cluster_file in sorted(outer_run_dir.rglob("modules_kmeans_c*_s*.csv")):
        cm = cluster_re.match(cluster_file.name)
        if not cm:
            continue

        c = int(cm.group("c"))
        cseed = int(cm.group("cseed"))

        if c != 16:
            continue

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
        expected_edge_file = f"edges_k{k}.csv" if k is not None else ""

        metrics_file = analysis_dir / f"module_metrics_kmeans_c{c}_s{cseed}.json"

        rows.append({
            "case_id": case_id,
            "outer_run_dir": str(outer_run_dir),
            "analysis_dir": str(analysis_dir),
            "run_name": outer_run_dir.name,
            "node_count_folder": n,
            "node_count_rows": node_rows,
            "seed": seed,
            "knn_k": k,
            "cluster_count": c,
            "cluster_seed": cseed,
            "cluster_file": cluster_file.name,
            "metrics_file": metrics_file.name if metrics_file.exists() else "",
            "edges_k_file": expected_edge_file if expected_edge_file in edge_files else "",
            "edge_files": "|".join(edge_files),
            "nodes_exists": nodes.exists(),
            "cluster_size_bytes": cluster_file.stat().st_size,
        })

out = Path("c16_run_inventory.csv")
fieldnames = [
    "case_id",
    "outer_run_dir",
    "analysis_dir",
    "run_name",
    "node_count_folder",
    "node_count_rows",
    "seed",
    "knn_k",
    "cluster_count",
    "cluster_seed",
    "cluster_file",
    "metrics_file",
    "edges_k_file",
    "edge_files",
    "nodes_exists",
    "cluster_size_bytes",
]

with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"\nWrote {out} with {len(rows)} c16 candidate runs")

groups = defaultdict(list)
for r in rows:
    key = (
        r["node_count_folder"],
        r["node_count_rows"],
        r["seed"],
        r["knn_k"],
        r["cluster_count"],
        r["cluster_seed"],
        bool(r["edges_k_file"]),
        bool(r["metrics_file"]),
    )
    groups[key].append(r)

print("\nTop compatible C16 groups:")
for key, members in sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)[:20]:
    n, node_rows, seed, k, c, cseed, has_edge, has_metrics = key
    print(
        f"n={n} node_rows={node_rows} seed={seed} k={k} "
        f"c={c} cseed={cseed} has_edges_k={has_edge} has_metrics={has_metrics}: "
        f"{len(members)} runs"
    )
    for r in members[:10]:
        print(f"  {r['case_id']}  {r['run_name']}")
    if len(members) > 10:
        print(f"  ... {len(members) - 10} more")