from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from exporters.deepcytocave.catalog import (
    KMEANS_ASSIGNMENT_SEMANTICS,
    AmbiguousComparisonError,
    ConfoundedComparisonError,
    MissingMetadataError,
    load_catalog,
    scan_graph_corpus,
    write_catalog,
)


def write_run(
    root: Path,
    *,
    case_id: str = "UPENN-GBM-00013_11",
    node_count: int = 4,
    max_nodes: int = 64000,
    seed: int = 0,
    knn_k: int = 20,
    cluster_counts: tuple[int, ...] = (16,),
    include_max_nodes: bool = True,
) -> Path:
    case_dir = root / f"{case_id}_n{max_nodes}_s{seed}_k{knn_k}_cuda" / case_id
    case_dir.mkdir(parents=True)

    (case_dir / "nodes.csv").write_text(
        "node_id,x,y,z\n"
        "0,0,0,0\n"
        "1,1,0,0\n"
        "2,0,1,0\n"
        "3,0,0,1\n",
        encoding="utf-8",
    )
    (case_dir / f"edges_k{knn_k}.csv").write_text(
        "source,target,weight\n0,1,0.9\n1,2,0.8\n",
        encoding="utf-8",
    )
    metrics = {
        "case_id": case_id,
        "status": "ok",
        "sampled_nodes": node_count,
        "k_requested": knn_k,
        "k_effective": knn_k,
        "edge_count": 2,
    }
    if include_max_nodes:
        metrics["max_nodes"] = max_nodes
    (case_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    for cluster_count in cluster_counts:
        (case_dir / f"modules_kmeans_c{cluster_count}_s0.csv").write_text(
            "node_id,cluster\n0,0\n1,1\n2,0\n3,1\n",
            encoding="utf-8",
        )
        (case_dir / f"module_metrics_kmeans_c{cluster_count}_s0.json").write_text(
            json.dumps(
                {
                    "clusters": cluster_count,
                    "seed": 0,
                    "n_nodes": node_count,
                    "n_modules_nonempty": cluster_count,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    return case_dir


def test_scan_graph_corpus_builds_normalized_variants(tmp_path: Path) -> None:
    write_run(tmp_path, knn_k=20, cluster_counts=(16, 64))
    catalog = scan_graph_corpus(tmp_path)

    assert catalog.list_cases() == ["UPENN-GBM-00013_11"]
    assert [variant.parameters.kmeans_cluster_count for variant in catalog.variants] == [16, 64]
    assert catalog.variants[0].cluster_assignment_semantics == KMEANS_ASSIGNMENT_SEMANTICS
    assert catalog.variants[0].paths.nodes_file.endswith("nodes.csv")

    catalog_path = write_catalog(catalog, tmp_path / "catalog.json")
    assert load_catalog(catalog_path).variants == catalog.variants
    assert catalog_path.read_text(encoding="utf-8") == catalog.to_json()


def test_find_matched_k20_k40_comparison_for_upenn_gbm_00013(tmp_path: Path) -> None:
    write_run(tmp_path, knn_k=20, seed=0, cluster_counts=(16,))
    write_run(tmp_path, knn_k=40, seed=0, cluster_counts=(16,))
    catalog = scan_graph_corpus(tmp_path)

    comparison = catalog.find_matched_comparison(
        "UPENN-GBM-00013",
        "knn_k",
        20,
        40,
        {
            "node_count": 4,
            "requested_max_nodes": 64000,
            "seed": 0,
            "kmeans_cluster_count": 16,
        },
    )

    assert comparison.left_variant.parameters.knn_k == 20
    assert comparison.right_variant.parameters.knn_k == 40
    assert comparison.case_id == "UPENN-GBM-00013_11"
    assert comparison.confounds == {}


def test_confounded_comparison_rejects_seed_change(tmp_path: Path) -> None:
    write_run(tmp_path, knn_k=20, seed=0, cluster_counts=(16,))
    write_run(tmp_path, knn_k=40, seed=1729, cluster_counts=(16,))
    catalog = scan_graph_corpus(tmp_path)

    with pytest.raises(ConfoundedComparisonError, match="seed"):
        catalog.find_matched_comparison(
            "UPENN-GBM-00013_11",
            "knn_k",
            20,
            40,
            {
                "node_count": 4,
                "requested_max_nodes": 64000,
                "kmeans_cluster_count": 16,
            },
        )


def test_ambiguous_comparison_requires_fixed_parameters(tmp_path: Path) -> None:
    write_run(tmp_path, knn_k=20, seed=0, cluster_counts=(16,))
    write_run(tmp_path, knn_k=40, seed=0, cluster_counts=(16,))
    write_run(tmp_path, knn_k=20, seed=1729, cluster_counts=(16,))
    write_run(tmp_path, knn_k=40, seed=1729, cluster_counts=(16,))
    catalog = scan_graph_corpus(tmp_path)

    with pytest.raises(AmbiguousComparisonError, match="fixed_parameters"):
        catalog.find_matched_comparison(
            "UPENN-GBM-00013_11",
            "knn_k",
            20,
            40,
            {
                "node_count": 4,
                "requested_max_nodes": 64000,
                "kmeans_cluster_count": 16,
            },
        )


def test_missing_required_metadata_is_not_inferred(tmp_path: Path) -> None:
    write_run(tmp_path, include_max_nodes=False)

    with pytest.raises(MissingMetadataError, match="max_nodes"):
        scan_graph_corpus(tmp_path)
