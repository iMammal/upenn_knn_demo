from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from exporters.deepcytocave.catalog import (
    CATALOG_SCHEMA_VERSION,
    KMEANS_ASSIGNMENT_SEMANTICS,
    AmbiguousComparisonError,
    Catalog,
    ClusterSummary,
    ComparisonRequest,
    ConfoundedComparisonError,
    MissingMetadataError,
    TopologySummary,
    UnsupportedSchemaVersionError,
    VariantRecord,
    deterministic_json,
    generate_catalog_schema,
    load_catalog,
    model_to_data,
    scan_graph_corpus,
    write_catalog,
    write_catalog_schema,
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


def test_variant_record_canonical_serialization(tmp_path: Path) -> None:
    write_run(tmp_path, knn_k=20, cluster_counts=(16,))
    catalog = scan_graph_corpus(tmp_path, serialized_corpus_root="outputs")
    variant = catalog.variants[0]

    assert isinstance(variant, VariantRecord)
    assert deterministic_json(model_to_data(variant)) == (
        "{\n"
        '  "cluster_assignment_semantics": "kmeans_cluster_assignments_not_graph_communities",\n'
        '  "edge_count": 2,\n'
        '  "k_effective": 20,\n'
        '  "k_requested": 20,\n'
        '  "kmeans_seed": 0,\n'
        '  "parameters": {\n'
        '    "case_id": "UPENN-GBM-00013_11",\n'
        '    "kmeans_cluster_count": 16,\n'
        '    "knn_k": 20,\n'
        '    "node_count": 4,\n'
        '    "requested_max_nodes": 64000,\n'
        '    "seed": 0\n'
        "  },\n"
        '  "paths": {\n'
        '    "case_dir": "UPENN-GBM-00013_11_n64000_s0_k20_cuda/UPENN-GBM-00013_11",\n'
        '    "cluster_file": "UPENN-GBM-00013_11_n64000_s0_k20_cuda/UPENN-GBM-00013_11/modules_kmeans_c16_s0.csv",\n'
        '    "edges_file": "UPENN-GBM-00013_11_n64000_s0_k20_cuda/UPENN-GBM-00013_11/edges_k20.csv",\n'
        '    "metrics_file": "UPENN-GBM-00013_11_n64000_s0_k20_cuda/UPENN-GBM-00013_11/metrics.json",\n'
        '    "module_metrics_file": "UPENN-GBM-00013_11_n64000_s0_k20_cuda/UPENN-GBM-00013_11/module_metrics_kmeans_c16_s0.json",\n'
        '    "nodes_file": "UPENN-GBM-00013_11_n64000_s0_k20_cuda/UPENN-GBM-00013_11/nodes.csv",\n'
        '    "run_dir": "UPENN-GBM-00013_11_n64000_s0_k20_cuda"\n'
        "  },\n"
        '  "status": "ok",\n'
        '  "variant_id": "UPENN-GBM-00013_11__n4__max64000__s0__k20__c16"\n'
        "}\n"
    )


def test_public_contract_snapshot_serializations() -> None:
    request = ComparisonRequest(
        case_id="UPENN-GBM-00013",
        differing_parameter="knn_k",
        left_value=20,
        right_value=40,
        fixed_parameters={
            "node_count": 21760,
            "requested_max_nodes": 64000,
            "seed": 0,
            "kmeans_cluster_count": 16,
        },
    )
    topology = TopologySummary(
        topology_id="UPENN-GBM-00013_11__n21760__max64000__s0",
        case_id="UPENN-GBM-00013_11",
        node_count=21760,
        seed=0,
        requested_max_nodes=64000,
        available_knn_k=[20, 40],
        available_kmeans_cluster_counts=[16],
    )
    cluster = ClusterSummary(
        variant_id="UPENN-GBM-00013_11__n21760__max64000__s0__k20__c16",
        case_id="UPENN-GBM-00013_11",
        kmeans_cluster_count=16,
        kmeans_seed=0,
        n_nodes=21760,
        n_modules_nonempty=16,
        module_size_min=311,
        module_size_max=3549,
        module_size_entropy=2.593196361195611,
        source_module_metrics_file="UPENN-GBM-00013_11_n64000_s0_k20_cuda/UPENN-GBM-00013_11/module_metrics_kmeans_c16_s0.json",
    )

    assert deterministic_json(model_to_data(request)) == (
        "{\n"
        '  "allow_confounded": false,\n'
        '  "case_id": "UPENN-GBM-00013",\n'
        '  "differing_parameter": "knn_k",\n'
        '  "fixed_parameters": {\n'
        '    "kmeans_cluster_count": 16,\n'
        '    "node_count": 21760,\n'
        '    "requested_max_nodes": 64000,\n'
        '    "seed": 0\n'
        "  },\n"
        '  "left_value": 20,\n'
        '  "right_value": 40\n'
        "}\n"
    )
    assert model_to_data(topology) == {
        "available_kmeans_cluster_counts": [16],
        "available_knn_k": [20, 40],
        "case_id": "UPENN-GBM-00013_11",
        "cluster_assignment_semantics": KMEANS_ASSIGNMENT_SEMANTICS,
        "coordinate_columns": ["x", "y", "z"],
        "node_count": 21760,
        "requested_max_nodes": 64000,
        "seed": 0,
        "topology_id": "UPENN-GBM-00013_11__n21760__max64000__s0",
    }
    assert model_to_data(cluster)["cluster_assignment_semantics"] == KMEANS_ASSIGNMENT_SEMANTICS
    assert model_to_data(cluster)["source_module_metrics_file"].endswith(
        "module_metrics_kmeans_c16_s0.json"
    )


def test_small_catalog_serialization_is_versioned_and_portable(tmp_path: Path) -> None:
    write_run(tmp_path, knn_k=20, cluster_counts=(16,))
    catalog = scan_graph_corpus(tmp_path, serialized_corpus_root="outputs")
    serialized = catalog.to_json()

    assert '"schema_version": "0.1"' in serialized
    assert '"corpus_root": "outputs"' in serialized
    assert_no_absolute_project_paths(serialized)


def test_schema_version_loader_rejects_unsupported_major(tmp_path: Path) -> None:
    path = tmp_path / "catalog.bad.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "corpus_root": "outputs",
                "variants": [],
                "experimental_parameters": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(UnsupportedSchemaVersionError, match="unsupported"):
        load_catalog(path)


def test_unknown_contract_fields_are_rejected(tmp_path: Path) -> None:
    write_run(tmp_path, knn_k=20, cluster_counts=(16,))
    variant_payload = model_to_data(scan_graph_corpus(tmp_path).variants[0])
    variant_payload["unexpected_field"] = "drift"

    with pytest.raises(ValidationError):
        VariantRecord(**variant_payload)


def test_generated_schema_is_deterministic_and_contains_public_definitions(tmp_path: Path) -> None:
    schema_a = deterministic_json(generate_catalog_schema())
    schema_path = write_catalog_schema(tmp_path / "catalog.schema.json")
    schema_b = schema_path.read_text(encoding="utf-8")

    assert schema_a == schema_b
    schema = json.loads(schema_a)
    definitions = schema.get("$defs", schema.get("definitions", {}))
    for name in [
        "Catalog",
        "VariantRecord",
        "ComparisonRequest",
        "ComparisonResult",
        "TopologySummary",
        "ClusterSummary",
    ]:
        assert name in definitions


def test_load_catalog_runtime_root_override_keeps_serialized_paths_relative(tmp_path: Path) -> None:
    write_run(tmp_path, knn_k=20, cluster_counts=(16,))
    catalog_path = write_catalog(
        scan_graph_corpus(tmp_path, serialized_corpus_root="outputs"),
        tmp_path / "catalog.json",
    )

    catalog = load_catalog(catalog_path, runtime_root=tmp_path)
    resolved = catalog.resolve_artifact_path(catalog.variants[0].paths.nodes_file)

    assert resolved == tmp_path / "UPENN-GBM-00013_11_n64000_s0_k20_cuda" / "UPENN-GBM-00013_11" / "nodes.csv"
    assert_no_absolute_project_paths(catalog_path.read_text(encoding="utf-8"))


def test_demo_catalog_selection(tmp_path: Path) -> None:
    for case_id in (
        "UPENN-GBM-00002_11",
        "UPENN-GBM-00006_11",
        "UPENN-GBM-00009_11",
        "UPENN-GBM-00011_11",
        "UPENN-GBM-00013_11",
    ):
        write_run(tmp_path, case_id=case_id, knn_k=20, seed=0, cluster_counts=(16,))
    write_run(tmp_path, case_id="UPENN-GBM-00013_11", knn_k=40, seed=0, cluster_counts=(16,))

    catalog = scan_graph_corpus(tmp_path, serialized_corpus_root="outputs")
    from exporters.deepcytocave.catalog import build_demo_catalog

    demo = build_demo_catalog(catalog)

    assert len(demo.variants) == 6
    assert demo.schema_version == CATALOG_SCHEMA_VERSION
    assert {variant.parameters.knn_k for variant in demo.list_variants("UPENN-GBM-00013")} == {20, 40}


def assert_no_absolute_project_paths(serialized: str) -> None:
    assert "E:\\Users\\morri" not in serialized
    assert "E:/Users/morri" not in serialized
    assert "/Users/morri" not in serialized
    assert "PycharmProjects/upenn_knn_demo" not in serialized
    assert "PycharmProjects\\upenn_knn_demo" not in serialized
    assert not any(part.startswith("/") for part in serialized.split('"') if "UPENN-GBM" in part)
    assert not any(len(part) > 2 and part[1:3] in {":\\", ":/"} for part in serialized.split('"'))
