from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

FIXTURE = REPO_ROOT / "tests" / "fixtures" / "upenn_gbm_minicase"
EXPORTER = REPO_ROOT / "exporters" / "deepcytocave" / "export_deepcytocave_case.py"
VALIDATOR = REPO_ROOT / "exporters" / "deepcytocave" / "validate_deepcytocave_export.py"

from exporters.deepcytocave.export_deepcytocave_case import export_case

def build_export_args(
    tmp_path: Path,
    top_edges: int = 1,
    dataset_name: str = "UPENN_GBM",
    subject_id: str = "UPENN-GBM-MINI_11",
    run_id: str | None = None,
    label_mode: str = "local",
    append_dataset: bool = False,
    out_dir: Path | None = None,
) -> tuple[list[str], Path]:
    run_dir = tmp_path / f"run_{subject_id}"
    if not run_dir.exists():
        shutil.copytree(FIXTURE, run_dir)
    if out_dir is None:
        out_dir = tmp_path / "deepcytocave_exports" / "UPENN_GBM"
    args = [
        sys.executable,
        str(EXPORTER),
        "--run-dir",
        str(run_dir),
        "--cluster-file",
        "modules_kmeans_c64_s0.csv",
        "--edge-file",
        "edges_k20.csv",
        "--edge-mode",
        "top_per_node",
        "--top-edges",
        str(top_edges),
        "--dataset-name",
        dataset_name,
        "--subject-id",
        subject_id,
        "--lut-name",
        "upenn_gbm",
        "--out-dir",
        str(out_dir),
    ]
    if run_id is not None:
        args.extend(["--run-id", run_id])
    if label_mode != "local":
        args.extend(["--label-mode", label_mode])
    if append_dataset:
        args.append("--append-dataset")
    return args, out_dir


def run_export(
    tmp_path: Path,
    top_edges: int = 1,
    dataset_name: str = "UPENN_GBM",
    subject_id: str = "UPENN-GBM-MINI_11",
    run_id: str | None = None,
    label_mode: str = "local",
    append_dataset: bool = False,
    out_dir: Path | None = None,
) -> Path:
    args, out_dir = build_export_args(
        tmp_path,
        top_edges=top_edges,
        dataset_name=dataset_name,
        subject_id=subject_id,
        run_id=run_id,
        label_mode=label_mode,
        append_dataset=append_dataset,
        out_dir=out_dir,
    )
    subprocess.run(args, check=True, cwd=REPO_ROOT)
    return out_dir


def copy_grouped_run(tmp_path: Path, run_name: str, case_id: str) -> Path:
    run_dir = tmp_path / run_name
    shutil.copytree(FIXTURE, run_dir)

    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["case_id"] = case_id
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True))
    return run_dir


def duplicate_edge_file(run_dir: Path, edge_file: str) -> None:
    shutil.copyfile(run_dir / "edges_k20.csv", run_dir / edge_file)


def write_grouped_manifest(manifest_path: Path, rows: list[dict[str, object]]) -> Path:
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run_dir", "cluster_file", "edge_file", "k"])
        writer.writeheader()
        writer.writerows(rows)
    return manifest_path


def read_rows(path: Path, delimiter: str = ",") -> list[list[str]]:
    with path.open(newline="") as handle:
        return list(csv.reader(handle, delimiter=delimiter))


def read_dict_rows(path: Path, delimiter: str = ",") -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        return reader.fieldnames or [], list(reader)


def test_exporter_creates_deepcytocave_files(tmp_path: Path) -> None:
    out_dir = run_export(tmp_path)
    dataset_dir = out_dir / "data" / "UPENN_GBM"

    assert (dataset_dir / "index.txt").exists()
    assert (dataset_dir / "UPENN-GBM-MINI_11_topology.csv").exists()
    assert (dataset_dir / "UPENN-GBM-MINI_11_edges.csv").exists()
    assert (dataset_dir / "UPENN-GBM-MINI_11_metadata.json").exists()
    assert (dataset_dir / "UPENN-GBM-MINI_11_cluster_summary.csv").exists()
    assert (out_dir / "data" / "LookupTable_upenn_gbm.csv").exists()

    subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--export-dir",
            str(out_dir),
            "--dataset-name",
            "UPENN_GBM",
            "--lut-name",
            "upenn_gbm",
        ],
        check=True,
        cwd=REPO_ROOT,
    )


def test_exporter_appends_index_rows_for_new_subjects_in_same_dataset(tmp_path: Path) -> None:
    out_dir = run_export(tmp_path, label_mode="global", append_dataset=True)
    run_export(
        tmp_path,
        subject_id="UPENN-GBM-MINI_12",
        out_dir=out_dir,
        label_mode="global",
        append_dataset=True,
    )

    rows = read_rows(out_dir / "data" / "UPENN_GBM" / "index.txt")

    assert rows == [
        ["subjectID", "network", "topology"],
        ["UPENN-GBM-MINI_11", "UPENN-GBM-MINI_11_edges.csv", "UPENN-GBM-MINI_11_topology.csv"],
        ["UPENN-GBM-MINI_12", "UPENN-GBM-MINI_12_edges.csv", "UPENN-GBM-MINI_12_topology.csv"],
    ]


def test_exporter_keeps_existing_dataset_index_when_dataset_name_changes(tmp_path: Path) -> None:
    out_dir = run_export(tmp_path)
    run_export(
        tmp_path,
        dataset_name="UPENN_GBM_ALT",
        subject_id="UPENN-GBM-MINI_12",
        out_dir=out_dir,
    )

    original_rows = read_rows(out_dir / "data" / "UPENN_GBM" / "index.txt")
    alt_rows = read_rows(out_dir / "data" / "UPENN_GBM_ALT" / "index.txt")

    assert original_rows == [
        ["subjectID", "network", "topology"],
        ["UPENN-GBM-MINI_11", "UPENN-GBM-MINI_11_edges.csv", "UPENN-GBM-MINI_11_topology.csv"],
    ]
    assert alt_rows == [
        ["subjectID", "network", "topology"],
        ["UPENN-GBM-MINI_12", "UPENN-GBM-MINI_12_edges.csv", "UPENN-GBM-MINI_12_topology.csv"],
    ]


def test_global_mode_merges_two_subjects_into_one_dataset(tmp_path: Path) -> None:
    out_dir = run_export(
        tmp_path,
        subject_id="UPENN-GBM-MINI_11",
        run_id="n64000_s0_k20_c64",
        label_mode="global",
        append_dataset=True,
    )
    run_export(
        tmp_path,
        subject_id="UPENN-GBM-MINI_12",
        run_id="n64000_s1_k20_c64",
        label_mode="global",
        append_dataset=True,
        out_dir=out_dir,
    )

    dataset_dir = out_dir / "data" / "UPENN_GBM"
    index_rows = read_rows(dataset_dir / "index.txt")
    fieldnames, lut_rows = read_dict_rows(out_dir / "data" / "LookupTable_upenn_gbm.csv", delimiter=";")
    namespace = json.loads((dataset_dir / "label_namespace.json").read_text())

    assert index_rows == [
        ["subjectID", "network", "topology"],
        ["UPENN-GBM-MINI_11", "UPENN-GBM-MINI_11_edges.csv", "UPENN-GBM-MINI_11_topology.csv"],
        ["UPENN-GBM-MINI_12", "UPENN-GBM-MINI_12_edges.csv", "UPENN-GBM-MINI_12_topology.csv"],
    ]
    assert {"subject_id", "run_id", "local_label"}.issubset(fieldnames)
    assert [int(row["label"]) for row in lut_rows] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert namespace["namespaces"]["UPENN-GBM-MINI_11::n64000_s0_k20_c64"]["label_base"] == 0
    assert namespace["namespaces"]["UPENN-GBM-MINI_12::n64000_s1_k20_c64"]["label_base"] == 4


def test_grouped_export_supports_multiple_k_values_for_one_node_set(tmp_path: Path) -> None:
    grouped_root = tmp_path / "grouped"
    run_20 = copy_grouped_run(grouped_root, "UPENN-GBM-MINI_11_n64000_s0_k20_cuda", "UPENN-GBM-MINI_11")
    run_40 = copy_grouped_run(grouped_root, "UPENN-GBM-MINI_11_n64000_s0_k40_cuda", "UPENN-GBM-MINI_11")
    run_80 = copy_grouped_run(grouped_root, "UPENN-GBM-MINI_11_n64000_s0_k80_cuda", "UPENN-GBM-MINI_11")
    duplicate_edge_file(run_40, "edges_k40.csv")
    duplicate_edge_file(run_80, "edges_k80.csv")

    manifest = write_grouped_manifest(
        grouped_root / "runs.csv",
        [
            {
                "run_dir": run_20.relative_to(grouped_root).as_posix(),
                "cluster_file": "modules_kmeans_c64_s0.csv",
                "edge_file": "edges_k20.csv",
                "k": 20,
            },
            {
                "run_dir": run_40.relative_to(grouped_root).as_posix(),
                "cluster_file": "modules_kmeans_c64_s0.csv",
                "edge_file": "edges_k40.csv",
                "k": 40,
            },
            {
                "run_dir": run_80.relative_to(grouped_root).as_posix(),
                "cluster_file": "modules_kmeans_c64_s0.csv",
                "edge_file": "edges_k80.csv",
                "k": 80,
            },
        ],
    )

    out_dir = tmp_path / "deepcytocave_exports" / "UPENN_GBM_GROUPED"
    subprocess.run(
        [
            sys.executable,
            str(EXPORTER),
            "--multi-k",
            "--k-manifest",
            str(manifest),
            "--edge-mode",
            "top_per_node",
            "--top-edges",
            "5",
            "--dataset-name",
            "UPENN_GBM_GROUPED",
            "--lut-name",
            "upenn_gbm_grouped",
            "--out-dir",
            str(out_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
    )

    dataset_dir = out_dir / "data" / "UPENN_GBM_GROUPED"
    index_rows = read_rows(dataset_dir / "index.txt")
    topology_rows = read_rows(dataset_dir / "UPENN-GBM-MINI_11__n4_s0_topology.csv")
    fieldnames, lut_rows = read_dict_rows(out_dir / "data" / "LookupTable_upenn_gbm_grouped.csv", delimiter=";")
    namespace = json.loads((dataset_dir / "label_namespace.json").read_text())
    metadata = json.loads((dataset_dir / "UPENN-GBM-MINI_11__n4_s0_metadata.json").read_text())

    assert index_rows == [
        ["subjectID", "network", "topology"],
        [
            "UPENN-GBM-MINI_11__n4_s0_k20",
            "UPENN-GBM-MINI_11__n4_s0_k20_edges.csv",
            "UPENN-GBM-MINI_11__n4_s0_topology.csv",
        ],
        [
            "UPENN-GBM-MINI_11__n4_s0_k40",
            "UPENN-GBM-MINI_11__n4_s0_k40_edges.csv",
            "UPENN-GBM-MINI_11__n4_s0_topology.csv",
        ],
        [
            "UPENN-GBM-MINI_11__n4_s0_k80",
            "UPENN-GBM-MINI_11__n4_s0_k80_edges.csv",
            "UPENN-GBM-MINI_11__n4_s0_topology.csv",
        ],
    ]
    assert topology_rows[0] == [
        "label",
        "MRI",
        "",
        "",
        "KMeans_k20_c64_s0_Clustering",
        "KMeans_k40_c64_s0_Clustering",
        "KMeans_k80_c64_s0_Clustering",
    ]
    assert [row[4:] for row in topology_rows[1:]] == [
        ["1", "1", "1"],
        ["2", "2", "2"],
        ["1", "1", "1"],
        ["2", "2", "2"],
    ]
    assert {"node_set_id", "degree_export_k20", "degree_export_k40", "degree_export_k80"}.issubset(fieldnames)
    assert "subject_id" not in fieldnames
    assert [int(row["label"]) for row in lut_rows] == [1, 2, 3, 4]
    assert namespace["version"] == 2
    assert namespace["next_label_base"] == 4
    assert namespace["namespaces"]["UPENN-GBM-MINI_11__n4_s0"]["available_k_values"] == [20, 40, 80]
    assert metadata["available_k_values"] == [20, 40, 80]

    subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--export-dir",
            str(out_dir),
            "--dataset-name",
            "UPENN_GBM_GROUPED",
            "--lut-name",
            "upenn_gbm_grouped",
        ],
        check=True,
        cwd=REPO_ROOT,
    )


def test_grouped_export_can_include_multiple_node_sets_when_allowed(tmp_path: Path) -> None:
    grouped_root = tmp_path / "grouped_multi_case"
    run_11 = copy_grouped_run(grouped_root, "UPENN-GBM-MINI_11_n64000_s0_k20_cuda", "UPENN-GBM-MINI_11")
    run_12 = copy_grouped_run(grouped_root, "UPENN-GBM-MINI_12_n64000_s0_k20_cuda", "UPENN-GBM-MINI_12")

    manifest = write_grouped_manifest(
        grouped_root / "runs.csv",
        [
            {
                "run_dir": run_11.relative_to(grouped_root).as_posix(),
                "cluster_file": "modules_kmeans_c64_s0.csv",
                "edge_file": "edges_k20.csv",
                "k": 20,
            },
            {
                "run_dir": run_12.relative_to(grouped_root).as_posix(),
                "cluster_file": "modules_kmeans_c64_s0.csv",
                "edge_file": "edges_k20.csv",
                "k": 20,
            },
        ],
    )

    out_dir = tmp_path / "deepcytocave_exports" / "UPENN_GBM_MULTI_CASE"
    subprocess.run(
        [
            sys.executable,
            str(EXPORTER),
            "--multi-k",
            "--k-manifest",
            str(manifest),
            "--allow-distinct-node-sets",
            "--edge-mode",
            "top_per_node",
            "--top-edges",
            "5",
            "--dataset-name",
            "UPENN_GBM_MULTI_CASE",
            "--lut-name",
            "upenn_gbm_multi_case",
            "--out-dir",
            str(out_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
    )

    dataset_dir = out_dir / "data" / "UPENN_GBM_MULTI_CASE"
    index_rows = read_rows(dataset_dir / "index.txt")
    fieldnames, lut_rows = read_dict_rows(out_dir / "data" / "LookupTable_upenn_gbm_multi_case.csv", delimiter=";")
    namespace = json.loads((dataset_dir / "label_namespace.json").read_text())

    assert index_rows == [
        ["subjectID", "network", "topology"],
        [
            "UPENN-GBM-MINI_11__n4_s0_k20",
            "UPENN-GBM-MINI_11__n4_s0_k20_edges.csv",
            "UPENN-GBM-MINI_11__n4_s0_topology.csv",
        ],
        [
            "UPENN-GBM-MINI_12__n4_s0_k20",
            "UPENN-GBM-MINI_12__n4_s0_k20_edges.csv",
            "UPENN-GBM-MINI_12__n4_s0_topology.csv",
        ],
    ]
    assert [int(row["label"]) for row in lut_rows] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert namespace["version"] == 2
    assert namespace["next_label_base"] == 8
    assert namespace["namespaces"]["UPENN-GBM-MINI_11__n4_s0"]["label_base"] == 0
    assert namespace["namespaces"]["UPENN-GBM-MINI_12__n4_s0"]["label_base"] == 4
    assert {"node_set_id", "degree_export_k20"}.issubset(fieldnames)

    subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--export-dir",
            str(out_dir),
            "--dataset-name",
            "UPENN_GBM_MULTI_CASE",
            "--lut-name",
            "upenn_gbm_multi_case",
        ],
        check=True,
        cwd=REPO_ROOT,
    )


def test_run_id_is_inferred_when_missing(tmp_path: Path) -> None:
    run_dir = tmp_path / "UPENN-GBM-00375_11_n64000_s0_k20_cuda"
    shutil.copytree(FIXTURE, run_dir)
    out_dir = tmp_path / "deepcytocave_exports" / "UPENN_GBM"
    result = export_case(
        Namespace(
            run_dir=run_dir,
            cluster_file="modules_kmeans_c64_s0.csv",
            edge_file="edges_k20.csv",
            edge_mode="top_per_node",
            top_edges=1,
            weight_percentile=95.0,
            dataset_name="UPENN_GBM",
            subject_id="UPENN-GBM-MINI_11",
            run_id=None,
            lut_name="upenn_gbm",
            out_dir=out_dir,
            append_dataset=True,
            label_mode="global",
            write_sparse_json=False,
        )
    )

    metadata = json.loads((result["metadata"]).read_text())
    namespace = json.loads((result["namespace"]).read_text())

    assert metadata["run_id"] == "n64000_s0_k20_c64"
    assert "UPENN-GBM-MINI_11::n64000_s0_k20_c64" in namespace["namespaces"]


def test_global_mode_tracks_same_subject_across_two_run_ids(tmp_path: Path) -> None:
    out_dir = run_export(
        tmp_path,
        subject_id="UPENN-GBM-MINI_11",
        run_id="n64000_s0_k20_c64",
        label_mode="global",
        append_dataset=True,
    )
    run_export(
        tmp_path,
        subject_id="UPENN-GBM-MINI_11",
        run_id="n64000_s1_k20_c64",
        label_mode="global",
        append_dataset=True,
        out_dir=out_dir,
    )

    dataset_dir = out_dir / "data" / "UPENN_GBM"
    index_rows = read_rows(dataset_dir / "index.txt")
    fieldnames, lut_rows = read_dict_rows(out_dir / "data" / "LookupTable_upenn_gbm.csv", delimiter=";")
    namespace = json.loads((dataset_dir / "label_namespace.json").read_text())

    assert index_rows == [
        ["subjectID", "network", "topology"],
        ["UPENN-GBM-MINI_11", "UPENN-GBM-MINI_11_edges.csv", "UPENN-GBM-MINI_11_topology.csv"],
    ]
    assert len(lut_rows) == 8
    assert sorted({row["run_id"] for row in lut_rows}) == ["n64000_s0_k20_c64", "n64000_s1_k20_c64"]
    assert sorted(namespace["namespaces"]) == [
        "UPENN-GBM-MINI_11::n64000_s0_k20_c64",
        "UPENN-GBM-MINI_11::n64000_s1_k20_c64",
    ]
    assert {"subject_id", "run_id", "local_label"}.issubset(fieldnames)


def test_global_mode_reexport_replaces_rows_in_lut(tmp_path: Path) -> None:
    out_dir = run_export(
        tmp_path,
        subject_id="UPENN-GBM-MINI_11",
        run_id="n64000_s0_k20_c64",
        label_mode="global",
        append_dataset=True,
    )
    run_dir = tmp_path / "run_UPENN-GBM-MINI_11"
    cluster_path = run_dir / "modules_kmeans_c64_s0.csv"
    cluster_rows = read_rows(cluster_path)
    cluster_rows[1][1] = "2"
    with cluster_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(cluster_rows)

    run_export(
        tmp_path,
        subject_id="UPENN-GBM-MINI_11",
        run_id="n64000_s0_k20_c64",
        label_mode="global",
        append_dataset=True,
        out_dir=out_dir,
    )

    fieldnames, lut_rows = read_dict_rows(out_dir / "data" / "LookupTable_upenn_gbm.csv", delimiter=";")
    first_row = next(row for row in lut_rows if row["label"] == "1")

    assert len(lut_rows) == 4
    assert first_row["module"] == "3"
    assert {"subject_id", "run_id", "local_label"}.issubset(fieldnames)


def test_global_mode_rejects_label_range_collisions(tmp_path: Path) -> None:
    out_dir = run_export(
        tmp_path,
        subject_id="UPENN-GBM-MINI_11",
        run_id="n64000_s0_k20_c64",
        label_mode="global",
        append_dataset=True,
    )
    dataset_dir = out_dir / "data" / "UPENN_GBM"
    namespace_path = dataset_dir / "label_namespace.json"
    namespace = json.loads(namespace_path.read_text())
    namespace["namespaces"]["UPENN-GBM-MINI_12::n64000_s1_k20_c64"] = {
        "subject_id": "UPENN-GBM-MINI_12",
        "run_id": "n64000_s1_k20_c64",
        "label_base": 0,
        "node_count": 4,
    }
    namespace_path.write_text(json.dumps(namespace, indent=2, sort_keys=True))

    args, _ = build_export_args(
        tmp_path,
        subject_id="UPENN-GBM-MINI_12",
        run_id="n64000_s1_k20_c64",
        label_mode="global",
        append_dataset=True,
        out_dir=out_dir,
    )
    result = subprocess.run(args, text=True, capture_output=True, cwd=REPO_ROOT)

    assert result.returncode != 0
    assert "overlapping label ranges" in result.stderr


def test_atlas_mode_allows_shared_labels_when_lut_rows_match(tmp_path: Path) -> None:
    out_dir = run_export(
        tmp_path,
        subject_id="UPENN-GBM-MINI_11",
        run_id="n64000_s0_k20_c64",
        label_mode="atlas",
        append_dataset=True,
    )
    run_export(
        tmp_path,
        subject_id="UPENN-GBM-MINI_11",
        run_id="n64000_s1_k20_c64",
        label_mode="atlas",
        append_dataset=True,
        out_dir=out_dir,
    )

    dataset_dir = out_dir / "data" / "UPENN_GBM"
    fieldnames, lut_rows = read_dict_rows(out_dir / "data" / "LookupTable_upenn_gbm.csv", delimiter=";")

    assert "subject_id" not in fieldnames
    assert len(lut_rows) == 4
    assert [row["label"] for row in lut_rows] == ["1", "2", "3", "4"]
    assert read_rows(dataset_dir / "index.txt") == [
        ["subjectID", "network", "topology"],
        ["UPENN-GBM-MINI_11", "UPENN-GBM-MINI_11_edges.csv", "UPENN-GBM-MINI_11_topology.csv"],
    ]


def test_cluster_ids_are_remapped_to_one_based(tmp_path: Path) -> None:
    out_dir = run_export(tmp_path)
    topology = read_rows(out_dir / "data" / "UPENN_GBM" / "UPENN-GBM-MINI_11_topology.csv")

    assert topology[0] == ["label", "MRI", "", "", "UPENNModuleClustering"]
    assert [row[4] for row in topology[1:]] == ["1", "2", "1", "2"]


def test_top_per_node_filtering_and_symmetric_edges(tmp_path: Path) -> None:
    out_dir = run_export(tmp_path, top_edges=1)
    edge_rows = read_rows(out_dir / "data" / "UPENN_GBM" / "UPENN-GBM-MINI_11_edges.csv")
    edges = {(int(source), int(target)): float(weight) for source, target, weight in edge_rows}

    assert len(edge_rows) == 6
    assert edges[(0, 1)] == 0.9
    assert edges[(1, 0)] == 0.9
    assert edges[(1, 2)] == 0.8
    assert edges[(2, 1)] == 0.8
    assert edges[(2, 3)] == 0.6
    assert edges[(3, 2)] == 0.6


def test_edge_output_has_no_header(tmp_path: Path) -> None:
    out_dir = run_export(tmp_path)
    first_row = read_rows(out_dir / "data" / "UPENN_GBM" / "UPENN-GBM-MINI_11_edges.csv")[0]

    assert first_row != ["source", "target", "weight"]
    int(first_row[0])
    int(first_row[1])
    float(first_row[2])


def test_validator_catches_missing_lut_labels(tmp_path: Path) -> None:
    out_dir = run_export(tmp_path)
    lut_path = out_dir / "data" / "LookupTable_upenn_gbm.csv"
    rows = read_rows(lut_path, delimiter=";")
    with lut_path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerows(rows[:-1])

    result = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--export-dir",
            str(out_dir),
            "--dataset-name",
            "UPENN_GBM",
            "--lut-name",
            "upenn_gbm",
        ],
        text=True,
        capture_output=True,
        cwd=REPO_ROOT,
    )

    assert result.returncode == 1
    assert "missing topology labels" in result.stdout


def test_validator_catches_out_of_range_edge_endpoints(tmp_path: Path) -> None:
    out_dir = run_export(tmp_path)
    edge_path = out_dir / "data" / "UPENN_GBM" / "UPENN-GBM-MINI_11_edges.csv"
    with edge_path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([0, 99, 1.0])

    result = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            "--export-dir",
            str(out_dir),
            "--dataset-name",
            "UPENN_GBM",
            "--lut-name",
            "upenn_gbm",
        ],
        text=True,
        capture_output=True,
        cwd=REPO_ROOT,
    )

    assert result.returncode == 1
    assert "out of range" in result.stdout
