from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from exporters.deepcytocave.catalog import load_catalog, model_to_data
from exporters.deepcytocave.planner import (
    ApprovedRestClient,
    execute_validated_plan,
    parse_plan_json,
    validate_plan,
)
from exporters.deepcytocave.cytocave_live import (
    ApprovedCytoCaveClient,
    CytoCaveMappingError,
    CytoCaveResponseError,
    build_compare_request,
    compute_topology_comparison,
    expected_cytocave_subject_id,
    parse_export_response,
    parse_session_state_response,
    resolve_cytocave_comparison,
    resolve_cytocave_variant,
    validate_base_url,
)


CATALOG_PATH = REPO_ROOT / "catalog.json"
GOLD_PLAN_PATH = REPO_ROOT / "tests" / "fixtures" / "deepcytocave_planner" / "gold_primary_plan.json"
CYTOCAVE_FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "deepcytocave_live"


def primary_comparison():
    catalog = load_catalog(CATALOG_PATH)
    return catalog.find_matched_comparison(
        "UPENN-GBM-00013",
        "knn_k",
        20,
        40,
        {
            "node_count": 21760,
            "requested_max_nodes": 64000,
            "seed": 0,
            "kmeans_cluster_count": 16,
        },
    )


def test_variant_reference_translation_and_compare_request_are_deterministic() -> None:
    plan_text = GOLD_PLAN_PATH.read_text(encoding="utf-8")
    assert "subjectID" not in plan_text
    assert "datasetFolder" not in plan_text
    assert "lookupTableId" not in plan_text

    resolved = resolve_cytocave_comparison(
        primary_comparison(),
        export_roots=(CYTOCAVE_FIXTURE_ROOT,),
    )
    request = build_compare_request(resolved)
    payload = model_to_data(request)

    assert payload == {
        "datasetFolder": "UPENN_GBM_00013_C16_KCOMPARE",
        "lookupTableId": "upenn_gbm_00013_c16_kcompare",
        "left": {"subjectID": "UPENN-GBM-00013_11__n21760_s0_k20"},
        "right": {"subjectID": "UPENN-GBM-00013_11__n21760_s0_k40"},
        "layout": "side-by-side",
        "syncOrientation": True,
        "orientationSource": "left",
    }
    assert expected_cytocave_subject_id(primary_comparison().left_variant) == payload["left"]["subjectID"]


def test_mapping_error_reports_roots_and_inspected_indexes(tmp_path: Path) -> None:
    missing_root = tmp_path / "missing_exports"
    wrong_root = tmp_path / "wrong_exports"
    wrong_index_dir = wrong_root / "demo_export" / "data" / "WRONG_DATASET"
    wrong_index_dir.mkdir(parents=True)
    (wrong_index_dir / "index.txt").write_text(
        "subjectID,network,topology\n"
        "not-the-primary-subject,network.csv,topology.csv\n",
        encoding="utf-8",
    )
    (wrong_root / "demo_export" / "data" / "LookupTable_wrong.csv").write_text(
        "label;name\n1;fixture\n",
        encoding="utf-8",
    )

    with pytest.raises(CytoCaveMappingError) as excinfo:
        resolve_cytocave_variant(
            primary_comparison().left_variant,
            export_roots=(missing_root, wrong_root),
        )

    message = str(excinfo.value)
    assert "canonical_variant_id='UPENN-GBM-00013_11__n21760__max64000__s0__k20__c16'" in message
    assert "expected_subject_id='UPENN-GBM-00013_11__n21760_s0_k20'" in message
    assert missing_root.as_posix() in message
    assert wrong_root.as_posix() in message
    assert (wrong_index_dir / "index.txt").as_posix() in message
    assert "WRONG_DATASET" in message
    assert "repo_root/deepcytocave_exports" in message


def test_topology_comparison_writes_json_and_csv(tmp_path: Path) -> None:
    comparison = primary_comparison()
    resolved = resolve_cytocave_comparison(comparison, export_roots=(CYTOCAVE_FIXTURE_ROOT,))

    artifact = compute_topology_comparison(comparison, resolved, tmp_path)

    assert (tmp_path / "comparison.csv").exists()
    assert (tmp_path / "comparison.json").exists()
    metrics = {metric.metric: metric for metric in artifact.metrics}
    assert metrics["node_count"].left_value == 2
    assert metrics["cluster_changed_node_count"].left_value == 1
    assert metrics["mean_degree_export_k20_vs_degree_export_k40"].absolute_difference == 2.5


def test_response_parsers_reject_malformed_envelopes() -> None:
    with pytest.raises(CytoCaveResponseError, match="ok"):
        parse_session_state_response({"ok": False, "error": "bad state"})
    with pytest.raises(CytoCaveResponseError, match="export"):
        parse_export_response({"ok": True, "revision": "1"})


def test_session_state_parser_accepts_raw_live_state_shape() -> None:
    response = parse_session_state_response(
        {
            "version": 1,
            "revision": "raw-state",
            "viewports": {"left": {"subjectID": "left"}},
        }
    )

    assert response.ok is True
    assert response.revision == "raw-state"
    assert response.state["version"] == 1
    assert response.variants == {"left": {"subjectID": "left"}}


def test_base_url_restrictions() -> None:
    assert validate_base_url("http://localhost:3273") == "http://localhost:3273"
    assert validate_base_url("http://127.0.0.1:3273") == "http://127.0.0.1:3273"
    with pytest.raises(ValueError, match="credentials"):
        validate_base_url("http://user:pass@localhost:3273")
    with pytest.raises(ValueError, match="localhost"):
        validate_base_url("http://example.com:3273")
    with pytest.raises(ValueError, match="path"):
        validate_base_url("http://localhost:3273/api")


def test_http_contract_uses_live_methods_paths_and_bodies() -> None:
    records: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            records.append({"method": "GET", "path": self.path, "body": None})
            self._send({"ok": True, "revision": "r-state", "state": {"ready": True}})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8") if length else "{}"
            payload = json.loads(body)
            records.append({"method": "POST", "path": self.path, "body": payload})
            if self.path == "/variants/compare":
                self._send({"ok": True, "revision": "r-compare", "state": {}, "variants": {}})
            elif self.path == "/export/session":
                self._send(
                    {
                        "ok": True,
                        "revision": "r-export",
                        "export": {
                            "type": "session",
                            "fileName": "session-r-export.json",
                            "path": "exports/session-r-export.json",
                            "url": "/exports/session-r-export.json",
                        },
                    }
                )
            else:
                self._send({"ok": False, "error": "unexpected path"}, status=404)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, payload: dict[str, Any], status: int = 200) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = ApprovedCytoCaveClient(f"http://127.0.0.1:{server.server_port}")
        comparison = primary_comparison()
        resolved = resolve_cytocave_comparison(comparison, export_roots=(CYTOCAVE_FIXTURE_ROOT,))
        compare_response = client.compare_variants(build_compare_request(resolved))
        state_response = client.get_session_state()
        export_response = client.export_session()
    finally:
        server.shutdown()
        thread.join(timeout=5)

    assert compare_response.revision == "r-compare"
    assert state_response.state == {"ready": True}
    assert export_response.export.fileName == "session-r-export.json"
    assert [(record["method"], record["path"]) for record in records] == [
        ("POST", "/variants/compare"),
        ("GET", "/session/state"),
        ("POST", "/export/session"),
    ]
    assert records[0]["body"]["datasetFolder"] == "UPENN_GBM_00013_C16_KCOMPARE"


def test_http_client_rejects_error_and_non_object_responses() -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            data = json.dumps({"ok": False, "error": "server says no"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = ApprovedCytoCaveClient(f"http://127.0.0.1:{server.server_port}")
        with pytest.raises(CytoCaveResponseError, match="server says no"):
            client.get_session_state()
    finally:
        server.shutdown()
        thread.join(timeout=5)


@pytest.mark.skipif(
    os.environ.get("CYTOCAVE_LIVE_TESTS") != "1",
    reason="set CYTOCAVE_LIVE_TESTS=1 to run the localhost:3273 live smoke test",
)
def test_live_cytocave_smoke_primary_workflow(tmp_path: Path) -> None:
    if not (REPO_ROOT / "deepcytocave_exports").exists():
        pytest.skip("deepcytocave_exports is required for the live smoke test")

    client = ApprovedRestClient()
    try:
        state = client.call("GET", "/session/state", {})
    except Exception as exc:
        pytest.skip(f"CytoCave localhost server is not reachable or not compatible: {exc}")
    assert state["ok"] is True

    catalog = load_catalog(CATALOG_PATH)
    plan = parse_plan_json(GOLD_PLAN_PATH.read_text(encoding="utf-8"))
    validated = validate_plan(plan, catalog)

    metrics = execute_validated_plan(
        validated,
        client=client,
        run_dir=tmp_path / "live_primary",
        approved=True,
    )

    assert metrics.execution_success is True
    assert (tmp_path / "live_primary" / "comparison.csv").exists()
    assert (tmp_path / "live_primary" / "comparison.json").exists()
    export = json.loads((tmp_path / "live_primary" / "cytocave_export.json").read_text(encoding="utf-8"))
    assert export["fileName"]
