from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from exporters.deepcytocave.catalog import load_catalog
from exporters.deepcytocave.planner import (
    ActionRegistry,
    FakeRestClient,
    PlanApprovalError,
    PlanValidationError,
    build_planner_prompt,
    execute_validated_plan,
    parse_plan_json,
    primary_gold_plan,
    replay_plan,
    validate_plan,
)


CATALOG_PATH = REPO_ROOT / "catalog.json"
GOLD_PLAN_PATH = REPO_ROOT / "tests" / "fixtures" / "deepcytocave_planner" / "gold_primary_plan.json"
CYTOCAVE_FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "deepcytocave_live"


def test_primary_gold_plan_validates_and_matches_expected_variants() -> None:
    catalog = load_catalog(CATALOG_PATH)
    plan = parse_plan_json(GOLD_PLAN_PATH.read_text(encoding="utf-8"))
    validated = validate_plan(plan, catalog)

    assert validated.metrics.schema_validity is True
    assert validated.metrics.correct_variant_selection is True
    assert validated.metrics.unnecessary_step_count == 0
    assert validated.comparison.confounds == {}
    assert validated.comparison.left_variant.variant_id.endswith("__k20__c16")
    assert validated.comparison.right_variant.variant_id.endswith("__k40__c16")


def test_primary_prompt_executes_end_to_end_with_approval_and_logs(tmp_path: Path) -> None:
    catalog = load_catalog(CATALOG_PATH)
    plan = parse_plan_json(GOLD_PLAN_PATH.read_text(encoding="utf-8"))
    validated = validate_plan(plan, catalog)
    client = FakeRestClient()

    metrics = execute_validated_plan(
        validated,
        client=client,
        run_dir=tmp_path / "run",
        cytocave_export_roots=(CYTOCAVE_FIXTURE_ROOT,),
        approved=True,
    )

    assert metrics.execution_success is True
    assert [call["endpoint"] for call in client.calls] == [
        "/variants/compare",
        "/session/state",
        "/export/session",
    ]
    assert client.calls[0]["payload"]["datasetFolder"] == "UPENN_GBM_00013_C16_KCOMPARE"
    assert client.calls[0]["payload"]["lookupTableId"] == "upenn_gbm_00013_c16_kcompare"
    assert client.calls[0]["payload"]["left"]["subjectID"] == "UPENN-GBM-00013_11__n21760_s0_k20"
    assert client.calls[0]["payload"]["right"]["subjectID"] == "UPENN-GBM-00013_11__n21760_s0_k40"
    assert (tmp_path / "run" / "plan.json").exists()
    assert (tmp_path / "run" / "run_log.jsonl").exists()
    assert (tmp_path / "run" / "comparison.csv").exists()
    assert (tmp_path / "run" / "comparison.json").exists()
    assert (tmp_path / "run" / "cytocave_export.json").exists()
    export = json.loads((tmp_path / "run" / "session_export.json").read_text(encoding="utf-8"))
    assert export["comparison"]["confounds"] == {}
    assert export["action_sequence"] == [
        "select_variants",
        "set_side_by_side_view",
        "summarize_topology_differences",
        "export_session",
    ]
    lines = (tmp_path / "run" / "run_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert all(json.loads(line)["event"] == "step_executed" for line in lines)
    assert json.loads(lines[0])["method"] == "LOCAL"
    assert json.loads(lines[2])["endpoint"] == "local://topology/summary"


def test_plan_must_be_displayed_before_approval_and_execution(tmp_path: Path) -> None:
    catalog = load_catalog(CATALOG_PATH)
    plan = parse_plan_json(GOLD_PLAN_PATH.read_text(encoding="utf-8"))
    validated = validate_plan(plan, catalog)

    assert "select_variants" in validated.plan.to_json()
    with pytest.raises(PlanApprovalError):
        execute_validated_plan(
            validated,
            client=FakeRestClient(),
            run_dir=tmp_path / "run",
            approved=False,
        )


def test_replay_uses_saved_plan_without_llm_and_reproduces_action_sequence(tmp_path: Path) -> None:
    catalog = load_catalog(CATALOG_PATH)
    plan = parse_plan_json(GOLD_PLAN_PATH.read_text(encoding="utf-8"))
    validated = validate_plan(plan, catalog)
    first_client = FakeRestClient()
    execute_validated_plan(
        validated,
        client=first_client,
        run_dir=tmp_path / "first",
        cytocave_export_roots=(CYTOCAVE_FIXTURE_ROOT,),
        approved=True,
    )

    replay_client = FakeRestClient()
    metrics = replay_plan(
        tmp_path / "first" / "plan.json",
        catalog,
        client=replay_client,
        run_dir=tmp_path / "replay",
        cytocave_export_roots=(CYTOCAVE_FIXTURE_ROOT,),
    )

    assert metrics.replay_success is True
    assert [call["endpoint"] for call in replay_client.calls] == [
        call["endpoint"] for call in first_client.calls
    ]
    assert json.loads((tmp_path / "first" / "session_export.json").read_text(encoding="utf-8"))[
        "action_sequence"
    ] == json.loads((tmp_path / "replay" / "session_export.json").read_text(encoding="utf-8"))[
        "action_sequence"
    ]


def test_invalid_action_fails_safely() -> None:
    catalog = load_catalog(CATALOG_PATH)
    payload = json.loads(GOLD_PLAN_PATH.read_text(encoding="utf-8"))
    payload["steps"][0]["action"] = "run_python"

    with pytest.raises(PlanValidationError, match="unregistered"):
        validate_plan(parse_plan_json(json.dumps(payload)), catalog)


def test_invalid_variant_reference_fails_safely() -> None:
    catalog = load_catalog(CATALOG_PATH)
    payload = json.loads(GOLD_PLAN_PATH.read_text(encoding="utf-8"))
    payload["steps"][0]["parameters"]["left_variant_id"] = "missing"

    with pytest.raises(PlanValidationError, match="unknown variant|expected"):
        validate_plan(parse_plan_json(json.dumps(payload)), catalog)


def test_confounded_plan_fails_scientific_validation() -> None:
    catalog = load_catalog(CATALOG_PATH)
    payload = json.loads(GOLD_PLAN_PATH.read_text(encoding="utf-8"))
    payload["comparison_request"]["fixed_parameters"].pop("seed")
    payload["comparison_request"]["right_value"] = 80
    payload["steps"][0]["parameters"]["right_variant_id"] = (
        "UPENN-GBM-00013_11__n21760__max64000__s1729__k80__c16"
    )

    with pytest.raises(Exception):
        validate_plan(parse_plan_json(json.dumps(payload)), catalog)


def test_unapproved_export_path_fails_safely() -> None:
    catalog = load_catalog(CATALOG_PATH)
    payload = json.loads(GOLD_PLAN_PATH.read_text(encoding="utf-8"))
    payload["steps"][-1]["parameters"]["export_path"] = "../raw_data/session_export.json"

    with pytest.raises(PlanValidationError, match="traverse|approved|relative"):
        validate_plan(parse_plan_json(json.dumps(payload)), catalog)


def test_gold_plan_fixture_matches_programmatic_primary_plan() -> None:
    catalog = load_catalog(CATALOG_PATH)
    expected = parse_plan_json(GOLD_PLAN_PATH.read_text(encoding="utf-8")).to_json()
    actual = primary_gold_plan(
        catalog,
        export_path="planner_runs/upenn_gbm_00013_k20_k40/session_export.json",
    ).to_json()

    assert actual == expected


def test_planner_prompt_forbids_code_and_requests_json_only() -> None:
    prompt = build_planner_prompt(
        "Compare k=20 and k=40",
        catalog_context={"cases": ["UPENN-GBM-00013"]},
        session_state={"selected": []},
    )

    assert "Return only JSON" in prompt
    assert "Do not include markdown, prose, code, shell commands, Python, or arbitrary URLs" in prompt
    assert "temperature 0" in prompt
    assert "Plan JSON Schema" in prompt
    assert set(ActionRegistry().names()) == {
        "export_session",
        "select_variants",
        "set_side_by_side_view",
        "summarize_topology_differences",
    }
