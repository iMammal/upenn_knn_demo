from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from exporters.deepcytocave.catalog import MissingFixedParameterError, load_catalog
from exporters.deepcytocave.planner import (
    ActionRegistry,
    DEFAULT_COMPARISON_REF,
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
LEFT_VARIANT_ID = "UPENN-GBM-00013_11__n21760__max64000__s0__k20__c16"
RIGHT_VARIANT_ID = "UPENN-GBM-00013_11__n21760__max64000__s0__k40__c16"
OTHER_VARIANT_ID = "UPENN-GBM-00013_11__n21760__max64000__s1729__k80__c16"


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
    assert validated.action_parameters["select_k20_k40"]["left_variant_id"] == LEFT_VARIANT_ID
    assert validated.action_parameters["select_k20_k40"]["right_variant_id"] == RIGHT_VARIANT_ID


def test_preferred_gold_plan_does_not_require_model_generated_variant_ids_or_paths() -> None:
    plan_text = GOLD_PLAN_PATH.read_text(encoding="utf-8")
    plan = parse_plan_json(plan_text)

    assert "left_variant_id" not in plan_text
    assert "right_variant_id" not in plan_text
    assert "export_path" not in plan_text
    assert not re.search(r"UPENN-GBM-\d+_11__n\d+__max\d+__s\d+__k\d+__c\d+", plan_text)
    assert all(step.parameters.get("comparison_ref") == DEFAULT_COMPARISON_REF for step in plan.steps)


def test_symbolic_comparison_references_resolve_to_exact_catalog_records() -> None:
    catalog = load_catalog(CATALOG_PATH)
    plan = parse_plan_json(GOLD_PLAN_PATH.read_text(encoding="utf-8"))

    validated = validate_plan(plan, catalog)

    assert validated.comparison.left_variant.variant_id == LEFT_VARIANT_ID
    assert validated.comparison.right_variant.variant_id == RIGHT_VARIANT_ID
    assert validated.action_parameters["display_side_by_side"]["comparison_ref"] == DEFAULT_COMPARISON_REF
    assert validated.action_parameters["display_side_by_side"]["left_variant_id"] == LEFT_VARIANT_ID
    assert validated.action_parameters["display_side_by_side"]["right_variant_id"] == RIGHT_VARIANT_ID


def test_later_action_cannot_swap_in_different_legacy_pair() -> None:
    catalog = load_catalog(CATALOG_PATH)
    payload = json.loads(GOLD_PLAN_PATH.read_text(encoding="utf-8"))
    payload["steps"][1]["parameters"]["left_variant_id"] = LEFT_VARIANT_ID
    payload["steps"][1]["parameters"]["right_variant_id"] = OTHER_VARIANT_ID

    with pytest.raises(PlanValidationError, match="expected"):
        validate_plan(parse_plan_json(json.dumps(payload)), catalog)


def test_legacy_full_ids_are_accepted_only_when_they_match_resolved_pair() -> None:
    catalog = load_catalog(CATALOG_PATH)
    payload = json.loads(GOLD_PLAN_PATH.read_text(encoding="utf-8"))
    payload["steps"][0]["parameters"]["left_variant_id"] = LEFT_VARIANT_ID
    payload["steps"][0]["parameters"]["right_variant_id"] = RIGHT_VARIANT_ID

    with pytest.warns(DeprecationWarning, match="deprecated legacy variant IDs"):
        validated = validate_plan(parse_plan_json(json.dumps(payload)), catalog)

    assert validated.action_parameters["select_k20_k40"]["left_variant_id"] == LEFT_VARIANT_ID
    assert validated.action_parameters["select_k20_k40"]["right_variant_id"] == RIGHT_VARIANT_ID


def test_unknown_symbolic_comparison_ref_is_rejected() -> None:
    catalog = load_catalog(CATALOG_PATH)
    payload = json.loads(GOLD_PLAN_PATH.read_text(encoding="utf-8"))
    payload["steps"][1]["parameters"]["comparison_ref"] = "alternate_pair"

    with pytest.raises(PlanValidationError, match="unknown comparison_ref"):
        validate_plan(parse_plan_json(json.dumps(payload)), catalog)


def test_catalog_resolution_does_not_construct_canonical_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    import exporters.deepcytocave.catalog as catalog_module

    catalog = load_catalog(CATALOG_PATH)
    plan = parse_plan_json(GOLD_PLAN_PATH.read_text(encoding="utf-8"))

    def fail_if_called(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("validation must use existing catalog records")

    monkeypatch.setattr(catalog_module, "format_variant_id", fail_if_called)

    validated = validate_plan(plan, catalog)

    assert validated.comparison.left_variant.variant_id == LEFT_VARIANT_ID


def test_missing_fixed_parameters_raise_typed_resolution_error() -> None:
    catalog = load_catalog(CATALOG_PATH)
    payload = json.loads(GOLD_PLAN_PATH.read_text(encoding="utf-8"))
    payload["comparison_request"]["fixed_parameters"] = {"seed": 0}

    with pytest.raises(MissingFixedParameterError):
        catalog.find_matched_comparison_request(parse_plan_json(json.dumps(payload)).comparison_request)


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
    payload["steps"][0]["parameters"]["right_variant_id"] = RIGHT_VARIANT_ID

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
    assert "Plan contract summary" in prompt
    assert "structured output schema" in prompt
    assert "Plan JSON Schema" not in prompt
    assert '"$defs"' not in prompt
    assert set(ActionRegistry().names()) == {
        "export_session",
        "select_variants",
        "set_side_by_side_view",
        "summarize_topology_differences",
    }
