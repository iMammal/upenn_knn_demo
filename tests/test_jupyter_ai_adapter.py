from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from exporters.deepcytocave.catalog import load_catalog
from exporters.deepcytocave.jupyter_ai_adapter import (
    DEFAULT_DEEPCYTOCAVE_MODEL,
    EmptyModelResponseError,
    FakePlannerModelProvider,
    InvalidPlanJSONError,
    InvalidPlanSchemaError,
    JupyterAIPlannerAdapter,
    LocalModelEndpointError,
    MalformedModelResponseError,
    ModelInvocationError,
    OllamaPlannerModelProvider,
    UnregisteredActionError,
    normalize_model_response,
    response_digest,
    validate_local_model_host,
)
from exporters.deepcytocave.planner import PRIMARY_PROMPT, build_planner_prompt


CATALOG_PATH = REPO_ROOT / "catalog.json"
GOLD_PLAN_PATH = REPO_ROOT / "tests" / "fixtures" / "deepcytocave_planner" / "gold_primary_plan.json"


def gold_plan_json() -> str:
    return GOLD_PLAN_PATH.read_text(encoding="utf-8")


def primary_catalog_context() -> dict[str, object]:
    catalog = load_catalog(CATALOG_PATH)
    return {
        "case_id": "UPENN-GBM-00013",
        "available_variants": [
            variant.variant_id
            for variant in catalog.list_variants("UPENN-GBM-00013")
            if variant.parameters.seed == 0 and variant.parameters.kmeans_cluster_count == 16
        ],
    }


def test_raw_json_plan_parses_successfully() -> None:
    provider = FakePlannerModelProvider(gold_plan_json())
    adapter = JupyterAIPlannerAdapter(provider=provider)

    plan = adapter.generate_plan(PRIMARY_PROMPT, primary_catalog_context(), {"selected_variant_ids": []})

    assert plan.comparison_request.differing_parameter == "knn_k"
    assert plan.steps[0].action == "select_variants"


def test_single_fenced_json_block_parses_successfully() -> None:
    provider = FakePlannerModelProvider(f"```json\n{gold_plan_json()}\n```")
    adapter = JupyterAIPlannerAdapter(provider=provider)

    plan = adapter.generate_plan(PRIMARY_PROMPT, primary_catalog_context())

    assert plan.steps[-1].action == "export_session"


def test_prose_before_json_is_rejected() -> None:
    with pytest.raises(MalformedModelResponseError):
        normalize_model_response(f"Here is the plan:\n{gold_plan_json()}")


def test_prose_after_json_is_rejected() -> None:
    with pytest.raises(MalformedModelResponseError):
        normalize_model_response(f"{gold_plan_json()}\nDone.")


def test_multiple_fenced_blocks_are_rejected() -> None:
    response = f"```json\n{gold_plan_json()}\n```\n```json\n{gold_plan_json()}\n```"

    with pytest.raises(MalformedModelResponseError):
        normalize_model_response(response)


def test_multiple_json_objects_are_rejected() -> None:
    with pytest.raises(InvalidPlanJSONError):
        normalize_model_response('{"a": 1}{"b": 2}')


def test_invalid_json_is_rejected() -> None:
    with pytest.raises(InvalidPlanJSONError):
        normalize_model_response('{"schema_version": "0.1",}')


def test_valid_json_with_invalid_plan_schema_is_rejected() -> None:
    provider = FakePlannerModelProvider(json.dumps({"schema_version": "0.1"}))
    adapter = JupyterAIPlannerAdapter(provider=provider)

    with pytest.raises(InvalidPlanSchemaError):
        adapter.generate_plan(PRIMARY_PROMPT, primary_catalog_context())


def test_unknown_action_is_rejected_by_existing_planner_validation_path() -> None:
    payload = json.loads(gold_plan_json())
    payload["steps"][0]["action"] = "run_python"
    provider = FakePlannerModelProvider(json.dumps(payload))
    adapter = JupyterAIPlannerAdapter(provider=provider)
    catalog = load_catalog(CATALOG_PATH)

    with pytest.raises(UnregisteredActionError, match="unregistered action"):
        adapter.generate_proposal(
            PRIMARY_PROMPT,
            catalog=catalog,
            catalog_context=primary_catalog_context(),
            session_state={"selected_variant_ids": []},
        )


def test_fake_provider_receives_exact_prompt_from_existing_builder() -> None:
    catalog_context = primary_catalog_context()
    session_state = {"selected_variant_ids": []}
    expected_prompt = build_planner_prompt(PRIMARY_PROMPT, catalog_context, session_state)
    provider = FakePlannerModelProvider(gold_plan_json())
    adapter = JupyterAIPlannerAdapter(provider=provider)

    adapter.generate_plan(PRIMARY_PROMPT, catalog_context, session_state)

    assert provider.prompts == [expected_prompt]


def test_adapter_generates_proposal_but_never_executes_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    import exporters.deepcytocave.planner as planner

    def fail_if_called(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("adapter must not execute plans")

    monkeypatch.setattr(planner, "execute_validated_plan", fail_if_called)
    provider = FakePlannerModelProvider(gold_plan_json())
    adapter = JupyterAIPlannerAdapter(provider=provider)
    catalog = load_catalog(CATALOG_PATH)

    proposal = adapter.generate_proposal(
        PRIMARY_PROMPT,
        catalog=catalog,
        catalog_context=primary_catalog_context(),
        session_state={"selected_variant_ids": []},
    )

    assert proposal.validation.metrics.schema_validity is True


def test_provider_failure_becomes_typed_adapter_error() -> None:
    provider = FakePlannerModelProvider(error=RuntimeError("provider down"))
    adapter = JupyterAIPlannerAdapter(provider=provider)

    with pytest.raises(ModelInvocationError):
        adapter.generate_plan(PRIMARY_PROMPT, primary_catalog_context())


def test_empty_model_output_is_rejected() -> None:
    with pytest.raises(EmptyModelResponseError):
        normalize_model_response("")


def test_whitespace_only_output_is_rejected() -> None:
    with pytest.raises(EmptyModelResponseError):
        normalize_model_response(" \n\t ")


def test_response_digest_is_deterministic() -> None:
    raw = gold_plan_json()

    assert response_digest(raw) == response_digest(raw)
    assert response_digest(raw) != response_digest(raw + "\n")


def test_local_endpoint_validation_accepts_localhost_and_loopback() -> None:
    assert validate_local_model_host("http://localhost:11434") == "http://localhost:11434"
    assert validate_local_model_host("http://127.0.0.1:11434") == "http://127.0.0.1:11434"


def test_local_endpoint_validation_rejects_remote_hosts() -> None:
    with pytest.raises(LocalModelEndpointError, match="localhost"):
        validate_local_model_host("http://example.com:11434")
    with pytest.raises(LocalModelEndpointError, match="credentials"):
        validate_local_model_host("http://user:pass@localhost:11434")
    with pytest.raises(LocalModelEndpointError, match="path"):
        validate_local_model_host("http://localhost:11434/api")


@pytest.mark.skipif(
    os.environ.get("DEEPCYTOCAVE_MODEL_TESTS") != "1",
    reason="set DEEPCYTOCAVE_MODEL_TESTS=1 to run the local Ollama planner smoke test",
)
def test_optional_ollama_model_smoke_returns_typed_plan() -> None:
    provider = OllamaPlannerModelProvider(model_name=os.environ.get("DEEPCYTOCAVE_MODEL", DEFAULT_DEEPCYTOCAVE_MODEL))
    adapter = JupyterAIPlannerAdapter(provider=provider)

    plan = adapter.generate_plan(
        PRIMARY_PROMPT,
        primary_catalog_context(),
        {"selected_variant_ids": [], "approved": False},
    )

    assert plan.schema_version == "0.1"
    assert plan.steps
