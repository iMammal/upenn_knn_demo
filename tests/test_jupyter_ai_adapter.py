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
    DEFAULT_OLLAMA_CONTEXT_LENGTH,
    DEEPCYTOCAVE_MODEL_CONTEXT_LENGTH_ENV_VAR,
    DEEPCYTOCAVE_MODEL_TIMEOUT_ENV_VAR,
    EmptyModelResponseError,
    FakePlannerModelProvider,
    InvalidPlanJSONError,
    InvalidPlanSchemaError,
    JupyterAIPlannerAdapter,
    LocalModelEndpointError,
    MalformedModelResponseError,
    ModelInvocationError,
    OPTIONAL_OLLAMA_SMOKE_TIMEOUT_SECONDS,
    OllamaPlannerModelProvider,
    UnregisteredActionError,
    plan_model_json_schema,
    normalize_model_response,
    response_digest,
    resolve_model_context_length,
    resolve_model_timeout_seconds,
    validate_local_model_host,
)
from exporters.deepcytocave.planner import PRIMARY_PROMPT, Plan, build_planner_prompt, compact_catalog_context_for_prompt


CATALOG_PATH = REPO_ROOT / "catalog.json"
GOLD_PLAN_PATH = REPO_ROOT / "tests" / "fixtures" / "deepcytocave_planner" / "gold_primary_plan.json"


class FakeOllamaResponse:
    def __init__(self, payload: dict[str, object], *, status: int = 200) -> None:
        self.payload = payload
        self.status = status

    def __enter__(self) -> "FakeOllamaResponse":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:  # noqa: ANN001
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


class RecordingOllamaOpener:
    def __init__(self, payload: dict[str, object] | None = None, *, error: Exception | None = None) -> None:
        self.payload = payload or {}
        self.error = error
        self.requests: list[object] = []
        self.timeouts: list[float] = []

    def open(self, request, timeout: float):  # noqa: ANN001, ANN201
        self.requests.append(request)
        self.timeouts.append(timeout)
        if self.error is not None:
            raise self.error
        return FakeOllamaResponse(self.payload)


def gold_plan_json() -> str:
    return GOLD_PLAN_PATH.read_text(encoding="utf-8")


def primary_catalog_context() -> dict[str, object]:
    catalog = load_catalog(CATALOG_PATH)
    comparison = catalog.find_matched_comparison(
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
    return {
        "case_id": "UPENN-GBM-00013",
        "comparison_ref": "primary_comparison",
        "differing_parameter": comparison.differing_parameter,
        "available_values": {
            comparison.differing_parameter: [comparison.left_value, comparison.right_value],
        },
        "fixed_parameters": comparison.fixed_parameters,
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


def test_prompt_asks_for_symbolic_refs_not_variant_ids_or_paths() -> None:
    prompt = build_planner_prompt(
        PRIMARY_PROMPT,
        primary_catalog_context(),
        {"selected_variant_ids": []},
    )

    assert "scientific comparison intent" in prompt
    assert "comparison_ref 'primary_comparison'" in prompt
    assert "do not include left_variant_id or right_variant_id" in prompt
    assert "Do not invent filenames" in prompt
    assert "Required top-level fields" in prompt
    assert "Allowed action names" in prompt
    assert "Plan JSON Schema" not in prompt
    assert '"$defs"' not in prompt
    assert "model_json_schema" not in prompt
    assert "UPENN-GBM-00013_11__n21760__max64000__s0__k20__c16" not in prompt


def test_compact_catalog_context_keeps_relevant_values_and_drops_authoritative_artifacts() -> None:
    compact = compact_catalog_context_for_prompt(
        {
            **primary_catalog_context(),
            "available_variants": ["UPENN-GBM-00013_11__n21760__max64000__s0__k20__c16"],
            "topology_path": "deepcytocave_exports/data/topology.csv",
            "network_file": "edges.csv",
            "catalog": {"too": "large"},
        }
    )

    assert compact == primary_catalog_context()
    assert compact["available_values"] == {"knn_k": [20, 40]}
    assert compact["fixed_parameters"]["seed"] == 0
    assert "available_variants" not in compact
    assert "topology_path" not in compact
    assert "network_file" not in compact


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


def test_default_local_model_uses_installed_smoke_target() -> None:
    assert DEFAULT_DEEPCYTOCAVE_MODEL == "ollama:deepseek-r1:8b"


def test_ollama_timeout_configuration_uses_env_and_explicit_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DEEPCYTOCAVE_MODEL_TIMEOUT_ENV_VAR, "123.5")

    provider = OllamaPlannerModelProvider()
    explicit_provider = OllamaPlannerModelProvider(timeout_seconds=17)

    assert provider.timeout_seconds == 123.5
    assert explicit_provider.timeout_seconds == 17.0


def test_optional_ollama_smoke_timeout_defaults_to_300_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DEEPCYTOCAVE_MODEL_TIMEOUT_ENV_VAR, raising=False)

    timeout = resolve_model_timeout_seconds(None, OPTIONAL_OLLAMA_SMOKE_TIMEOUT_SECONDS)

    assert timeout == 300.0


def test_ollama_context_length_defaults_to_8192(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DEEPCYTOCAVE_MODEL_CONTEXT_LENGTH_ENV_VAR, raising=False)

    provider = OllamaPlannerModelProvider()

    assert provider.context_length == DEFAULT_OLLAMA_CONTEXT_LENGTH == 8192


def test_ollama_context_length_uses_environment_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DEEPCYTOCAVE_MODEL_CONTEXT_LENGTH_ENV_VAR, "4096")

    provider = OllamaPlannerModelProvider()

    assert provider.context_length == 4096
    assert resolve_model_context_length(2048) == 2048


@pytest.mark.parametrize("raw", ["0", "1023", "131073", "8192.0", "nan", "inf", "-1", ""])
def test_ollama_context_length_rejects_invalid_values(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv(DEEPCYTOCAVE_MODEL_CONTEXT_LENGTH_ENV_VAR, raw)

    with pytest.raises(ValueError, match=DEEPCYTOCAVE_MODEL_CONTEXT_LENGTH_ENV_VAR):
        OllamaPlannerModelProvider()


def test_ollama_generate_payload_requests_schema_and_deterministic_options() -> None:
    response_payload = {
        "response": gold_plan_json(),
        "total_duration": 101,
        "load_duration": 202,
        "prompt_eval_count": 11,
        "prompt_eval_duration": 303,
        "eval_count": 22,
        "eval_duration": 404,
        "done_reason": "stop",
    }
    provider = OllamaPlannerModelProvider(model_name="ollama:deepseek-r1:8b", timeout_seconds=9, context_length=4096)
    opener = RecordingOllamaOpener(response_payload)
    provider._opener = opener  # noqa: SLF001

    response = provider.generate("local prompt")

    assert response == gold_plan_json()
    assert opener.timeouts == [9.0]
    payload = json.loads(opener.requests[0].data.decode("utf-8"))  # type: ignore[attr-defined]
    assert payload["model"] == "deepseek-r1:8b"
    assert payload["prompt"] == "local prompt"
    assert payload["stream"] is False
    expected_schema = Plan.model_json_schema() if hasattr(Plan, "model_json_schema") else plan_model_json_schema()
    assert payload["format"] == expected_schema
    assert payload["think"] is False
    assert payload["keep_alive"] == "10m"
    assert payload["options"] == {"temperature": 0, "num_ctx": 4096}
    assert provider.last_diagnostics is not None
    assert provider.last_diagnostics.as_dict() == {
        "context_length": 4096,
        "total_duration": 101,
        "load_duration": 202,
        "prompt_eval_count": 11,
        "prompt_eval_duration": 303,
        "eval_count": 22,
        "eval_duration": 404,
        "done_reason": "stop",
    }


def test_ollama_timeout_error_reports_context_without_prompt() -> None:
    provider = OllamaPlannerModelProvider(model_name="ollama:deepseek-r1:8b", timeout_seconds=1.5, context_length=2048)
    provider._opener = RecordingOllamaOpener(error=TimeoutError("do not leak transport detail"))  # noqa: SLF001

    with pytest.raises(ModelInvocationError) as excinfo:
        provider.generate("sensitive planner prompt")

    message = str(excinfo.value)
    assert "deepseek-r1:8b" in message
    assert "1.5 seconds" in message
    assert "http://127.0.0.1:11434" in message
    assert "awaiting model generation" in message
    assert "num_ctx 2048" in message
    assert "sensitive planner prompt" not in message
    assert "do not leak transport detail" not in message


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
    provider = OllamaPlannerModelProvider(
        model_name=os.environ.get("DEEPCYTOCAVE_MODEL", DEFAULT_DEEPCYTOCAVE_MODEL),
        timeout_seconds=resolve_model_timeout_seconds(None, OPTIONAL_OLLAMA_SMOKE_TIMEOUT_SECONDS),
    )
    adapter = JupyterAIPlannerAdapter(provider=provider)

    plan = adapter.generate_plan(
        PRIMARY_PROMPT,
        primary_catalog_context(),
        {"selected_variant_ids": [], "approved": False},
    )

    assert plan.schema_version == "0.1"
    assert plan.steps
