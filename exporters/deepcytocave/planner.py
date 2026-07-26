"""Constrained planner-executor layer for DeepCytoCave catalog workflows."""

from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from pydantic import BaseModel, Field

try:  # Pydantic v2
    from pydantic import ConfigDict, field_validator

    PYDANTIC_V2 = True
except ImportError:  # Pydantic v1
    from pydantic import validator as field_validator

    ConfigDict = None  # type: ignore[assignment]
    PYDANTIC_V2 = False

from exporters.deepcytocave.catalog import (
    Catalog,
    ComparisonRequest,
    ComparisonResult,
    VariantNotFoundError,
    deterministic_json,
    is_absolute_path_string,
    load_catalog,
    model_to_data,
)
from exporters.deepcytocave.cytocave_live import (
    CYTOCAVE_BASE_URL_ENV_VAR,
    DEFAULT_CYTOCAVE_BASE_URL,
    ApprovedCytoCaveClient,
    CytoCaveIntegrationError,
    build_compare_request,
    compute_topology_comparison,
    parse_compare_response,
    parse_export_response,
    parse_session_state_response,
    resolve_cytocave_comparison,
    response_timestamp,
)


PLAN_SCHEMA_VERSION = "0.1"
DEFAULT_COMPARISON_REF = "primary_comparison"
PRIMARY_PROMPT = (
    "Compare k=20 and k=40 for UPENN-GBM-00013 while holding seed and cluster "
    "count constant, display them side by side, summarize topology differences, "
    "and export the results."
)


class PlannerError(Exception):
    """Base class for constrained planner errors."""


class PlanValidationError(PlannerError):
    """Raised when a plan fails schema, action, or scientific validation."""


class PlanApprovalError(PlannerError):
    """Raised when execution is requested without explicit approval."""


class EndpointExecutionError(PlannerError):
    """Raised when an approved endpoint call fails."""


class PlannerModel(BaseModel):
    if PYDANTIC_V2:
        model_config = ConfigDict(extra="forbid", frozen=True)
    else:

        class Config:
            extra = "forbid"
            allow_mutation = False


class PlanStep(PlannerModel):
    """One allow-listed deterministic executor action proposed by the planner."""

    step_id: str = Field(..., description="Stable step identifier, unique within the plan.")
    action: str = Field(..., description="ActionRegistry action name.")
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description="Action parameters validated by the registered action model.",
    )
    rationale: str | None = Field(
        default=None,
        description="Short non-executable explanation of why the step is needed.",
    )


class Plan(PlannerModel):
    """Schema-valid JSON plan produced by the planner and executed after approval."""

    schema_version: str = Field(default=PLAN_SCHEMA_VERSION, description="Plan schema version.")
    goal: str = Field(..., description="Natural-language user goal this plan addresses.")
    comparison_request: ComparisonRequest = Field(
        ...,
        description="Scientific comparison request that must pass catalog validation.",
    )
    steps: list[PlanStep] = Field(..., min_length=1, description="Allow-listed executor steps.")

    @field_validator("schema_version")
    def _check_schema_version(cls, value: str) -> str:
        if value != PLAN_SCHEMA_VERSION:
            raise ValueError(f"unsupported plan schema_version {value!r}")
        return value

    @field_validator("steps")
    def _check_unique_steps(cls, value: list[PlanStep]) -> list[PlanStep]:
        step_ids = [step.step_id for step in value]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("step_id values must be unique")
        return value

    def to_json(self) -> str:
        return deterministic_json(model_to_data(self))


class SelectVariantsParams(PlannerModel):
    comparison_ref: str = Field(
        default=DEFAULT_COMPARISON_REF,
        description="Symbolic reference to the validated Plan.comparison_request.",
    )
    comparison_id: str = Field(
        default=DEFAULT_COMPARISON_REF,
        description="Stable local comparison identifier; not a filename, path, subject ID, or dataset ID.",
    )
    left_variant_id: str | None = Field(
        default=None,
        description="Deprecated legacy field. If supplied, it must match the catalog-resolved left variant.",
    )
    right_variant_id: str | None = Field(
        default=None,
        description="Deprecated legacy field. If supplied, it must match the catalog-resolved right variant.",
    )


class SetSideBySideViewParams(PlannerModel):
    comparison_ref: str = Field(
        default=DEFAULT_COMPARISON_REF,
        description="Symbolic reference to the validated Plan.comparison_request.",
    )
    left_variant_id: str | None = Field(
        default=None,
        description="Deprecated legacy field. If supplied, it must match the catalog-resolved left variant.",
    )
    right_variant_id: str | None = Field(
        default=None,
        description="Deprecated legacy field. If supplied, it must match the catalog-resolved right variant.",
    )
    layout: str = Field(default="side_by_side", description="Visualization layout name.")
    title: str | None = Field(default=None, description="Human-readable view title.")

    @field_validator("layout")
    def _layout_must_be_side_by_side(cls, value: str) -> str:
        if value != "side_by_side":
            raise ValueError("layout must be 'side_by_side'")
        return value


class SummarizeTopologyParams(PlannerModel):
    comparison_ref: str = Field(
        default=DEFAULT_COMPARISON_REF,
        description="Symbolic reference to the validated Plan.comparison_request.",
    )
    summary_id: str = Field(
        default=f"{DEFAULT_COMPARISON_REF}_topology_delta",
        description="Stable local summary identifier; not a filename, path, subject ID, or dataset ID.",
    )
    left_variant_id: str | None = Field(
        default=None,
        description="Deprecated legacy field. If supplied, it must match the catalog-resolved left variant.",
    )
    right_variant_id: str | None = Field(
        default=None,
        description="Deprecated legacy field. If supplied, it must match the catalog-resolved right variant.",
    )


class ExportSessionParams(PlannerModel):
    comparison_ref: str = Field(
        default=DEFAULT_COMPARISON_REF,
        description="Symbolic reference to the validated Plan.comparison_request.",
    )
    export_path: str | None = Field(
        default=None,
        description="Deprecated legacy field. Execution writes artifacts under the approved run_dir.",
    )
    include_plan: bool = Field(default=True, description="Include validated plan reference in export.")
    include_catalog_refs: bool = Field(default=True, description="Include selected catalog variant IDs.")


class ActionResult(PlannerModel):
    step_id: str
    action: str
    method: str
    endpoint: str
    request: dict[str, Any]
    response: dict[str, Any]


class PlannerMetrics(PlannerModel):
    schema_validity: bool = False
    correct_variant_selection: bool = False
    execution_success: bool = False
    replay_success: bool = False
    unnecessary_step_count: int = 0


class ValidatedPlan(PlannerModel):
    plan: Plan
    comparison: ComparisonResult
    action_parameters: dict[str, dict[str, Any]]
    metrics: PlannerMetrics


@dataclass(frozen=True)
class ActionSpec:
    name: str
    method: str
    endpoint: str
    parameter_model: type[PlannerModel]
    required: bool = True


class ActionRegistry:
    """Allow-list of deterministic actions and their fixed REST endpoint schemas."""

    def __init__(self, specs: list[ActionSpec] | None = None) -> None:
        self._specs = {spec.name: spec for spec in (specs or default_action_specs())}

    def get(self, action_name: str) -> ActionSpec:
        try:
            return self._specs[action_name]
        except KeyError as exc:
            raise PlanValidationError(f"unregistered action {action_name!r}") from exc

    def names(self) -> list[str]:
        return sorted(self._specs)

    def specs(self) -> list[ActionSpec]:
        return [self._specs[name] for name in self.names()]


class RestClient(Protocol):
    def call(self, method: str, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Call an approved REST endpoint."""


class ApprovedRestClient:
    """Compatibility wrapper around the localhost-only live CytoCave client."""

    def __init__(self, base_url: str | None = None, *, timeout_seconds: float = 15.0) -> None:
        self.base_url = base_url or os.environ.get(CYTOCAVE_BASE_URL_ENV_VAR, DEFAULT_CYTOCAVE_BASE_URL)
        self.timeout_seconds = timeout_seconds
        self._client = ApprovedCytoCaveClient(self.base_url, timeout_seconds=timeout_seconds)

    def call(self, method: str, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            if method == "GET" and endpoint == "/session/state":
                return model_to_data(parse_session_state_response(self._client.request(method, endpoint)))
            if method == "POST" and endpoint == "/variants/compare":
                return model_to_data(parse_compare_response(self._client.request(method, endpoint, payload)))
            if method == "POST" and endpoint == "/export/session":
                return model_to_data(parse_export_response(self._client.request(method, endpoint, {})))
        except CytoCaveIntegrationError as exc:
            raise EndpointExecutionError(str(exc)) from exc
        raise EndpointExecutionError(f"endpoint is not allow-listed for live integration: {method} {endpoint}")


class FakeRestClient:
    """Test/demo REST client that records approved calls without network access."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def call(self, method: str, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        call = {"method": method, "endpoint": endpoint, "payload": payload}
        self.calls.append(call)
        return {"ok": True, "call_index": len(self.calls), **call}


@dataclass(frozen=True)
class ValidationContext:
    allowed_export_roots: tuple[Path, ...] = (Path("planner_runs"), Path("exports"), Path("demo"))


def default_action_specs() -> list[ActionSpec]:
    return [
        ActionSpec(
            name="select_variants",
            method="LOCAL",
            endpoint="catalog://variants/select",
            parameter_model=SelectVariantsParams,
        ),
        ActionSpec(
            name="set_side_by_side_view",
            method="POST",
            endpoint="/variants/compare",
            parameter_model=SetSideBySideViewParams,
        ),
        ActionSpec(
            name="summarize_topology_differences",
            method="LOCAL",
            endpoint="local://topology/summary",
            parameter_model=SummarizeTopologyParams,
        ),
        ActionSpec(
            name="export_session",
            method="POST",
            endpoint="/export/session",
            parameter_model=ExportSessionParams,
        ),
    ]


def build_planner_prompt(goal: str, catalog_context: dict[str, Any], session_state: dict[str, Any]) -> str:
    return (
        "You are a constrained DeepCytoCave planner. Return only JSON that validates "
        "against the structured output schema. Do not include markdown, prose, code, "
        "shell commands, Python, or arbitrary URLs. Use temperature 0.\n\n"
        f"{planner_contract_summary()}\n\n"
        f"Goal:\n{goal}\n\n"
        f"Compact catalog context JSON:\n{deterministic_json(compact_catalog_context_for_prompt(catalog_context))}\n"
        f"Current session state JSON:\n{deterministic_json(session_state)}"
    )


def planner_contract_summary() -> str:
    actions = ", ".join(ActionRegistry().names())
    return (
        "Plan contract summary:\n"
        "- Required top-level fields: schema_version, goal, comparison_request, steps.\n"
        "- comparison_request must specify scientific comparison intent: case_id, differing_parameter, left_value, right_value, "
        "and fixed_parameters using only catalog-visible values.\n"
        f"- Allowed action names: {actions}.\n"
        f"- Every step must refer to the validated pair with comparison_ref {DEFAULT_COMPARISON_REF!r}; "
        "do not include left_variant_id or right_variant_id.\n"
        "- Do not invent filenames, filesystem paths, URLs, canonical variant IDs, dataset folders, "
        "lookup table IDs, or CytoCave subject IDs.\n"
        "- Compact valid step example: "
        '{"step_id":"select_k20_k40","action":"select_variants",'
        f'"parameters":{{"comparison_ref":"{DEFAULT_COMPARISON_REF}"}}}}'
    )


def compact_catalog_context_for_prompt(catalog_context: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "case_id",
        "cases",
        "comparison_ref",
        "differing_parameter",
        "available_values",
        "fixed_parameters",
        "left_value",
        "right_value",
        "parameters",
    }
    compact: dict[str, Any] = {}
    for key in sorted(catalog_context):
        if key in allowed:
            compact[key] = sort_prompt_context_value(catalog_context[key])
    return compact


def sort_prompt_context_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: sort_prompt_context_value(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [sort_prompt_context_value(item) for item in value]
    return value


def plan_schema() -> dict[str, Any]:
    if hasattr(Plan, "model_json_schema"):
        return Plan.model_json_schema(ref_template="#/$defs/{model}")
    return Plan.schema(ref_template="#/definitions/{model}")


def parse_plan_json(text: str) -> Plan:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PlanValidationError(f"planner returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise PlanValidationError("planner output must be a JSON object")
    try:
        if hasattr(Plan, "model_validate"):
            return Plan.model_validate(payload)
        return Plan.parse_obj(payload)
    except Exception as exc:
        raise PlanValidationError(f"planner output does not match Plan schema: {exc}") from exc


def validate_plan(
    plan: Plan,
    catalog: Catalog,
    *,
    registry: ActionRegistry | None = None,
    context: ValidationContext | None = None,
) -> ValidatedPlan:
    registry = registry or ActionRegistry()
    context = context or ValidationContext()
    comparison = catalog.find_matched_comparison_request(plan.comparison_request)
    action_parameters: dict[str, dict[str, Any]] = {}
    unnecessary_step_count = 0

    seen_required: set[str] = set()
    for step in plan.steps:
        spec = registry.get(step.action)
        params = parse_action_parameters(spec, step.parameters)
        params_data = model_to_data(params)
        validate_comparison_ref(step.action, params_data)
        validate_legacy_variant_pair(step.action, params_data, catalog, comparison)
        if step.action == "export_session":
            export_path = params_data.get("export_path")
            if export_path is not None:
                validate_export_path(str(export_path), context)
        action_parameters[step.step_id] = canonicalize_action_parameters(step.action, params_data, comparison)
        if spec.required:
            seen_required.add(step.action)
        else:
            unnecessary_step_count += 1

    missing = {spec.name for spec in registry.specs() if spec.required} - seen_required
    if missing:
        raise PlanValidationError(f"plan is missing required action(s): {', '.join(sorted(missing))}")

    expected_ids = {comparison.left_variant.variant_id, comparison.right_variant.variant_id}
    selected_ids = {
        value
        for params in action_parameters.values()
        for key, value in params.items()
        if key.endswith("variant_id")
    }
    metrics = PlannerMetrics(
        schema_validity=True,
        correct_variant_selection=expected_ids.issubset(selected_ids),
        unnecessary_step_count=unnecessary_step_count,
    )
    return ValidatedPlan(
        plan=plan,
        comparison=comparison,
        action_parameters=action_parameters,
        metrics=metrics,
    )


def execute_validated_plan(
    validated: ValidatedPlan,
    *,
    client: RestClient,
    run_dir: Path,
    registry: ActionRegistry | None = None,
    cytocave_export_roots: tuple[Path, ...] = (Path("deepcytocave_exports"),),
    approved: bool = False,
    replay: bool = False,
) -> PlannerMetrics:
    if not approved:
        raise PlanApprovalError("human approval is required before executing a validated plan")
    registry = registry or ActionRegistry()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plan.json").write_text(validated.plan.to_json(), encoding="utf-8")
    metrics = PlannerMetrics(
        schema_validity=validated.metrics.schema_validity,
        correct_variant_selection=validated.metrics.correct_variant_selection,
        unnecessary_step_count=validated.metrics.unnecessary_step_count,
    )

    run_log_path = run_dir / "run_log.jsonl"
    export_payload: dict[str, Any] | None = None
    resolved_cytocave = resolve_cytocave_comparison(
        validated.comparison,
        export_roots=cytocave_export_roots,
    )
    with run_log_path.open("w", encoding="utf-8") as handle:
        for index, step in enumerate(validated.plan.steps, start=1):
            spec = registry.get(step.action)
            payload = validated.action_parameters[step.step_id]
            method = spec.method
            endpoint = spec.endpoint
            request_payload = payload
            if step.action == "select_variants":
                response = {
                    "ok": True,
                    "left_variant_id": validated.comparison.left_variant.variant_id,
                    "right_variant_id": validated.comparison.right_variant.variant_id,
                    "left_subject_id": resolved_cytocave.left.subject_id,
                    "right_subject_id": resolved_cytocave.right.subject_id,
                    "dataset_folder": resolved_cytocave.dataset_folder,
                    "lookup_table_id": resolved_cytocave.lookup_table_id,
                }
            elif step.action == "set_side_by_side_view":
                compare_request = build_compare_request(resolved_cytocave)
                request_payload = model_to_data(compare_request)
                response = client.call("POST", "/variants/compare", request_payload)
                method = "POST"
                endpoint = "/variants/compare"
            elif step.action == "summarize_topology_differences":
                topology_artifact = compute_topology_comparison(
                    validated.comparison,
                    resolved_cytocave,
                    run_dir,
                )
                response = model_to_data(topology_artifact)
            elif step.action == "export_session":
                session_state = client.call("GET", "/session/state", {})
                export_response = client.call("POST", "/export/session", {})
                response = {
                    "session_state": session_state,
                    "export_session": export_response,
                    "response_timestamp": response_timestamp(),
                }
                method = "POST"
                endpoint = "/export/session"
            else:  # Registry validation should make this unreachable.
                raise EndpointExecutionError(f"unsupported action {step.action!r}")
            record = ActionResult(
                step_id=step.step_id,
                action=step.action,
                method=method,
                endpoint=endpoint,
                request=request_payload,
                response=response,
            )
            handle.write(
                json.dumps(
                    {
                        "event_index": index,
                        "event": "step_executed",
                        "replay": replay,
                        **model_to_data(record),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            )
            if step.action == "export_session":
                export_response = response["export_session"]
                export_descriptor = export_response.get("export", {})
                cytocave_export = {
                    "revision": export_response.get("revision"),
                    "fileName": export_descriptor.get("fileName"),
                    "path": export_descriptor.get("path"),
                    "url": export_descriptor.get("url"),
                    "response_timestamp": response["response_timestamp"],
                    "session_state": response["session_state"],
                    "export_response": export_response,
                }
                (run_dir / "cytocave_export.json").write_text(
                    deterministic_json(cytocave_export),
                    encoding="utf-8",
                )
                export_payload = {
                    "plan_schema_version": validated.plan.schema_version,
                    "goal": validated.plan.goal,
                    "comparison": {
                        "case_id": validated.comparison.case_id,
                        "differing_parameter": validated.comparison.differing_parameter,
                        "left_variant_id": validated.comparison.left_variant.variant_id,
                        "right_variant_id": validated.comparison.right_variant.variant_id,
                        "confounds": validated.comparison.confounds,
                    },
                    "cytocave_export": cytocave_export,
                    "action_sequence": [plan_step.action for plan_step in validated.plan.steps],
                }

    if export_payload is None:
        export_payload = {"action_sequence": [step.action for step in validated.plan.steps]}
    (run_dir / "session_export.json").write_text(
        deterministic_json(export_payload),
        encoding="utf-8",
    )
    metrics = PlannerMetrics(
        schema_validity=metrics.schema_validity,
        correct_variant_selection=metrics.correct_variant_selection,
        execution_success=not replay,
        replay_success=replay,
        unnecessary_step_count=metrics.unnecessary_step_count,
    )
    return metrics


def replay_plan(
    plan_path: Path,
    catalog: Catalog,
    *,
    client: RestClient,
    run_dir: Path,
    registry: ActionRegistry | None = None,
    context: ValidationContext | None = None,
    cytocave_export_roots: tuple[Path, ...] = (Path("deepcytocave_exports"),),
    approved: bool = True,
) -> PlannerMetrics:
    plan = parse_plan_json(plan_path.read_text(encoding="utf-8"))
    validated = validate_plan(plan, catalog, registry=registry, context=context)
    return execute_validated_plan(
        validated,
        client=client,
        run_dir=run_dir,
        registry=registry,
        cytocave_export_roots=cytocave_export_roots,
        approved=approved,
        replay=True,
    )


def plan_with_llm(
    goal: str,
    *,
    catalog_context: dict[str, Any],
    session_state: dict[str, Any],
    complete: Callable[[str], str],
) -> Plan:
    prompt = build_planner_prompt(goal, catalog_context, session_state)
    return parse_plan_json(complete(prompt))


def primary_gold_plan(catalog: Catalog, *, export_path: str) -> Plan:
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
    return Plan(
        goal=PRIMARY_PROMPT,
        comparison_request=ComparisonRequest(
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
        ),
        steps=[
            PlanStep(
                step_id="select_k20_k40",
                action="select_variants",
                parameters={
                    "comparison_ref": DEFAULT_COMPARISON_REF,
                },
                rationale="Select the controlled k=20 and k=40 variants.",
            ),
            PlanStep(
                step_id="display_side_by_side",
                action="set_side_by_side_view",
                parameters={
                    "comparison_ref": DEFAULT_COMPARISON_REF,
                    "layout": "side_by_side",
                    "title": "UPENN-GBM-00013 seed 0 C16 k20 vs k40",
                },
                rationale="Display the matched variants side by side in CytoCave.",
            ),
            PlanStep(
                step_id="summarize_topology",
                action="summarize_topology_differences",
                parameters={
                    "comparison_ref": DEFAULT_COMPARISON_REF,
                    "summary_id": "upenn_gbm_00013_seed0_c16_topology_delta",
                },
                rationale="Compute a deterministic local topology-difference summary from catalog-resolved files.",
            ),
            PlanStep(
                step_id="export_results",
                action="export_session",
                parameters={
                    "comparison_ref": DEFAULT_COMPARISON_REF,
                    "include_plan": True,
                    "include_catalog_refs": True,
                },
                rationale="Export approved session state and catalog references.",
            ),
        ],
    )


def parse_action_parameters(spec: ActionSpec, parameters: dict[str, Any]) -> PlannerModel:
    try:
        if hasattr(spec.parameter_model, "model_validate"):
            return spec.parameter_model.model_validate(parameters)
        return spec.parameter_model.parse_obj(parameters)
    except Exception as exc:
        raise PlanValidationError(f"invalid parameters for action {spec.name!r}: {exc}") from exc


def validate_comparison_ref(action: str, parameters: dict[str, Any]) -> None:
    comparison_ref = parameters.get("comparison_ref", DEFAULT_COMPARISON_REF)
    if comparison_ref != DEFAULT_COMPARISON_REF:
        raise PlanValidationError(
            f"action {action!r} references unknown comparison_ref {comparison_ref!r}; "
            f"expected {DEFAULT_COMPARISON_REF!r}"
        )


def validate_variant_references(parameters: dict[str, Any], catalog: Catalog) -> None:
    for key, value in parameters.items():
        if key.endswith("variant_id") and value is not None:
            try:
                catalog.describe_variant(str(value))
            except VariantNotFoundError as exc:
                raise PlanValidationError(f"{key} references unknown variant {value!r}") from exc


def validate_legacy_variant_pair(
    action: str,
    parameters: dict[str, Any],
    catalog: Catalog,
    comparison: ComparisonResult,
) -> None:
    left = parameters.get("left_variant_id")
    right = parameters.get("right_variant_id")
    if left is None and right is None:
        return
    if left is None or right is None:
        raise PlanValidationError(
            f"action {action!r} must not provide only one legacy variant ID"
        )
    validate_variant_references(parameters, catalog)
    validate_step_matches_comparison(action, parameters, comparison)
    warnings.warn(
        (
            f"action {action!r} uses deprecated legacy variant IDs; "
            "validated execution will use the catalog-resolved comparison instead"
        ),
        DeprecationWarning,
        stacklevel=3,
    )


def validate_step_matches_comparison(
    action: str, parameters: dict[str, Any], comparison: ComparisonResult
) -> None:
    expected = {comparison.left_variant.variant_id, comparison.right_variant.variant_id}
    present = {
        str(value)
        for key, value in parameters.items()
        if key in {"left_variant_id", "right_variant_id"}
    }
    if present and present != expected:
        raise PlanValidationError(
            f"action {action!r} references variants {sorted(present)}, expected {sorted(expected)}"
        )


def canonicalize_action_parameters(
    action: str,
    parameters: dict[str, Any],
    comparison: ComparisonResult,
) -> dict[str, Any]:
    canonical = {
        key: value
        for key, value in parameters.items()
        if value is not None and key not in {"left_variant_id", "right_variant_id"}
    }
    canonical["comparison_ref"] = DEFAULT_COMPARISON_REF
    if action in {"select_variants", "set_side_by_side_view", "summarize_topology_differences"}:
        canonical["left_variant_id"] = comparison.left_variant.variant_id
        canonical["right_variant_id"] = comparison.right_variant.variant_id
    if action == "select_variants":
        canonical.setdefault("comparison_id", DEFAULT_COMPARISON_REF)
    if action == "set_side_by_side_view":
        canonical.setdefault(
            "title",
            (
                f"{comparison.case_id} "
                f"{comparison.differing_parameter} {comparison.left_value} vs {comparison.right_value}"
            ),
        )
    return canonical


def validate_export_path(export_path: str, context: ValidationContext) -> None:
    if is_absolute_path_string(export_path):
        raise PlanValidationError(f"export_path must be relative and approved, got {export_path!r}")
    normalized = Path(export_path)
    if ".." in normalized.parts:
        raise PlanValidationError(f"export_path must not traverse parent directories: {export_path!r}")
    if normalized.suffix.lower() != ".json":
        raise PlanValidationError("export_path must name a .json file")
    allowed = any(is_relative_to(normalized, root) for root in context.allowed_export_roots)
    if not allowed:
        roots = ", ".join(root.as_posix() for root in context.allowed_export_roots)
        raise PlanValidationError(f"export_path {export_path!r} is outside approved roots: {roots}")


def load_default_catalog(path: Path = Path("catalog.json")) -> Catalog:
    return load_catalog(path)


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True
