"""Narrow Jupyter AI/Ollama adapter for DeepCytoCave plan proposals."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from exporters.deepcytocave.catalog import Catalog, deterministic_json
from exporters.deepcytocave.planner import (
    ActionRegistry,
    Plan,
    PlanValidationError,
    ValidatedPlan,
    ValidationContext,
    build_planner_prompt,
    validate_plan,
)


DEEPCYTOCAVE_MODEL_ENV_VAR = "DEEPCYTOCAVE_MODEL"
DEEPCYTOCAVE_MODEL_TIMEOUT_ENV_VAR = "DEEPCYTOCAVE_MODEL_TIMEOUT_SECONDS"
DEEPCYTOCAVE_MODEL_CONTEXT_LENGTH_ENV_VAR = "DEEPCYTOCAVE_MODEL_CONTEXT_LENGTH"
OLLAMA_HOST_ENV_VAR = "OLLAMA_HOST"
DEFAULT_DEEPCYTOCAVE_MODEL = "ollama:deepseek-r1:8b"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 60.0
DEFAULT_OLLAMA_CONTEXT_LENGTH = 8192
MIN_OLLAMA_CONTEXT_LENGTH = 1024
MAX_OLLAMA_CONTEXT_LENGTH = 131072
OPTIONAL_OLLAMA_SMOKE_TIMEOUT_SECONDS = 300.0
OLLAMA_KEEP_ALIVE = "10m"

OLLAMA_DIAGNOSTIC_KEYS = (
    "total_duration",
    "load_duration",
    "prompt_eval_count",
    "prompt_eval_duration",
    "eval_count",
    "eval_duration",
    "done_reason",
)


class JupyterAIAdapterError(Exception):
    """Base class for proposal-generation adapter errors."""


class ModelInvocationError(JupyterAIAdapterError):
    """Raised when the configured model provider cannot return text."""


class EmptyModelResponseError(JupyterAIAdapterError):
    """Raised when the model returns no meaningful text."""


class MalformedModelResponseError(JupyterAIAdapterError):
    """Raised when the response envelope is not raw JSON or a single JSON fence."""


class InvalidPlanJSONError(JupyterAIAdapterError):
    """Raised when the normalized model response is not valid JSON."""


class InvalidPlanSchemaError(JupyterAIAdapterError):
    """Raised when valid JSON does not satisfy the existing Plan schema."""


class UnregisteredActionError(JupyterAIAdapterError):
    """Raised when existing planner validation rejects an unknown action."""


class PlanProposalValidationError(JupyterAIAdapterError):
    """Raised when existing planner validation rejects a parsed Plan."""


class LocalModelEndpointError(JupyterAIAdapterError):
    """Raised when a model endpoint is outside the allowed local URL policy."""


class PlannerModelProvider(Protocol):
    """Minimal model-provider interface used by the adapter."""

    model_name: str

    def generate(self, prompt: str) -> str:
        """Return raw model text for a prompt."""


@dataclass(frozen=True)
class PlannerProposal:
    """Typed model proposal plus the existing planner validation result."""

    plan: Plan
    validation: ValidatedPlan
    raw_response_digest: str
    model_name: str


@dataclass(frozen=True)
class OllamaGenerationDiagnostics:
    """Non-sensitive Ollama timing/token metadata from a completed generation."""

    total_duration: int | None = None
    load_duration: int | None = None
    prompt_eval_count: int | None = None
    prompt_eval_duration: int | None = None
    eval_count: int | None = None
    eval_duration: int | None = None
    done_reason: str | None = None
    context_length: int | None = None

    def as_dict(self) -> dict[str, int | str]:
        return {key: value for key, value in self.__dict__.items() if value is not None}


class FakePlannerModelProvider:
    """Deterministic provider for tests and offline notebook examples."""

    def __init__(self, response: str = "", *, error: Exception | None = None, model_name: str = "fake") -> None:
        self.response = response
        self.error = error
        self.model_name = model_name
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return self.response


class OllamaPlannerModelProvider:
    """Localhost-only Ollama provider compatible with a Jupyter AI Ollama setup."""

    def __init__(
        self,
        *,
        model_name: str | None = None,
        host: str | None = None,
        timeout_seconds: float | None = None,
        context_length: int | None = None,
    ) -> None:
        self.model_name = model_name or os.environ.get(DEEPCYTOCAVE_MODEL_ENV_VAR, DEFAULT_DEEPCYTOCAVE_MODEL)
        self.host = validate_local_model_host(host or os.environ.get(OLLAMA_HOST_ENV_VAR, DEFAULT_OLLAMA_HOST))
        self.timeout_seconds = resolve_model_timeout_seconds(timeout_seconds, DEFAULT_OLLAMA_TIMEOUT_SECONDS)
        self.context_length = resolve_model_context_length(context_length)
        self.last_diagnostics: OllamaGenerationDiagnostics | None = None
        self._opener = urllib.request.build_opener(_NoCrossHostRedirectHandler(self.host))

    def generate(self, prompt: str) -> str:
        payload = {
            "model": ollama_model_name(self.model_name),
            "prompt": prompt,
            "stream": False,
            "format": plan_model_json_schema(),
            "think": False,
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "options": {"temperature": 0, "num_ctx": self.context_length},
        }
        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload, sort_keys=True).encode("utf-8"),
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout_seconds) as response:
                status = int(response.status)
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise ModelInvocationError(
                f"Ollama returned HTTP {exc.code} {self._generation_context()}: {extract_provider_error(body)}"
            ) from exc
        except urllib.error.URLError as exc:
            if is_timeout_exception(exc):
                raise ModelInvocationError(self._timeout_error_message()) from exc
            raise ModelInvocationError(f"Ollama request failed {self._generation_context()}: {exc}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise ModelInvocationError(self._timeout_error_message()) from exc

        if status < 200 or status >= 300:
            raise ModelInvocationError(f"Ollama returned HTTP {status} {self._generation_context()}")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ModelInvocationError(f"Ollama returned invalid JSON {self._generation_context()}") from exc
        if not isinstance(parsed, dict):
            raise ModelInvocationError(f"Ollama returned non-object JSON {self._generation_context()}")
        if "error" in parsed:
            raise ModelInvocationError(
                f"Ollama returned an error {self._generation_context()}: {str(parsed['error'])[:300]}"
            )
        self.last_diagnostics = parse_ollama_diagnostics(parsed, context_length=self.context_length)
        response_text = parsed.get("response")
        if not isinstance(response_text, str):
            raise ModelInvocationError(
                f"Ollama response is missing text field 'response' {self._generation_context()}"
            )
        return response_text

    def _timeout_error_message(self) -> str:
        return (
            "Ollama timed out while awaiting model generation "
            f"for model {ollama_model_name(self.model_name)!r} "
            f"after {format_timeout_seconds(self.timeout_seconds)} seconds "
            f"at host {self.host} with num_ctx {self.context_length}"
        )

    def _generation_context(self) -> str:
        return (
            "while awaiting model generation "
            f"for model {ollama_model_name(self.model_name)!r} "
            f"at host {self.host} "
            f"with timeout {format_timeout_seconds(self.timeout_seconds)} seconds "
            f"and num_ctx {self.context_length}"
        )


class JupyterAIPlannerAdapter:
    """Build prompts and turn model text into typed DeepCytoCave Plan proposals."""

    def __init__(
        self,
        *,
        provider: PlannerModelProvider | None = None,
        model_name: str | None = None,
        log_dir: Path | None = None,
    ) -> None:
        self.provider = provider or OllamaPlannerModelProvider(model_name=model_name)
        self.model_name = model_name or self.provider.model_name
        self.log_dir = log_dir
        if log_dir is not None:
            validate_optional_log_dir(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)

    def build_prompt(
        self,
        user_request: str,
        catalog_context: dict[str, Any],
        session_state: dict[str, Any] | None = None,
    ) -> str:
        return build_planner_prompt(user_request, catalog_context, session_state or {})

    def generate_raw(self, prompt: str) -> str:
        try:
            return self.provider.generate(prompt)
        except JupyterAIAdapterError:
            raise
        except Exception as exc:
            raise ModelInvocationError("model provider invocation failed") from exc

    def generate_plan(
        self,
        user_request: str,
        catalog_context: dict[str, Any],
        session_state: dict[str, Any] | None = None,
    ) -> Plan:
        prompt = self.build_prompt(user_request, catalog_context, session_state)
        raw_response = self.generate_raw(prompt)
        normalized = normalize_model_response(raw_response)
        plan = parse_plan_model_json(normalized)
        self._write_metadata(raw_response, parse_status="parsed", validation_status=None)
        return plan

    def generate_proposal(
        self,
        user_request: str,
        *,
        catalog: Catalog,
        catalog_context: dict[str, Any],
        session_state: dict[str, Any] | None = None,
        registry: ActionRegistry | None = None,
        context: ValidationContext | None = None,
    ) -> PlannerProposal:
        prompt = self.build_prompt(user_request, catalog_context, session_state)
        raw_response = self.generate_raw(prompt)
        normalized = normalize_model_response(raw_response)
        plan = parse_plan_model_json(normalized)
        try:
            validation = validate_plan(plan, catalog, registry=registry, context=context)
        except PlanValidationError as exc:
            self._write_metadata(raw_response, parse_status="parsed", validation_status="failed")
            message = str(exc)
            if "unregistered action" in message:
                raise UnregisteredActionError(message) from exc
            raise PlanProposalValidationError(message) from exc
        proposal = PlannerProposal(
            plan=plan,
            validation=validation,
            raw_response_digest=response_digest(raw_response),
            model_name=self.model_name,
        )
        self._write_metadata(raw_response, parse_status="parsed", validation_status="validated")
        return proposal

    def _write_metadata(
        self,
        raw_response: str,
        *,
        parse_status: str,
        validation_status: str | None,
    ) -> None:
        if self.log_dir is None:
            return
        record = {
            "model_name": self.model_name,
            "parse_status": parse_status,
            "raw_response_digest": response_digest(raw_response),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "validation_status": validation_status,
        }
        path = self.log_dir / "jupyter_ai_adapter_log.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")


def normalize_model_response(raw_response: str) -> str:
    if raw_response == "":
        raise EmptyModelResponseError("model response was empty")
    stripped = raw_response.strip()
    if not stripped:
        raise EmptyModelResponseError("model response was whitespace only")

    if stripped.startswith("```") or "```" in stripped:
        if stripped.count("```") != 2:
            raise MalformedModelResponseError("model response must contain exactly one fenced JSON block")
        match = re.fullmatch(r"```[ \t]*json[ \t]*\r?\n(?P<body>.*?)(?:\r?\n)?```", stripped, re.DOTALL)
        if match is None:
            raise MalformedModelResponseError("fenced model response must be a single JSON code block")
        body = match.group("body").strip()
        if not body:
            raise EmptyModelResponseError("fenced JSON block was empty")
        return _ensure_json_object_text(body)

    return _ensure_json_object_text(stripped)


def _ensure_json_object_text(text: str) -> str:
    if not (text.startswith("{") and text.endswith("}")):
        raise MalformedModelResponseError("model response must be a raw JSON object")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidPlanJSONError(f"model response was not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise MalformedModelResponseError("model response JSON must be an object")
    return deterministic_json(parsed)


def parse_plan_model_json(plan_json: str) -> Plan:
    try:
        if hasattr(Plan, "model_validate_json"):
            return Plan.model_validate_json(plan_json)
        return Plan.parse_raw(plan_json)
    except Exception as exc:
        raise InvalidPlanSchemaError("model JSON does not satisfy the Plan schema") from exc


def response_digest(raw_response: str) -> str:
    return hashlib.sha256(raw_response.encode("utf-8")).hexdigest()


def resolve_model_timeout_seconds(timeout_seconds: float | None, default_seconds: float) -> float:
    if timeout_seconds is not None:
        return validate_model_timeout_seconds(timeout_seconds, "timeout_seconds")
    raw = os.environ.get(DEEPCYTOCAVE_MODEL_TIMEOUT_ENV_VAR)
    if raw is None or raw.strip() == "":
        return validate_model_timeout_seconds(default_seconds, "default timeout_seconds")
    try:
        return validate_model_timeout_seconds(float(raw), DEEPCYTOCAVE_MODEL_TIMEOUT_ENV_VAR)
    except ValueError as exc:
        raise ValueError(f"{DEEPCYTOCAVE_MODEL_TIMEOUT_ENV_VAR} must be a positive number of seconds") from exc


def validate_model_timeout_seconds(timeout_seconds: float, source: str) -> float:
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError(f"{source} must be a positive number of seconds")
    return float(timeout_seconds)


def resolve_model_context_length(context_length: int | None) -> int:
    if context_length is not None:
        return validate_model_context_length(context_length, "context_length")
    raw = os.environ.get(DEEPCYTOCAVE_MODEL_CONTEXT_LENGTH_ENV_VAR)
    if raw is None:
        return DEFAULT_OLLAMA_CONTEXT_LENGTH
    try:
        return validate_model_context_length(parse_context_length(raw), DEEPCYTOCAVE_MODEL_CONTEXT_LENGTH_ENV_VAR)
    except ValueError as exc:
        raise ValueError(
            f"{DEEPCYTOCAVE_MODEL_CONTEXT_LENGTH_ENV_VAR} must be an integer from "
            f"{MIN_OLLAMA_CONTEXT_LENGTH} to {MAX_OLLAMA_CONTEXT_LENGTH}"
        ) from exc


def parse_context_length(raw: str) -> int:
    stripped = raw.strip()
    if not stripped or any(char not in "0123456789" for char in stripped):
        raise ValueError("context length must be an integer")
    return int(stripped)


def validate_model_context_length(context_length: int, source: str) -> int:
    if isinstance(context_length, bool) or not isinstance(context_length, int):
        raise ValueError(f"{source} must be an integer")
    if context_length < MIN_OLLAMA_CONTEXT_LENGTH or context_length > MAX_OLLAMA_CONTEXT_LENGTH:
        raise ValueError(
            f"{source} must be from {MIN_OLLAMA_CONTEXT_LENGTH} to {MAX_OLLAMA_CONTEXT_LENGTH}"
        )
    return context_length


def format_timeout_seconds(timeout_seconds: float) -> str:
    return str(int(timeout_seconds)) if timeout_seconds.is_integer() else str(timeout_seconds)


def plan_model_json_schema() -> dict[str, Any]:
    if hasattr(Plan, "model_json_schema"):
        return Plan.model_json_schema()
    return Plan.schema()


def parse_ollama_diagnostics(parsed: dict[str, Any], *, context_length: int) -> OllamaGenerationDiagnostics:
    diagnostics: dict[str, int | str] = {"context_length": context_length}
    for key in OLLAMA_DIAGNOSTIC_KEYS:
        value = parsed.get(key)
        if key == "done_reason":
            if isinstance(value, str):
                diagnostics[key] = value
        elif isinstance(value, int) and not isinstance(value, bool):
            diagnostics[key] = value
    return OllamaGenerationDiagnostics(**diagnostics)


def is_timeout_exception(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        return isinstance(reason, BaseException) and is_timeout_exception(reason)
    return False


def validate_local_model_host(host: str) -> str:
    parsed = urllib.parse.urlparse(host.rstrip("/"))
    if parsed.scheme not in {"http", "https"}:
        raise LocalModelEndpointError("model host must use http or https")
    if parsed.username or parsed.password:
        raise LocalModelEndpointError("model host must not embed credentials")
    if parsed.hostname not in {"localhost", "127.0.0.1"}:
        raise LocalModelEndpointError("model host must point to localhost or 127.0.0.1")
    if parsed.path not in {"", "/"} or parsed.params or parsed.query or parsed.fragment:
        raise LocalModelEndpointError("model host must not include path, query, or fragment")
    return urllib.parse.urlunparse((parsed.scheme, parsed.netloc, "", "", "", "")).rstrip("/")


def ollama_model_name(model_name: str) -> str:
    return model_name[len("ollama:") :] if model_name.startswith("ollama:") else model_name


def validate_optional_log_dir(log_dir: Path) -> None:
    if log_dir.is_absolute():
        raise ValueError("adapter log_dir must be relative")
    if ".." in log_dir.parts:
        raise ValueError("adapter log_dir must not traverse parent directories")
    allowed_roots = (Path("planner_runs"), Path("logs"), Path("demo"))
    if not any(is_relative_to(log_dir, root) for root in allowed_roots):
        roots = ", ".join(root.as_posix() for root in allowed_roots)
        raise ValueError(f"adapter log_dir must be under one of: {roots}")


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def extract_provider_error(body: str) -> str:
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return body[:300]
    if isinstance(parsed, dict):
        return str(parsed.get("error") or parsed.get("message") or "")[:300]
    return str(parsed)[:300]


class _NoCrossHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, host: str) -> None:
        super().__init__()
        parsed = urllib.parse.urlparse(host)
        self._allowed = (parsed.scheme, parsed.hostname, parsed.port)

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        parsed = urllib.parse.urlparse(newurl)
        target = (parsed.scheme, parsed.hostname, parsed.port)
        if target != self._allowed:
            raise ModelInvocationError(f"redirect to unapproved host rejected: {parsed.scheme}://{parsed.netloc}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)
