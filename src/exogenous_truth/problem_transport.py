from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError

from exogenous_truth.problem_dsl import ParsedProblemCandidate
from exogenous_truth.problem_results import (
    CheckFailure,
    CheckStage,
    TerminalCategory,
    effective_versions,
)


class _DuplicateKey(ValueError):
    pass


class _NonFinite(ValueError):
    pass


_JSON_FENCE = re.compile(
    r"\A\s*```json[ \t]*\r?\n(?P<payload>.*?)\r?\n```[ \t]*\s*\Z",
    re.DOTALL,
)


@dataclass(frozen=True)
class TransportPayload:
    raw_output: str
    transport_wrapper: Literal["raw_json", "json_fence"]
    json_payload: str
    candidate: ParsedProblemCandidate


def _failure(stage: CheckStage, code: str, path: str, reason: str) -> CheckFailure:
    return CheckFailure(
        terminal_category=TerminalCategory.PARSE_FAILURE,
        stage=stage,
        stable_error_code=code,
        json_path=path,
        reason=reason,
        observed_resource_usage=None,
        effective_versions=effective_versions(),
    )


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey(key)
        result[key] = value
    return result


def _reject_non_finite(value: str) -> None:
    raise _NonFinite(value)


def _json_path(location: tuple[object, ...]) -> str:
    path = "$"
    for item in location:
        if isinstance(item, int):
            path += f"[{item}]"
        else:
            path += f".{item}"
    return path


_TOP_LEVEL_FIELDS = (
    "dsl_version",
    "domain",
    "declarations",
    "definitions",
    "constraints",
    "task",
)
_KIND_FIELDS = {
    "integer_literal": ("kind", "value"),
    "rational_literal": ("kind", "numerator", "denominator"),
    "symbol_ref": ("kind", "name"),
    "add": ("kind", "operands"),
    "mul": ("kind", "operands"),
    "neg": ("kind", "operand"),
    "div": ("kind", "numerator", "denominator"),
    "all": ("kind",),
    "eq": ("kind", "left", "right"),
    "evaluate": ("kind", "target"),
    "solve": ("kind", "targets"),
}
_TASK_BRANCHES = frozenset(("evaluate", "solve"))
_EXPRESSION_BRANCHES = frozenset(
    ("integer_literal", "rational_literal", "symbol_ref", "add", "mul", "neg", "div")
)
_EXPRESSION_FIELDS = frozenset(
    ("expression", "left", "right", "target", "operand", "numerator", "denominator")
)


def _is_union_branch_label(
    location: tuple[object, ...], index: int, item: object
) -> bool:
    if not isinstance(item, str) or index == 0:
        return False
    previous = location[index - 1]
    if item in _TASK_BRANCHES and previous == "task":
        return True
    if item not in _EXPRESSION_BRANCHES:
        return False
    if previous in _EXPRESSION_FIELDS:
        return True
    return (
        isinstance(previous, int)
        and index >= 2
        and location[index - 2] == "operands"
    )


def _public_location(
    location: tuple[object, ...], error_type: str
) -> tuple[object, ...]:
    public: list[object] = []
    for index, item in enumerate(location):
        if _is_union_branch_label(location, index, item):
            continue
        public.append(item)
    if error_type in {"union_tag_invalid", "union_tag_not_found"}:
        public.append("kind")
    return tuple(public)


def _declared_fields(path: str, value: Any) -> tuple[str, ...]:
    if path == "$":
        return _TOP_LEVEL_FIELDS
    if isinstance(value, dict) and value.get("kind") in _KIND_FIELDS:
        return _KIND_FIELDS[value["kind"]]
    if re.fullmatch(r"\$\.declarations\[\d+\]", path):
        return ("name", "sort", "base_domain")
    if re.fullmatch(r"\$\.definitions\[\d+\]", path):
        return ("name", "expression")
    return ()


def _schema_sort_key(error: dict[str, Any], data: Any) -> tuple[tuple[int, int, str], ...]:
    location = _public_location(
        tuple(error.get("loc", ())), error["type"]
    )
    key: list[tuple[int, int, str]] = []
    current = data
    path = "$"
    for item in location:
        if isinstance(item, int):
            key.append((0, item, ""))
            path += f"[{item}]"
            if isinstance(current, (list, tuple)) and item < len(current):
                current = current[item]
            else:
                current = None
            continue
        declared = _declared_fields(path, current)
        if item in declared:
            key.append((0, declared.index(item), ""))
        else:
            key.append((1, 0, item))
        path += f".{item}"
        if isinstance(current, dict) and item in current:
            current = current[item]
        else:
            current = None
    return tuple(key)


def _schema_failure(error: dict[str, Any], data: Any) -> CheckFailure:
    error_type = error["type"]
    if error_type == "missing":
        code = "schema.missing_field"
    elif error_type == "extra_forbidden":
        code = "schema.unknown_field"
    elif error_type == "union_tag_invalid":
        code = "schema.unknown_kind"
    elif error_type == "union_tag_not_found":
        code = "schema.missing_field"
    elif error_type in {"too_short", "too_long"}:
        code = "schema.invalid_arity"
    elif error_type in {"literal_error", "value_error"}:
        code = "schema.invalid_literal"
    else:
        code = "schema.type_mismatch"
    public_location = _public_location(
        tuple(error.get("loc", ())), error_type
    )
    return _failure(
        CheckStage.SCHEMA,
        code,
        _json_path(public_location),
        error.get("msg", "invalid problem candidate"),
    )


def _validate_candidate(data: Any) -> ParsedProblemCandidate | CheckFailure:
    if not isinstance(data, dict):
        return _failure(
            CheckStage.SCHEMA,
            "schema.type_mismatch",
            "$",
            "top-level JSON value must be an object",
        )
    try:
        return ParsedProblemCandidate.model_validate(data)
    except ValidationError as exc:
        errors = sorted(exc.errors(), key=lambda item: _schema_sort_key(item, data))
        return _schema_failure(errors[0], data)


def parse_problem_output(raw_output: str) -> TransportPayload | CheckFailure:
    stripped = raw_output.strip()
    fence = _JSON_FENCE.fullmatch(raw_output)
    if fence is not None:
        wrapper: Literal["raw_json", "json_fence"] = "json_fence"
        payload = fence.group("payload")
    elif stripped.startswith("{"):
        wrapper = "raw_json"
        payload = stripped
    elif "{" in stripped or "```" in stripped:
        return _failure(
            CheckStage.TRANSPORT,
            "transport.extra_content",
            "$",
            "output contains content outside the allowed JSON wrapper",
        )
    else:
        return _failure(
            CheckStage.TRANSPORT,
            "transport.invalid_wrapper",
            "$",
            "output is neither a raw JSON object nor one complete json fence",
        )

    try:
        data = json.loads(
            payload,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_non_finite,
        )
    except _DuplicateKey as exc:
        return _failure(
            CheckStage.JSON,
            "json.duplicate_key",
            "$",
            f"duplicate JSON key: {exc}",
        )
    except _NonFinite as exc:
        return _failure(
            CheckStage.JSON,
            "json.non_finite",
            "$",
            f"non-finite JSON number: {exc}",
        )
    except json.JSONDecodeError as exc:
        return _failure(
            CheckStage.JSON,
            "json.invalid_syntax",
            "$",
            str(exc),
        )

    candidate = _validate_candidate(data)
    if isinstance(candidate, CheckFailure):
        return candidate
    return TransportPayload(
        raw_output=raw_output,
        transport_wrapper=wrapper,
        json_payload=payload,
        candidate=candidate,
    )
