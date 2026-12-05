from __future__ import annotations

import re

from sympy import E, Interval, Union, exp, log, oo, pi, sqrt, sympify
from sympy.core.expr import Expr

from exogenous_truth.models import (
    FiniteSetTruth,
    IntervalUnionTruth,
    OrderedTupleTruth,
)


class AnswerParseError(ValueError):
    pass


class MissingBoxError(AnswerParseError):
    pass


class MultipleBoxesError(AnswerParseError):
    pass


class AnswerTypeMismatchError(AnswerParseError):
    pass


class NonFiniteAnswerError(AnswerParseError):
    pass


def _braced_payload(text: str, opening: int) -> tuple[str, int]:
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[opening + 1 : index], index + 1
    raise AnswerParseError("unclosed brace group")


def extract_single_boxed(raw_output: str) -> str:
    marker = r"\boxed{"
    boxes = []
    cursor = 0
    while True:
        start = raw_output.find(marker, cursor)
        if start < 0:
            break
        payload, cursor = _braced_payload(raw_output, start + len(marker) - 1)
        boxes.append(payload)
    if not boxes:
        raise MissingBoxError("solver output must contain one boxed answer")
    if len(boxes) != 1:
        raise MultipleBoxesError("solver output contains multiple boxed answers")
    return boxes[0].strip()


def _replace_braced_unary(text: str, command: str, function_name: str) -> str:
    while True:
        start = text.find(command + "{")
        if start < 0:
            return text
        opening = start + len(command)
        payload, end = _braced_payload(text, opening)
        replacement = f"{function_name}({_normalize_scalar_text(payload)})"
        text = text[:start] + replacement + text[end:]


def _replace_fractions(text: str) -> str:
    while True:
        start = text.find(r"\frac{")
        if start < 0:
            return text
        numerator, after_numerator = _braced_payload(text, start + len(r"\frac"))
        if after_numerator >= len(text) or text[after_numerator] != "{":
            raise AnswerParseError("fraction requires numerator and denominator groups")
        denominator, end = _braced_payload(text, after_numerator)
        replacement = (
            f"(({_normalize_scalar_text(numerator)})/"
            f"({_normalize_scalar_text(denominator)}))"
        )
        text = text[:start] + replacement + text[end:]


def _replace_braced_powers(text: str) -> str:
    while "^{" in text:
        start = text.find("^{")
        payload, end = _braced_payload(text, start + 1)
        text = text[:start] + f"^({_normalize_scalar_text(payload)})" + text[end:]
    return text


def _normalize_scalar_text(text: str) -> str:
    text = text.strip().replace(r"\left", "").replace(r"\right", "")
    text = text.replace(r"\cdot", "*").replace(r"\times", "*")
    text = _replace_fractions(text)
    text = _replace_braced_unary(text, r"\sqrt", "sqrt")
    text = _replace_braced_unary(text, "e^", "exp")
    text = _replace_braced_powers(text)
    text = text.replace(r"\pi", "pi")
    text = text.replace(r"\infty", "inf")
    text = text.replace(r"\log", "log").replace(r"\exp", "exp")
    return re.sub(r"\s+", "", text)


_ALLOWED_IDENTIFIERS = {"sqrt", "pi", "log", "exp"}


def parse_exact_scalar(text: str) -> Expr:
    normalized = _normalize_scalar_text(text)
    if re.search(r"(?<![A-Za-z])(inf|nan|oo|zoo)(?![A-Za-z])", normalized, re.I):
        raise NonFiniteAnswerError("scalar answer must be finite")
    if not normalized or not re.fullmatch(r"[0-9A-Za-z_.+\-*/^()]+", normalized):
        raise AnswerParseError("unsupported scalar syntax")
    identifiers = set(re.findall(r"[A-Za-z_]+", normalized))
    if not identifiers <= _ALLOWED_IDENTIFIERS:
        raise AnswerParseError("scalar answer contains a free or unsupported symbol")
    try:
        value = sympify(
            normalized.replace("^", "**"),
            locals={"sqrt": sqrt, "pi": pi, "log": log, "exp": exp, "E": E},
            rational=True,
        )
    except Exception as error:
        raise AnswerParseError("could not parse exact scalar") from error
    if not isinstance(value, Expr) or value.free_symbols:
        raise AnswerParseError("scalar answer is not a closed exact expression")
    if value.has(oo) or value.is_finite is False:
        raise NonFiniteAnswerError("scalar answer must be finite")
    if any(not call.args[0].is_Integer for call in value.atoms(exp)):
        raise AnswerParseError("exp argument must be an integer")
    return value


def _split_top_level(text: str, separator: str = ",") -> list[str]:
    parts = []
    start = 0
    stack = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for index, character in enumerate(text):
        if character in "([{":
            stack.append(character)
        elif character in ")]}":
            if not stack or stack[-1] != pairs[character]:
                raise AnswerParseError("unbalanced answer delimiters")
            stack.pop()
        elif character == separator and not stack:
            parts.append(text[start:index].strip())
            start = index + 1
    if stack:
        raise AnswerParseError("unbalanced answer delimiters")
    parts.append(text[start:].strip())
    if any(not part for part in parts):
        raise AnswerParseError("empty answer component")
    return parts


def _looks_like_set(text: str) -> bool:
    stripped = text.strip()
    return (
        stripped == r"\emptyset"
        or (stripped.startswith(r"\{") and stripped.endswith(r"\}"))
        or (stripped.startswith("{") and stripped.endswith("}"))
    )


def _parse_tuple(text: str) -> tuple[Expr, ...]:
    stripped = text.strip()
    if not (stripped.startswith("(") and stripped.endswith(")")):
        raise AnswerTypeMismatchError("tuple answer requires parentheses")
    return tuple(parse_exact_scalar(part) for part in _split_top_level(stripped[1:-1]))


def _parse_set(text: str) -> frozenset[Expr]:
    stripped = text.strip()
    if stripped == r"\emptyset":
        return frozenset()
    if stripped.startswith(r"\{") and stripped.endswith(r"\}"):
        payload = stripped[2:-2]
    elif stripped.startswith("{") and stripped.endswith("}"):
        payload = stripped[1:-1]
    else:
        raise AnswerTypeMismatchError("set answer requires braces")
    if not payload.strip():
        return frozenset()
    return frozenset(parse_exact_scalar(part) for part in _split_top_level(payload))


def _parse_interval_endpoint(text: str):
    normalized = _normalize_scalar_text(text)
    if normalized in {"-inf", "-infty"}:
        return -oo
    if normalized in {"inf", "+inf", "infty", "+infty"}:
        return oo
    return parse_exact_scalar(text)


def _parse_interval_component(text: str) -> Interval:
    stripped = text.strip()
    if len(stripped) < 5 or stripped[0] not in "([" or stripped[-1] not in ")]":
        raise AnswerTypeMismatchError("interval requires standard endpoint brackets")
    pieces = _split_top_level(stripped[1:-1])
    if len(pieces) != 2:
        raise AnswerParseError("interval requires two endpoints")
    lower = _parse_interval_endpoint(pieces[0])
    upper = _parse_interval_endpoint(pieces[1])
    if (lower in {-oo, oo} and stripped[0] != "(") or (
        upper in {-oo, oo} and stripped[-1] != ")"
    ):
        raise AnswerParseError("infinity endpoint must be open")
    try:
        return Interval(
            lower,
            upper,
            left_open=stripped[0] == "(",
            right_open=stripped[-1] == ")",
        )
    except Exception as error:
        raise AnswerParseError("invalid interval") from error


def _parse_interval_union(text: str):
    normalized = text.replace(r"\left", "").replace(r"\right", "")
    parts = re.split(r"\s*(?:\\cup|(?<![A-Za-z])U(?![A-Za-z]))\s*", normalized)
    if not parts or any(not part.strip() for part in parts):
        raise AnswerParseError("invalid interval union")
    try:
        return Union(*(_parse_interval_component(part) for part in parts))
    except AnswerParseError:
        raise
    except Exception as error:
        raise AnswerParseError("invalid interval union") from error


def parse_typed_answer(boxed: str, truth):
    if isinstance(truth, OrderedTupleTruth):
        return _parse_tuple(boxed)
    if isinstance(truth, FiniteSetTruth):
        return _parse_set(boxed)
    if isinstance(truth, IntervalUnionTruth):
        return _parse_interval_union(boxed)
    if _looks_like_set(boxed) or " U " in boxed or r"\cup" in boxed:
        raise AnswerTypeMismatchError("structural answer does not match scalar truth")
    return parse_exact_scalar(boxed)
