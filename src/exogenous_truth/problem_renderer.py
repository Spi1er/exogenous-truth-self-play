from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from exogenous_truth.models import CoreDomain
from exogenous_truth.phase2_versions import RENDERER_VERSION
from exogenous_truth.problem_ast import (
    Add,
    CheckedTypedAST,
    Div,
    Eq,
    EvaluateTask,
    IntegerLiteral,
    Mul,
    Neg,
    NumericExpr,
    RationalLiteral,
    SolveTask,
    Sort,
    Symbol,
    SymbolRef,
    TypedDeclaration,
    TypedDefinition,
    numeric_lub,
)
from exogenous_truth.problem_canonical import (
    normalize_ast,
    normalize_render_ast,
    render_semantic_hash,
)
from exogenous_truth.problem_verifier import VerifiedEqualArtifact


Style = Literal["canonical_latex", "reordered_conditions", "multiline_constraints"]


@dataclass(frozen=True)
class RendererConfig:
    seed: int = 42
    language: Literal["en"] = "en"
    policy: Literal["deterministic_hash"] = "deterministic_hash"


@dataclass(frozen=True)
class RenderedProblem:
    renderer_version: str
    style: Style
    question_text: str
    renderer_seed: int
    source_problem_hash: str
    expected_render_semantic_hash: str


class RendererSystemError(RuntimeError):
    pass


_CARRIER_TEXT = {
    Sort.INTEGER: "integers (\\(\\mathbb{Z}\\))",
    Sort.RATIONAL: "rational numbers (\\(\\mathbb{Q}\\))",
    Sort.REAL: "real numbers (\\(\\mathbb{R}\\))",
}
_TEXT_CARRIER = {value: key for key, value in _CARRIER_TEXT.items()}


def _definition_name(index: int) -> str:
    if index == 0:
        return "a"
    if index == 1:
        return "b"
    if index == 2:
        return "c"
    return f"d_{index - 2}"


def _display_names(ast: CheckedTypedAST) -> dict[int, str]:
    names: dict[int, str] = {}
    if isinstance(ast.task, SolveTask):
        names[ast.task.targets[0]] = "x"
    for index, definition in enumerate(ast.definitions):
        names[definition.symbol.symbol_id] = _definition_name(index)
    return names


def _render_expr(expression: NumericExpr, names: dict[int, str]) -> str:
    if isinstance(expression, IntegerLiteral):
        return str(expression.value)
    if isinstance(expression, RationalLiteral):
        return f"\\frac{{{expression.value.numerator}}}{{{expression.value.denominator}}}"
    if isinstance(expression, SymbolRef):
        return names[expression.symbol_id]
    if isinstance(expression, Add):
        return "\\left(" + " + ".join(_render_expr(item, names) for item in expression.operands) + "\\right)"
    if isinstance(expression, Mul):
        return "\\left(" + " \\cdot ".join(_render_expr(item, names) for item in expression.operands) + "\\right)"
    if isinstance(expression, Neg):
        return f"\\left(-{_render_expr(expression.operand, names)}\\right)"
    if isinstance(expression, Div):
        return f"\\frac{{{_render_expr(expression.numerator, names)}}}{{{_render_expr(expression.denominator, names)}}}"
    raise TypeError(f"unhandled renderer node: {type(expression).__name__}")


def _definition_prelude(ast: CheckedTypedAST, names: dict[int, str]) -> str:
    if not ast.definitions:
        return ""
    parts = ["Use the following definitions:"]
    for definition in ast.definitions:
        parts.extend(
            [
                "\\[",
                f"{names[definition.symbol.symbol_id]} = {_render_expr(definition.expression, names)}",
                "\\]",
            ]
        )
    return "\n".join(parts) + "\n"


def _render_eq(constraint: Eq, names: dict[int, str]) -> str:
    return f"{_render_expr(constraint.left, names)} = {_render_expr(constraint.right, names)}"


def _legal_styles(ast: CheckedTypedAST) -> tuple[Style, ...]:
    if isinstance(ast.task, SolveTask) and len(ast.constraints) >= 2:
        return ("canonical_latex", "reordered_conditions", "multiline_constraints")
    return ("canonical_latex",)


def _select_style(problem_hash: str, seed: int, styles: tuple[Style, ...]) -> Style:
    payload = json.dumps(
        {"problem_hash": problem_hash, "seed": seed, "styles": list(styles)},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)
    return styles[value % len(styles)]


def _render_ast(ast: CheckedTypedAST, style: Style) -> str:
    ast = normalize_render_ast(ast)
    if style not in _legal_styles(ast):
        raise RendererSystemError("style is not legal for this problem")
    names = _display_names(ast)
    prelude = _definition_prelude(ast, names)
    if isinstance(ast.task, EvaluateTask):
        return (
            prelude
            + "Evaluate the following expression exactly:\n\\[\n"
            + _render_expr(ast.task.target, names)
            + "\n\\]"
        )
    if not isinstance(ast.task, SolveTask):
        raise TypeError(f"unhandled renderer task: {type(ast.task).__name__}")
    carrier = _CARRIER_TEXT[ast.declarations[0].symbol.sort]
    rendered_constraints = [_render_eq(item, names) for item in ast.constraints]
    if len(rendered_constraints) == 1:
        return (
            prelude
            + f"Over the {carrier}, solve the following equation for \\(x\\):\n\\[\n"
            + rendered_constraints[0]
            + "\n\\]"
        )
    sentence = (
        f"Over the {carrier}, solve the following system of equations for \\(x\\):"
    )
    if style == "reordered_conditions":
        rendered_constraints.reverse()
    if style in {"canonical_latex", "reordered_conditions"}:
        line = "\\qquad ".join(
            f"({index})\\quad {item}"
            for index, item in enumerate(rendered_constraints, start=1)
        )
        return f"{prelude}{sentence}\n\\[\n{line}\n\\]"
    rows = []
    for index, item in enumerate(rendered_constraints, start=1):
        suffix = " \\\\" if index < len(rendered_constraints) else ""
        rows.append(f"({index})\\quad & {item}{suffix}")
    return (
        f"{prelude}{sentence}\n\\[\n\\begin{{aligned}}\n"
        + "\n".join(rows)
        + "\n\\end{aligned}\n\\]"
    )


def render_verified_problem(
    artifact: VerifiedEqualArtifact, config: RendererConfig = RendererConfig()
) -> RenderedProblem:
    if not isinstance(artifact, VerifiedEqualArtifact):
        raise TypeError("render_verified_problem requires a verified-equal artifact")
    success = artifact._check_success
    styles = _legal_styles(success._checked_ast)
    style = _select_style(success.canonical_problem_hash, config.seed, styles)
    return RenderedProblem(
        renderer_version=RENDERER_VERSION,
        style=style,
        question_text=_render_ast(success._checked_ast, style),
        renderer_seed=config.seed,
        source_problem_hash=success.canonical_problem_hash,
        expected_render_semantic_hash=success.render_semantic_hash,
    )


def _extract_braced(text: str, start: int) -> tuple[str, int]:
    if start >= len(text) or text[start] != "{":
        raise RendererSystemError("expected braced expression")
    depth = 1
    index = start + 1
    while index < len(text) and depth:
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
        index += 1
    if depth:
        raise RendererSystemError("unterminated braced expression")
    return text[start + 1 : index - 1], index


class _ExpressionParser:
    def __init__(self, symbols: dict[str, Symbol]):
        self.symbols = symbols

    def parse_all(self, text: str) -> NumericExpr:
        expression, end = self._parse(text, 0)
        if end != len(text):
            raise RendererSystemError("extra expression content")
        return expression

    def _parse(self, text: str, start: int) -> tuple[NumericExpr, int]:
        if text.startswith("\\frac", start):
            numerator_text, after_numerator = _extract_braced(text, start + 5)
            denominator_text, end = _extract_braced(text, after_numerator)
            numerator = self.parse_all(numerator_text)
            denominator = self.parse_all(denominator_text)
            inferred = Sort.REAL if Sort.REAL in {numerator.inferred_sort, denominator.inferred_sort} else Sort.RATIONAL
            return Div(numerator, denominator, inferred), end
        if text.startswith("\\left(", start):
            position = start + 6
            if text.startswith("-", position):
                operand, negation_end = self._parse(text, position + 1)
                if text.startswith("\\right)", negation_end):
                    return Neg(operand, operand.inferred_sort), negation_end + 7
            first, position = self._parse(text, position)
            operands = [first]
            operator = None
            while not text.startswith("\\right)", position):
                if text.startswith(" + ", position):
                    current = "add"
                    position += 3
                elif text.startswith(" \\cdot ", position):
                    current = "mul"
                    position += len(" \\cdot ")
                else:
                    raise RendererSystemError("invalid parenthesized operator")
                if operator is not None and operator != current:
                    raise RendererSystemError("mixed operator framing")
                operator = current
                operand, position = self._parse(text, position)
                operands.append(operand)
            if operator is None or len(operands) < 2:
                raise RendererSystemError("invalid variadic expression")
            inferred = numeric_lub(*(item.inferred_sort for item in operands))
            node = Add(tuple(operands), inferred) if operator == "add" else Mul(tuple(operands), inferred)
            return node, position + 7
        integer = re.match(r"-?(?:0|[1-9][0-9]*)", text[start:])
        if integer:
            value = integer.group(0)
            return IntegerLiteral(int(value)), start + len(value)
        name = re.match(r"(?:x|a|b|c|d_[1-9][0-9]*)", text[start:])
        if name and name.group(0) in self.symbols:
            value = name.group(0)
            symbol = self.symbols[value]
            return SymbolRef(symbol.symbol_id, symbol.sort), start + len(value)
        raise RendererSystemError("invalid controlled expression")


def _extract_prelude(text: str) -> tuple[list[tuple[str, str]], str]:
    if not text.startswith("Use the following definitions:\n"):
        return [], text
    remaining = text[len("Use the following definitions:\n") :]
    definitions: list[tuple[str, str]] = []
    while remaining.startswith("\\[\n"):
        end = remaining.find("\n\\]\n")
        if end < 0:
            raise RendererSystemError("invalid definition block")
        line = remaining[3:end]
        if " = " not in line:
            raise RendererSystemError("invalid definition equation")
        name, expression = line.split(" = ", 1)
        definitions.append((name, expression))
        remaining = remaining[end + 4 :]
    if not definitions:
        raise RendererSystemError("definition header requires blocks")
    return definitions, remaining


def _build_definitions(
    raw: list[tuple[str, str]], symbols: dict[str, Symbol], start_id: int
) -> tuple[TypedDefinition, ...]:
    definitions = []
    for index, (name, expression_text) in enumerate(raw):
        if name != _definition_name(index):
            raise RendererSystemError("invalid definition display name")
        expression = _ExpressionParser(symbols).parse_all(expression_text)
        symbol = Symbol(start_id + index, "definition", expression.inferred_sort, name)
        symbols[name] = symbol
        definitions.append(TypedDefinition(symbol, expression))
    return tuple(definitions)


def _parse_eq(text: str, symbols: dict[str, Symbol]) -> Eq:
    if text.count(" = ") != 1:
        raise RendererSystemError("invalid equality")
    left_text, right_text = text.split(" = ")
    parser = _ExpressionParser(symbols)
    return Eq(parser.parse_all(left_text), parser.parse_all(right_text))


def inverse_parse_rendered_problem(question_text: str, style: str) -> CheckedTypedAST:
    if question_text.strip() != question_text or "\r" in question_text or question_text.endswith("\n"):
        raise RendererSystemError("visible text has forbidden surrounding whitespace")
    if style not in {"canonical_latex", "reordered_conditions", "multiline_constraints"}:
        raise RendererSystemError("unknown renderer style")
    raw_definitions, main = _extract_prelude(question_text)
    evaluate_prefix = "Evaluate the following expression exactly:\n\\[\n"
    if main.startswith(evaluate_prefix):
        if style != "canonical_latex" or not main.endswith("\n\\]"):
            raise RendererSystemError("invalid evaluate template")
        symbols: dict[str, Symbol] = {}
        definitions = _build_definitions(raw_definitions, symbols, 0)
        target_text = main[len(evaluate_prefix) : -3]
        ast = CheckedTypedAST(
            CoreDomain.ARITHMETIC_PREALGEBRA,
            (),
            definitions,
            (),
            EvaluateTask(_ExpressionParser(symbols).parse_all(target_text)),
        )
    else:
        carrier_sort = None
        remainder = None
        for carrier_text, sort in _TEXT_CARRIER.items():
            prefix = f"Over the {carrier_text}, "
            if main.startswith(prefix):
                carrier_sort = sort
                remainder = main[len(prefix) :]
                break
        if carrier_sort is None or remainder is None:
            raise RendererSystemError("invalid solve carrier")
        target_symbol = Symbol(0, "declaration", carrier_sort, "x")
        symbols = {"x": target_symbol}
        definitions = _build_definitions(raw_definitions, symbols, 1)
        single_prefix = "solve the following equation for \\(x\\):\n\\[\n"
        multi_prefix = (
            "solve the following system of equations for \\(x\\):\n\\[\n"
        )
        constraints: list[Eq]
        if remainder.startswith(single_prefix):
            if style != "canonical_latex" or not remainder.endswith("\n\\]"):
                raise RendererSystemError("invalid single-constraint template")
            constraints = [_parse_eq(remainder[len(single_prefix) : -3], symbols)]
        elif remainder.startswith(multi_prefix) and remainder.endswith("\n\\]"):
            body = remainder[len(multi_prefix) : -3]
            if style in {"canonical_latex", "reordered_conditions"}:
                items = body.split("\\qquad ")
                texts = []
                for index, item in enumerate(items, start=1):
                    prefix = f"({index})\\quad "
                    if not item.startswith(prefix):
                        raise RendererSystemError("invalid constraint numbering")
                    texts.append(item[len(prefix) :])
            else:
                aligned_prefix = "\\begin{aligned}\n"
                aligned_suffix = "\n\\end{aligned}"
                if not body.startswith(aligned_prefix) or not body.endswith(aligned_suffix):
                    raise RendererSystemError("invalid multiline framing")
                rows = body[len(aligned_prefix) : -len(aligned_suffix)].split("\n")
                texts = []
                for index, row in enumerate(rows, start=1):
                    prefix = f"({index})\\quad & "
                    suffix = " \\\\" if index < len(rows) else ""
                    if not row.startswith(prefix) or (suffix and not row.endswith(suffix)):
                        raise RendererSystemError("invalid multiline row")
                    content = row[len(prefix) :]
                    if suffix:
                        content = content[: -len(suffix)]
                    texts.append(content)
            if len(texts) < 2:
                raise RendererSystemError("multi-constraint template requires two constraints")
            constraints = [_parse_eq(item, symbols) for item in texts]
            if style == "reordered_conditions":
                constraints.reverse()
        else:
            raise RendererSystemError("invalid solve template")
        ast = CheckedTypedAST(
            CoreDomain.ALGEBRA,
            (TypedDeclaration(target_symbol, "all"),),
            definitions,
            tuple(constraints),
            SolveTask((0,)),
        )
    ast = normalize_ast(ast)
    if _render_ast(ast, style) != question_text:
        raise RendererSystemError("visible text is not the exact selected template")
    return ast


def validate_render_round_trip(
    rendered: RenderedProblem, source: VerifiedEqualArtifact
) -> bool:
    if not isinstance(source, VerifiedEqualArtifact):
        raise TypeError("round-trip validation requires a verified-equal artifact")
    rebuilt = inverse_parse_rendered_problem(rendered.question_text, rendered.style)
    actual = render_semantic_hash(rebuilt)
    if actual != source.render_semantic_hash or actual != rendered.expected_render_semantic_hash:
        raise RendererSystemError("renderer semantic round-trip mismatch")
    return True
