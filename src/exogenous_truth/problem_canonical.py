from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Any

from exogenous_truth.phase2_versions import RENDER_SEMANTICS_VERSION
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
    SymbolRef,
)


def _compact_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _node_dict(node: NumericExpr) -> dict[str, Any]:
    if isinstance(node, IntegerLiteral):
        return {"kind": "integer_literal", "value": node.value, "inferred_sort": node.inferred_sort.value}
    if isinstance(node, RationalLiteral):
        return {
            "kind": "rational_literal",
            "numerator": node.value.numerator,
            "denominator": node.value.denominator,
            "inferred_sort": node.inferred_sort.value,
        }
    if isinstance(node, SymbolRef):
        return {"kind": "symbol_ref", "symbol_id": f"s{node.symbol_id}", "inferred_sort": node.inferred_sort.value}
    if isinstance(node, Add):
        return {"kind": "add", "operands": [_node_dict(item) for item in node.operands], "inferred_sort": node.inferred_sort.value}
    if isinstance(node, Mul):
        return {"kind": "mul", "operands": [_node_dict(item) for item in node.operands], "inferred_sort": node.inferred_sort.value}
    if isinstance(node, Neg):
        return {"kind": "neg", "operand": _node_dict(node.operand), "inferred_sort": node.inferred_sort.value}
    if isinstance(node, Div):
        return {
            "kind": "div",
            "numerator": _node_dict(node.numerator),
            "denominator": _node_dict(node.denominator),
            "inferred_sort": node.inferred_sort.value,
        }
    raise TypeError(f"unsupported typed node: {type(node).__name__}")


def _node_key(node: NumericExpr) -> bytes:
    return _compact_bytes(_node_dict(node))


def normalize_expr(node: NumericExpr) -> NumericExpr:
    if isinstance(node, Add):
        children: list[NumericExpr] = []
        for operand in node.operands:
            normalized = normalize_expr(operand)
            if isinstance(normalized, Add):
                children.extend(normalized.operands)
            else:
                children.append(normalized)
        return Add(tuple(sorted(children, key=_node_key)), node.inferred_sort)
    if isinstance(node, Mul):
        children = []
        for operand in node.operands:
            normalized = normalize_expr(operand)
            if isinstance(normalized, Mul):
                children.extend(normalized.operands)
            else:
                children.append(normalized)
        return Mul(tuple(sorted(children, key=_node_key)), node.inferred_sort)
    if isinstance(node, Neg):
        return Neg(normalize_expr(node.operand), node.inferred_sort)
    if isinstance(node, Div):
        return Div(normalize_expr(node.numerator), normalize_expr(node.denominator), node.inferred_sort)
    return node


def normalize_ast(ast: CheckedTypedAST) -> CheckedTypedAST:
    definitions = tuple(
        replace(item, expression=normalize_expr(item.expression)) for item in ast.definitions
    )
    constraints = tuple(
        sorted(
            (Eq(normalize_expr(item.left), normalize_expr(item.right)) for item in ast.constraints),
            key=lambda item: _compact_bytes(_eq_dict(item)),
        )
    )
    if isinstance(ast.task, EvaluateTask):
        task = EvaluateTask(normalize_expr(ast.task.target))
    else:
        task = ast.task
    return replace(ast, definitions=definitions, constraints=constraints, task=task)


def _expand_rational_aliases(node: NumericExpr) -> NumericExpr:
    if isinstance(node, RationalLiteral):
        return Div(
            IntegerLiteral(node.value.numerator),
            IntegerLiteral(node.value.denominator),
            node.inferred_sort,
        )
    if isinstance(node, Add):
        return Add(
            tuple(_expand_rational_aliases(item) for item in node.operands),
            node.inferred_sort,
        )
    if isinstance(node, Mul):
        return Mul(
            tuple(_expand_rational_aliases(item) for item in node.operands),
            node.inferred_sort,
        )
    if isinstance(node, Neg):
        return Neg(_expand_rational_aliases(node.operand), node.inferred_sort)
    if isinstance(node, Div):
        return Div(
            _expand_rational_aliases(node.numerator),
            _expand_rational_aliases(node.denominator),
            node.inferred_sort,
        )
    return node


def normalize_render_ast(ast: CheckedTypedAST) -> CheckedTypedAST:
    definitions = tuple(
        replace(item, expression=_expand_rational_aliases(item.expression))
        for item in ast.definitions
    )
    constraints = tuple(
        Eq(
            _expand_rational_aliases(item.left),
            _expand_rational_aliases(item.right),
        )
        for item in ast.constraints
    )
    task = (
        EvaluateTask(_expand_rational_aliases(ast.task.target))
        if isinstance(ast.task, EvaluateTask)
        else ast.task
    )
    return normalize_ast(
        replace(ast, definitions=definitions, constraints=constraints, task=task)
    )


def _eq_dict(node: Eq) -> dict[str, Any]:
    return {
        "kind": "eq",
        "left": _node_dict(node.left),
        "right": _node_dict(node.right),
        "inferred_sort": node.inferred_sort.value,
    }


def _ast_dict(ast: CheckedTypedAST) -> dict[str, Any]:
    normalized = normalize_ast(ast)
    declarations = [
        {
            "symbol_id": f"s{item.symbol.symbol_id}",
            "role": item.symbol.role,
            "sort": item.symbol.sort.value,
            "base_domain": {"kind": item.base_domain_kind},
        }
        for item in normalized.declarations
    ]
    definitions = [
        {
            "symbol_id": f"s{item.symbol.symbol_id}",
            "role": item.symbol.role,
            "sort": item.symbol.sort.value,
            "expression": _node_dict(item.expression),
        }
        for item in normalized.definitions
    ]
    if isinstance(normalized.task, EvaluateTask):
        task = {"kind": "evaluate", "target": _node_dict(normalized.task.target)}
    elif isinstance(normalized.task, SolveTask):
        task = {"kind": "solve", "targets": [f"s{item}" for item in normalized.task.targets]}
    else:
        raise TypeError(f"unsupported typed task: {type(normalized.task).__name__}")
    return {
        "typed_ast_version": normalized.typed_ast_version,
        "domain": normalized.domain.value,
        "declarations": declarations,
        "definitions": definitions,
        "constraints": [_eq_dict(item) for item in normalized.constraints],
        "task": task,
    }


def canonical_ast_json(ast: CheckedTypedAST) -> bytes:
    return _compact_bytes(_ast_dict(ast))


def canonical_problem_hash(ast: CheckedTypedAST) -> str:
    return hashlib.sha256(canonical_ast_json(ast)).hexdigest()


def _render_node_dict(node: NumericExpr) -> dict[str, Any]:
    node = normalize_expr(node)
    if isinstance(node, IntegerLiteral) and node.value < 0:
        node = Neg(IntegerLiteral(-node.value), node.inferred_sort)
    elif isinstance(node, RationalLiteral):
        node = Div(
            IntegerLiteral(node.value.numerator),
            IntegerLiteral(node.value.denominator),
            node.inferred_sort,
        )
    if isinstance(node, Add):
        return {"kind": "add", "operands": [_render_node_dict(item) for item in node.operands], "inferred_sort": node.inferred_sort.value}
    if isinstance(node, Mul):
        return {"kind": "mul", "operands": [_render_node_dict(item) for item in node.operands], "inferred_sort": node.inferred_sort.value}
    if isinstance(node, Neg):
        return {"kind": "neg", "operand": _render_node_dict(node.operand), "inferred_sort": node.inferred_sort.value}
    if isinstance(node, Div):
        return {
            "kind": "div",
            "numerator": _render_node_dict(node.numerator),
            "denominator": _render_node_dict(node.denominator),
            "inferred_sort": node.inferred_sort.value,
        }
    return _node_dict(node)


def _render_projection(ast: CheckedTypedAST) -> dict[str, Any]:
    normalized = normalize_render_ast(ast)
    base = _ast_dict(normalized)
    base["render_semantics_version"] = RENDER_SEMANTICS_VERSION
    base.pop("typed_ast_version")
    for definition, typed in zip(base["definitions"], normalized.definitions, strict=True):
        definition["expression"] = _render_node_dict(typed.expression)
    base["constraints"] = [
        {
            "kind": "eq",
            "left": _render_node_dict(item.left),
            "right": _render_node_dict(item.right),
            "inferred_sort": item.inferred_sort.value,
        }
        for item in normalized.constraints
    ]
    if isinstance(normalized.task, EvaluateTask):
        base["task"] = {"kind": "evaluate", "target": _render_node_dict(normalized.task.target)}
    return base


def render_semantic_json(ast: CheckedTypedAST) -> bytes:
    return _compact_bytes(_render_projection(ast))


def render_semantic_hash(ast: CheckedTypedAST) -> str:
    return hashlib.sha256(render_semantic_json(ast)).hexdigest()
