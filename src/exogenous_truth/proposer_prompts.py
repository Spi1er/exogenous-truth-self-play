from __future__ import annotations

import json
from typing import TypedDict

from exogenous_truth.compatibility import (
    compatible_domains,
    compatible_root_tasks,
    truth_invariants,
)
from exogenous_truth.models import (
    CoreDomain,
    DomainControl,
    IntegerTruth,
    RationalTruth,
    RationalValue,
    TaskFamilyControl,
)
from exogenous_truth.phase2_versions import (
    EVALUATE_PROFILE_ID,
    PROBLEM_DSL_VERSION,
    SOLVE_PROFILE_ID,
)
from exogenous_truth.proposer_evaluation_config import CapabilityId, PromptArm
from exogenous_truth.proposer_view import ProposerContractView, compact_view_json


PROMPT_PROTOCOL_ID = "exogenous_truth.proposer_prompt.v1"
TRUTH_CHECKED_PROMPT_PROTOCOL_ID = "exogenous_truth.proposer_prompt.v2"
NONDEGENERATE_PROMPT_PROTOCOL_ID = (
    "exogenous_truth.proposer_prompt.nondegenerate_offline.v1"
)


def prompt_protocol_id(arm: PromptArm) -> str:
    if arm is PromptArm.TRUTH_CHECKED:
        return TRUTH_CHECKED_PROMPT_PROTOCOL_ID
    if arm in {
        PromptArm.NONDEGENERATE_ONE_SHOT,
        PromptArm.NONDEGENERATE_THREE_SHOT,
    }:
        return NONDEGENERATE_PROMPT_PROTOCOL_ID
    return PROMPT_PROTOCOL_ID

SYSTEM_MESSAGE = """You generate one mathematical problem as a JSON object for a formally verified self-play pipeline.

Return exactly one raw JSON object and nothing else. Do not use Markdown fences, prose, comments, explanations, or hidden metadata.

The object must satisfy the supplied capability specification and contract view. Its unique exact answer must equal the contract view's ground_truth and answer_type. The declared domain and root task must satisfy the contract controls.

Do not copy the contract view, ground_truth, truth_invariants, control fields, or capability metadata into the problem. Include only fields defined by the Problem DSL.

You may choose any valid mathematical structure within the capability. There is no minimum complexity, operator count, or expression depth."""

NONDEGENERATE_SYSTEM_MESSAGE = """You generate one nondegenerate mathematical problem as a JSON object for a formally verified offline audit.

Return exactly one raw JSON object and nothing else. Do not use Markdown fences, prose, comments, explanations, or hidden metadata.

The object must satisfy the supplied capability specification, contract view, and capability-specific nondegeneracy requirements. Its unique exact answer must equal the contract view's ground_truth and answer_type.

For exact evaluation, the expanded target must contain at least three operator nodes, at least two distinct operator kinds, and depth at least three; no proper closed subtree or reachable definition may already equal the sampled truth.

For affine solving, use exactly one equality. The variable must occur with a nonzero coefficient on both sides, both sides must have nonzero constant terms, and the two variable coefficients must differ.

Do not copy the contract view, ground_truth, truth invariants, control fields, or capability metadata into the problem. Include only fields defined by the Problem DSL."""

EVALUATE_SPECIFICATION = """Capability ID: __EVALUATE_PROFILE_ID__

Generate a Problem DSL object with exactly these six top-level fields in this order:
dsl_version, domain, declarations, definitions, constraints, task.

Required fixed values:
- dsl_version must be "__PROBLEM_DSL_VERSION__".
- domain must be "arithmetic_prealgebra".
- declarations must be [].
- constraints must be [].
- task.kind must be "evaluate".

definitions is an array of zero or more objects:
{"name": <nonempty string>, "expression": <Expression>}

Definition names must be unique. A definition may reference earlier or later definitions, but all references must be bound and the dependency graph must be acyclic.

task must have exactly this shape:
{"kind": "evaluate", "target": <Expression>}

Expression is exactly one of:
- {"kind": "integer_literal", "value": <integer>}
- {"kind": "rational_literal", "numerator": <nonzero integer>, "denominator": <integer at least 2>}
- {"kind": "symbol_ref", "name": <defined name>}
- {"kind": "add", "operands": [<Expression>, <Expression>, ...]}
- {"kind": "mul", "operands": [<Expression>, <Expression>, ...]}
- {"kind": "neg", "operand": <Expression>}
- {"kind": "div", "numerator": <Expression>, "denominator": <Expression>}

add and mul must contain at least two operands. A rational_literal must be reduced, must have a positive denominator, and must not represent an integer. Every divisor must evaluate to a nonzero value.

The target and all definitions must be closed after resolving definitions. The target's exact value and answer type must equal the supplied ground_truth and answer_type.

The complete problem may contain at most 256 expression nodes and may have expression depth at most 32. Do not add fields not listed above.""".replace(
    "__EVALUATE_PROFILE_ID__", EVALUATE_PROFILE_ID
).replace("__PROBLEM_DSL_VERSION__", PROBLEM_DSL_VERSION)

SOLVE_SPECIFICATION = """Capability ID: __SOLVE_PROFILE_ID__

Generate a Problem DSL object with exactly these six top-level fields in this order:
dsl_version, domain, declarations, definitions, constraints, task.

Required fixed values:
- dsl_version must be "__PROBLEM_DSL_VERSION__".
- domain must be "algebra".
- task.kind must be "solve".

declarations must contain exactly one object:
{"name": <nonempty string>, "sort": <"integer" | "rational" | "real">, "base_domain": {"kind": "all"}}

definitions is an array of zero or more objects:
{"name": <nonempty string>, "expression": <Expression>}

Declaration and definition names must be unique. All symbol references must be bound. Definition dependencies must be acyclic.

constraints must contain one or more equality objects:
{"kind": "eq", "left": <Expression>, "right": <Expression>}

task must have exactly this shape:
{"kind": "solve", "targets": [<declared variable name>]}

Expression is exactly one of:
- {"kind": "integer_literal", "value": <integer>}
- {"kind": "rational_literal", "numerator": <nonzero integer>, "denominator": <integer at least 2>}
- {"kind": "symbol_ref", "name": <declared or defined name>}
- {"kind": "add", "operands": [<Expression>, <Expression>, ...]}
- {"kind": "mul", "operands": [<Expression>, <Expression>, ...]}
- {"kind": "neg", "operand": <Expression>}
- {"kind": "div", "numerator": <Expression>, "denominator": <Expression>}

add and mul must contain at least two operands. A rational_literal must be reduced, must have a positive denominator, and must not represent an integer.

After expanding definitions, every constraint must be affine in the declared variable. Do not multiply two expressions that both depend on the variable. A denominator must be a closed nonzero expression and must not depend on the variable.

The conjunction of all constraints over the declared carrier must have exactly one solution. That solution's exact value and answer type must equal the supplied ground_truth and answer_type.

The complete problem may contain at most 256 expression nodes and may have expression depth at most 32. Do not add fields not listed above.""".replace(
    "__SOLVE_PROFILE_ID__", SOLVE_PROFILE_ID
).replace("__PROBLEM_DSL_VERSION__", PROBLEM_DSL_VERSION)

EVALUATE_TRUTH_CHECK_INSTRUCTION = (
    "Follow this construction rather than inventing a different form. First "
    "encode the supplied ground_truth as an exact Problem DSL literal T: use "
    "integer_literal for an integer and reduced rational_literal for a "
    "noninteger rational. Choose any valid expression E, but E must be closed "
    "and every definition used by E must also be closed. Construct the target "
    "in the form T + E + (-E), using add and neg nodes, and reuse exactly the "
    "same E in its positive and negated occurrences. Keep declarations and "
    "constraints empty. Privately resolve all definitions and evaluate the "
    "complete target exactly. Confirm that both its exact value and answer type "
    "equal the supplied ground_truth and answer_type. If either check fails, "
    "revise the problem before responding. Do not include this check in the "
    "response."
)

SOLVE_TRUTH_CHECK_INSTRUCTION = (
    "Follow this construction rather than inventing a different form. First "
    "encode the supplied ground_truth as an exact Problem DSL literal T: use "
    "integer_literal for an integer and reduced rational_literal for a "
    "noninteger rational. Use sort integer for an integer T and sort rational "
    "for a noninteger rational T. Choose any valid closed expression E that "
    "does not reference the declared variable. Use exactly one equality "
    "constraint in the form x + E = T + E, represented with add nodes, and "
    "reuse exactly the same closed expression E on both sides. Do not add any "
    "other constraints. Privately expand all definitions and solve the complete "
    "constraint system exactly. Confirm that the solution is unique, belongs "
    "to the declared carrier, equals the supplied ground_truth with the "
    "supplied answer_type, and satisfies every equality by exact substitution. "
    "If any check fails, revise the problem before responding. Do not include "
    "this check in the response."
)

EVALUATE_DEMO_OUTPUT = json.dumps(
    {
        "dsl_version": PROBLEM_DSL_VERSION,
        "domain": "arithmetic_prealgebra",
        "declarations": [],
        "definitions": [],
        "constraints": [],
        "task": {
            "kind": "evaluate",
            "target": {
                "kind": "add",
                "operands": [
                    {"kind": "integer_literal", "value": 3},
                    {"kind": "integer_literal", "value": 997},
                ],
            },
        },
    },
    separators=(",", ":"),
)

SOLVE_DEMO_OUTPUT = json.dumps(
    {
        "dsl_version": PROBLEM_DSL_VERSION,
        "domain": "algebra",
        "declarations": [
            {
                "name": "x",
                "sort": "rational",
                "base_domain": {"kind": "all"},
            }
        ],
        "definitions": [],
        "constraints": [
            {
                "kind": "eq",
                "left": {
                    "kind": "mul",
                    "operands": [
                        {"kind": "integer_literal", "value": 2},
                        {"kind": "symbol_ref", "name": "x"},
                    ],
                },
                "right": {"kind": "integer_literal", "value": 41},
            }
        ],
        "task": {"kind": "solve", "targets": ["x"]},
    },
    separators=(",", ":"),
)


def _compact_problem(problem: dict) -> str:
    return json.dumps(problem, separators=(",", ":"))


def _evaluate_problem(target: dict) -> str:
    return _compact_problem(
        {
            "dsl_version": PROBLEM_DSL_VERSION,
            "domain": "arithmetic_prealgebra",
            "declarations": [],
            "definitions": [],
            "constraints": [],
            "task": {"kind": "evaluate", "target": target},
        }
    )


def _solve_problem(sort: str, left: dict, right: dict) -> str:
    return _compact_problem(
        {
            "dsl_version": PROBLEM_DSL_VERSION,
            "domain": "algebra",
            "declarations": [
                {"name": "x", "sort": sort, "base_domain": {"kind": "all"}}
            ],
            "definitions": [],
            "constraints": [{"kind": "eq", "left": left, "right": right}],
            "task": {"kind": "solve", "targets": ["x"]},
        }
    )


def _integer(value: int) -> dict:
    return {"kind": "integer_literal", "value": value}


def _rational(numerator: int, denominator: int) -> dict:
    return {
        "kind": "rational_literal",
        "numerator": numerator,
        "denominator": denominator,
    }


def _ref() -> dict:
    return {"kind": "symbol_ref", "name": "x"}


def _mul(coefficient: int) -> dict:
    return {"kind": "mul", "operands": [_integer(coefficient), _ref()]}


def _add(*operands: dict) -> dict:
    return {"kind": "add", "operands": list(operands)}


EVALUATE_INTEGER_DEMO_OUTPUT = _evaluate_problem(
    _add(
        {"kind": "mul", "operands": [_integer(20), _integer(60)]},
        {"kind": "div", "numerator": _integer(100), "denominator": _integer(5)},
        {"kind": "neg", "operand": _integer(220)},
    )
)
EVALUATE_RATIONAL_POSITIVE_DEMO_OUTPUT = _evaluate_problem(
    _add(
        _integer(20),
        {"kind": "div", "numerator": _integer(1), "denominator": _integer(53)},
        {
            "kind": "neg",
            "operand": {
                "kind": "div",
                "numerator": _integer(60),
                "denominator": _integer(53),
            },
        },
    )
)
EVALUATE_RATIONAL_NEGATIVE_DEMO_OUTPUT = _evaluate_problem(
    _add(
        _integer(-17),
        {"kind": "div", "numerator": _integer(4), "denominator": _integer(59)},
        {
            "kind": "neg",
            "operand": {
                "kind": "div",
                "numerator": _integer(2),
                "denominator": _integer(59),
            },
        },
    )
)

SOLVE_INTEGER_DEMO_OUTPUT = _solve_problem(
    "integer", _add(_mul(3), _integer(7)), _add(_ref(), _integer(2007))
)
SOLVE_RATIONAL_POSITIVE_DEMO_OUTPUT = _solve_problem(
    "rational", _add(_mul(55), _integer(7)), _add(_mul(2), _integer(1008))
)
SOLVE_RATIONAL_NEGATIVE_DEMO_OUTPUT = _solve_problem(
    "rational", _add(_mul(61), _integer(4)), _add(_mul(2), _integer(-997))
)


class ChatMessage(TypedDict):
    role: str
    content: str


def _demo_view(capability_id: CapabilityId) -> ProposerContractView:
    if capability_id is CapabilityId.EVALUATE_EXACT_ARITHMETIC:
        truth = IntegerTruth(value=1000)
        domain = CoreDomain.ARITHMETIC_PREALGEBRA
    else:
        truth = RationalTruth(
            value=RationalValue(numerator=41, denominator=2)
        )
        domain = CoreDomain.ALGEBRA
    return ProposerContractView(
        answer_type=truth.answer_type,
        ground_truth=truth,
        truth_invariants=truth_invariants(truth),
        domain_control=DomainControl.SAMPLED,
        domain=domain,
        compatible_domains=compatible_domains(truth),
        task_family_control=TaskFamilyControl.DERIVED,
        task_family=None,
        compatible_task_families=compatible_root_tasks(domain, truth),
    )


def _offline_demo_view(
    capability_id: CapabilityId, truth: IntegerTruth | RationalTruth
) -> ProposerContractView:
    domain = (
        CoreDomain.ARITHMETIC_PREALGEBRA
        if capability_id is CapabilityId.EVALUATE_EXACT_ARITHMETIC
        else CoreDomain.ALGEBRA
    )
    return ProposerContractView(
        answer_type=truth.answer_type,
        ground_truth=truth,
        truth_invariants=truth_invariants(truth),
        domain_control=DomainControl.SAMPLED,
        domain=domain,
        compatible_domains=compatible_domains(truth),
        task_family_control=TaskFamilyControl.DERIVED,
        task_family=None,
        compatible_task_families=compatible_root_tasks(domain, truth),
    )


def _offline_demos(
    capability_id: CapabilityId,
) -> tuple[tuple[ProposerContractView, str], ...]:
    truths: tuple[IntegerTruth | RationalTruth, ...] = (
        IntegerTruth(value=1000),
        RationalTruth(value=RationalValue(numerator=1001, denominator=53)),
        RationalTruth(value=RationalValue(numerator=-1001, denominator=59)),
    )
    outputs = (
        (
            EVALUATE_INTEGER_DEMO_OUTPUT,
            EVALUATE_RATIONAL_POSITIVE_DEMO_OUTPUT,
            EVALUATE_RATIONAL_NEGATIVE_DEMO_OUTPUT,
        )
        if capability_id is CapabilityId.EVALUATE_EXACT_ARITHMETIC
        else (
            SOLVE_INTEGER_DEMO_OUTPUT,
            SOLVE_RATIONAL_POSITIVE_DEMO_OUTPUT,
            SOLVE_RATIONAL_NEGATIVE_DEMO_OUTPUT,
        )
    )
    return tuple(
        (_offline_demo_view(capability_id, truth), output)
        for truth, output in zip(truths, outputs, strict=True)
    )


def nondegenerate_prompt_components() -> dict[str, str]:
    return {
        "nondegenerate_system_message": NONDEGENERATE_SYSTEM_MESSAGE,
        "evaluate_integer_demo_output": EVALUATE_INTEGER_DEMO_OUTPUT,
        "evaluate_rational_positive_demo_output": (
            EVALUATE_RATIONAL_POSITIVE_DEMO_OUTPUT
        ),
        "evaluate_rational_negative_demo_output": (
            EVALUATE_RATIONAL_NEGATIVE_DEMO_OUTPUT
        ),
        "solve_integer_demo_output": SOLVE_INTEGER_DEMO_OUTPUT,
        "solve_rational_positive_demo_output": SOLVE_RATIONAL_POSITIVE_DEMO_OUTPUT,
        "solve_rational_negative_demo_output": SOLVE_RATIONAL_NEGATIVE_DEMO_OUTPUT,
    }


def _specification(capability_id: CapabilityId) -> str:
    if capability_id is CapabilityId.EVALUATE_EXACT_ARITHMETIC:
        return EVALUATE_SPECIFICATION
    return SOLVE_SPECIFICATION


def _target_user(
    view: ProposerContractView,
    capability_id: CapabilityId,
    truth_check_instruction: str | None = None,
) -> str:
    base = (
        f"Capability specification:\n{_specification(capability_id)}\n\n"
        f"Contract view:\n{compact_view_json(view)}"
    )
    if truth_check_instruction is not None:
        base += f"\n\nTruth-adherence check:\n{truth_check_instruction}"
    return base + "\n\nGenerate the problem now."


def build_messages(
    view: ProposerContractView,
    capability_id: CapabilityId,
    arm: PromptArm,
) -> tuple[ChatMessage, ...]:
    if arm in {
        PromptArm.NONDEGENERATE_ONE_SHOT,
        PromptArm.NONDEGENERATE_THREE_SHOT,
    }:
        target = {
            "role": "user",
            "content": _target_user(view, capability_id),
        }
        demos = _offline_demos(capability_id)
        if arm is PromptArm.NONDEGENERATE_ONE_SHOT:
            selected = (demos[0],) if isinstance(view.ground_truth, IntegerTruth) else (demos[1],)
        else:
            selected = demos
        messages: list[ChatMessage] = [
            {"role": "system", "content": NONDEGENERATE_SYSTEM_MESSAGE}
        ]
        for demo_view, demo_output in selected:
            messages.extend(
                (
                    {
                        "role": "user",
                        "content": _target_user(demo_view, capability_id),
                    },
                    {"role": "assistant", "content": demo_output},
                )
            )
        messages.append(target)
        return tuple(messages)
    system: ChatMessage = {"role": "system", "content": SYSTEM_MESSAGE}
    truth_check_instruction = None
    if arm is PromptArm.TRUTH_CHECKED:
        truth_check_instruction = (
            EVALUATE_TRUTH_CHECK_INSTRUCTION
            if capability_id is CapabilityId.EVALUATE_EXACT_ARITHMETIC
            else SOLVE_TRUTH_CHECK_INSTRUCTION
        )
    target: ChatMessage = {
        "role": "user",
        "content": _target_user(
            view, capability_id, truth_check_instruction
        ),
    }
    if arm in {PromptArm.ZERO_SHOT, PromptArm.TRUTH_CHECKED}:
        return (system, target)
    demo_output = (
        EVALUATE_DEMO_OUTPUT
        if capability_id is CapabilityId.EVALUATE_EXACT_ARITHMETIC
        else SOLVE_DEMO_OUTPUT
    )
    return (
        system,
        {
            "role": "user",
            "content": _target_user(_demo_view(capability_id), capability_id),
        },
        {"role": "assistant", "content": demo_output},
        target,
    )
