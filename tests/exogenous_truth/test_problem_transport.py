import json

import pytest

from exogenous_truth.problem_results import CheckFailure, CheckStage, TerminalCategory
from exogenous_truth.problem_transport import TransportPayload, parse_problem_output


@pytest.fixture
def candidate_dict():
    return {
        "dsl_version": "exogenous_truth.problem.v1",
        "domain": "arithmetic_prealgebra",
        "declarations": [],
        "definitions": [],
        "constraints": [],
        "task": {"kind": "evaluate", "target": {"kind": "integer_literal", "value": 2}},
    }


@pytest.fixture
def valid_evaluate_json(candidate_dict):
    return json.dumps(candidate_dict, separators=(",", ":"))


def test_accepts_only_raw_object_or_complete_json_fence(valid_evaluate_json):
    raw = parse_problem_output(valid_evaluate_json)
    fenced = parse_problem_output(f"```json\n{valid_evaluate_json}\n```")

    assert isinstance(raw, TransportPayload)
    assert isinstance(fenced, TransportPayload)
    assert raw.transport_wrapper == "raw_json"
    assert fenced.transport_wrapper == "json_fence"
    assert raw.json_payload == fenced.json_payload == valid_evaluate_json
    assert raw.raw_output == valid_evaluate_json


@pytest.mark.parametrize(
    ("raw", "code", "path"),
    [
        ('prefix {"dsl_version":1}', "transport.extra_content", "$"),
        ('{"x":1,"x":2}', "json.duplicate_key", "$"),
        ('{"x":NaN}', "json.non_finite", "$"),
        ('{"x":Infinity}', "json.non_finite", "$"),
        ('{"x":-Infinity}', "json.non_finite", "$"),
    ],
)
def test_zero_repair_failures_have_stable_primary_codes(raw, code, path):
    result = parse_problem_output(raw)

    assert isinstance(result, CheckFailure)
    assert result.terminal_category is TerminalCategory.PARSE_FAILURE
    assert result.stable_error_code == code
    assert result.json_path == path


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("", "transport.invalid_wrapper"),
        ("{bad", "json.invalid_syntax"),
    ],
)
def test_remaining_transport_and_json_codes_have_root_paths(raw, code):
    failure = parse_problem_output(raw)

    assert isinstance(failure, CheckFailure)
    assert failure.stable_error_code == code
    assert failure.json_path == "$"


def test_unknown_node_and_noncanonical_rational_are_parse_failures(candidate_dict):
    candidate_dict["task"]["target"] = {"kind": "power", "base": 2}
    unknown = parse_problem_output(json.dumps(candidate_dict))
    assert isinstance(unknown, CheckFailure)
    assert unknown.stable_error_code == "schema.unknown_kind"

    candidate_dict["task"]["target"] = {
        "kind": "rational_literal",
        "numerator": 2,
        "denominator": 4,
    }
    invalid = parse_problem_output(json.dumps(candidate_dict))
    assert isinstance(invalid, CheckFailure)
    assert invalid.stable_error_code == "schema.invalid_literal"
    assert invalid.json_path == "$.task.target"


def test_discriminator_error_is_the_only_literal_mismatch_mapped_to_unknown_kind(
    candidate_dict,
):
    candidate_dict["task"]["target"] = {"kind": "not_a_node"}
    unknown_kind = parse_problem_output(json.dumps(candidate_dict))
    assert isinstance(unknown_kind, CheckFailure)
    assert unknown_kind.stable_error_code == "schema.unknown_kind"
    assert unknown_kind.json_path == "$.task.target.kind"

    candidate_dict["task"]["target"] = {"kind": "integer_literal", "value": 2}
    candidate_dict["dsl_version"] = "not-the-dsl-version"
    invalid_literal = parse_problem_output(json.dumps(candidate_dict))
    assert isinstance(invalid_literal, CheckFailure)
    assert invalid_literal.stable_error_code == "schema.invalid_literal"
    assert invalid_literal.json_path == "$.dsl_version"


def test_missing_discriminator_is_a_missing_public_kind_field(candidate_dict):
    candidate_dict["task"]["target"] = {"value": 2}

    failure = parse_problem_output(json.dumps(candidate_dict))

    assert isinstance(failure, CheckFailure)
    assert failure.stable_error_code == "schema.missing_field"
    assert failure.json_path == "$.task.target.kind"


def test_schema_primary_error_uses_declaration_order_before_unknown_fields(
    candidate_dict,
):
    candidate_dict.pop("dsl_version")
    candidate_dict["aaa"] = 1

    failure = parse_problem_output(json.dumps(candidate_dict))

    assert isinstance(failure, CheckFailure)
    assert failure.stable_error_code == "schema.missing_field"
    assert failure.json_path == "$.dsl_version"


def test_schema_unknown_fields_are_name_sorted_after_declared_fields(candidate_dict):
    target = candidate_dict["task"]["target"]
    target["zzz"] = 1
    target["aaa"] = 2

    failure = parse_problem_output(json.dumps(candidate_dict))

    assert isinstance(failure, CheckFailure)
    assert failure.stable_error_code == "schema.unknown_field"
    assert failure.json_path == "$.task.target.aaa"


@pytest.mark.parametrize(
    ("mutate", "path"),
    [
        (
            lambda data: data["task"].update({"evaluate": 1}),
            "$.task.evaluate",
        ),
        (
            lambda data: data["task"].update(
                {
                    "target": {
                        "kind": "add",
                        "operands": [
                            {"kind": "integer_literal", "value": 1},
                            {"kind": "integer_literal", "value": 2},
                        ],
                        "add": 1,
                    }
                }
            ),
            "$.task.target.add",
        ),
        (
            lambda data: data["task"].update(
                {
                    "target": {
                        "kind": "div",
                        "numerator": {"kind": "integer_literal", "value": 1},
                        "denominator": {"kind": "integer_literal", "value": 2},
                        "div": 1,
                    }
                }
            ),
            "$.task.target.div",
        ),
        (
            lambda data: data["task"].update(
                {
                    "target": {
                        "kind": "add",
                        "operands": [
                            {
                                "kind": "div",
                                "numerator": {"kind": "integer_literal", "value": 1},
                                "denominator": {"kind": "integer_literal", "value": 2},
                                "div": 1,
                            },
                            {"kind": "integer_literal", "value": 2},
                            {"kind": "integer_literal", "value": 3},
                        ],
                    }
                }
            ),
            "$.task.target.operands[0].div",
        ),
        (
            lambda data: (
                data.update({"domain": "algebra"}),
                data.update(
                    {
                        "declarations": [
                            {
                                "name": "x",
                                "sort": "integer",
                                "base_domain": {"kind": "all", "all": 1},
                            }
                        ]
                    }
                ),
                data.update({"task": {"kind": "solve", "targets": ["x"]}}),
            ),
            "$.declarations[0].base_domain.all",
        ),
    ],
)
def test_union_branch_labels_do_not_duplicate_same_named_unknown_fields(
    candidate_dict, mutate, path
):
    mutate(candidate_dict)

    failure = parse_problem_output(json.dumps(candidate_dict))

    assert isinstance(failure, CheckFailure)
    assert failure.stable_error_code == "schema.unknown_field"
    assert failure.json_path == path


@pytest.mark.parametrize("branch", ["evaluate", "add"])
def test_declared_field_precedes_same_named_unknown_field_after_union_cleaning(
    candidate_dict, branch
):
    if branch == "evaluate":
        candidate_dict["task"] = {"kind": "evaluate", "evaluate": 1}
        expected_path = "$.task.target"
    else:
        candidate_dict["task"]["target"] = {"kind": "add", "add": 1}
        expected_path = "$.task.target.operands"

    failure = parse_problem_output(json.dumps(candidate_dict))

    assert isinstance(failure, CheckFailure)
    assert failure.stable_error_code == "schema.missing_field"
    assert failure.json_path == expected_path


def test_schema_array_errors_use_ascending_public_index(candidate_dict):
    candidate_dict["domain"] = "algebra"
    candidate_dict["declarations"] = [
        {"sort": "integer", "base_domain": {"kind": "all"}},
        {"name": "y", "sort": 3, "base_domain": {"kind": "all"}},
    ]
    candidate_dict["task"] = {"kind": "solve", "targets": ["x"]}

    failure = parse_problem_output(json.dumps(candidate_dict))

    assert isinstance(failure, CheckFailure)
    assert failure.stable_error_code == "schema.missing_field"
    assert failure.json_path == "$.declarations[0].name"


@pytest.mark.parametrize(
    ("mutate", "code", "path"),
    [
        (
            lambda value: value.pop("constraints"),
            "schema.missing_field",
            "$.constraints",
        ),
        (
            lambda value: value.update({"ground_truth": 2}),
            "schema.unknown_field",
            "$.ground_truth",
        ),
        (
            lambda value: value.update({"declarations": "none"}),
            "schema.type_mismatch",
            "$.declarations",
        ),
        (
            lambda value: value["task"].update(
                {"target": {"kind": "add", "operands": [{"kind": "integer_literal", "value": 1}]}}
            ),
            "schema.invalid_arity",
            "$.task.target.operands",
        ),
    ],
)
def test_schema_failures_are_stable(candidate_dict, mutate, code, path):
    mutate(candidate_dict)
    result = parse_problem_output(json.dumps(candidate_dict))

    assert isinstance(result, CheckFailure)
    assert result.stage is CheckStage.SCHEMA
    assert result.stable_error_code == code
    assert result.json_path == path


@pytest.mark.parametrize(
    "raw",
    [
        "```JSON\n{}\n```",
        "```json\n{}\n``` trailing",
        "```json\n{}\n```\n```json\n{}\n```",
        "[]",
        "",
    ],
)
def test_rejects_unconfirmed_transport_forms(raw):
    assert isinstance(parse_problem_output(raw), CheckFailure)
