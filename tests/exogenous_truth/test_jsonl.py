import pytest

from exogenous_truth.config import SamplerConfig
from exogenous_truth.jsonl import read_contracts, write_contracts
from exogenous_truth.models import AnswerType, ProblemContract
from exogenous_truth.sampler import sample_contract


def forced_contract(answer_type: AnswerType, seed: int) -> ProblemContract:
    scalar_types = (
        AnswerType.INTEGER,
        AnswerType.NONINTEGER_RATIONAL,
        AnswerType.QUADRATIC_SURD,
        AnswerType.RESTRICTED_EXACT_CONSTANT,
    )
    structure_types = (
        AnswerType.ORDERED_TUPLE,
        AnswerType.FINITE_SET,
        AnswerType.INTERVAL_UNION,
    )
    if answer_type in scalar_types:
        class_weights = (1.0, 0.0)
        scalar_weights = tuple(
            1.0 if item is answer_type else 0.0 for item in scalar_types
        )
        structure_weights = (0.4, 0.4, 0.2)
    else:
        class_weights = (0.0, 1.0)
        scalar_weights = (0.35, 0.35, 0.20, 0.10)
        structure_weights = tuple(
            1.0 if item is answer_type else 0.0 for item in structure_types
        )
    return sample_contract(
        SamplerConfig(
            answer_class_weights=class_weights,
            exact_scalar_weights=scalar_weights,
            exact_structure_weights=structure_weights,
        ),
        seed=seed,
    )


def test_jsonl_round_trip_preserves_all_seven_union_subtypes(tmp_path):
    contracts = tuple(
        forced_contract(answer_type, seed=index + 1)
        for index, answer_type in enumerate(AnswerType)
    )
    path = tmp_path / "contracts.jsonl"

    write_contracts(path, contracts)
    restored = read_contracts(path)

    assert restored == contracts
    assert tuple(item.ground_truth.answer_type for item in restored) == tuple(
        AnswerType
    )


def test_jsonl_is_byte_deterministic_compact_utf8_with_trailing_newline(tmp_path):
    contracts = (forced_contract(AnswerType.INTEGER, seed=17),)
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"

    write_contracts(first, contracts)
    write_contracts(second, contracts)

    payload = first.read_bytes()
    assert payload == second.read_bytes()
    assert payload.startswith(b'{"schema_version":')
    assert payload.endswith(b"\n")
    assert b": " not in payload


def test_jsonl_invalid_or_blank_line_reports_one_based_line_number(tmp_path):
    valid = forced_contract(AnswerType.INTEGER, seed=3).model_dump_json()
    path = tmp_path / "invalid.jsonl"
    path.write_text(valid + "\n\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 2"):
        read_contracts(path)


def test_empty_jsonl_is_an_empty_batch(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_bytes(b"")

    assert read_contracts(path) == ()
