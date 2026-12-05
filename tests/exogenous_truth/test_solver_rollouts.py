import pytest

from exogenous_truth.models import AnswerType, IntegerTruth, VerificationCode
from exogenous_truth.solver_handoff import SolverHandoff
from exogenous_truth.solver_rollouts import (
    SOLVER_SYSTEM_MESSAGE,
    build_solver_messages,
    score_solver_group,
)


def _handoff() -> SolverHandoff:
    return SolverHandoff(
        handoff_version="exogenous_truth.solver_handoff.v1",
        contract_id="contract-three",
        truth_schema_version="exogenous_truth.phase1.v1",
        problem_dsl_version="exogenous_truth.problem.v1",
        typed_ast_version="exogenous_truth.typed_ast.v1",
        capability_profile_id=(
            "exogenous_truth.capability.evaluate_exact_arithmetic.v1"
        ),
        render_semantics_version="exogenous_truth.render_semantics.v1",
        renderer_version="exogenous_truth.renderer.en_math.v1",
        canonical_problem_hash="a" * 64,
        render_semantic_hash="b" * 64,
        answer_type=AnswerType.INTEGER,
        ground_truth=IntegerTruth(value=3),
        question_text="Evaluate the expression exactly:\n\\[\n1 + 2\n\\]",
    )


def test_solver_prompt_uses_only_the_handoff_question() -> None:
    handoff = _handoff()

    messages = build_solver_messages(handoff)

    assert messages == (
        {"role": "system", "content": SOLVER_SYSTEM_MESSAGE},
        {"role": "user", "content": handoff.question_text},
    )
    assert "ground_truth" not in str(messages)


@pytest.mark.parametrize(
    ("correct_count", "correctness_rate", "frontier_reward"),
    (
        (0, 0.0, 0.0),
        (1, 0.25, 0.75),
        (2, 0.5, 1.0),
        (3, 0.75, 0.75),
        (4, 1.0, 0.0),
    ),
)
def test_frontier_reward_has_five_objective_levels(
    correct_count: int,
    correctness_rate: float,
    frontier_reward: float,
) -> None:
    outputs = (r"Reasoning. \boxed{3}",) * correct_count + (
        r"Reasoning. \boxed{4}",
    ) * (4 - correct_count)

    group = score_solver_group(_handoff(), outputs)

    assert group.correctness_rate == correctness_rate
    assert group.proposer_frontier_reward == frontier_reward
    assert [record.correctness for record in group.rollouts] == (
        [1] * correct_count + [0] * (4 - correct_count)
    )
    assert group.solver_update_eligible is (0 < correct_count < 4)


def test_equivalent_answer_forms_receive_the_same_correctness() -> None:
    group = score_solver_group(
        _handoff(),
        (r"\boxed{3}", r"\boxed{6/2}", r"\boxed{3.0}", r"\boxed{4}"),
    )

    assert [record.correctness for record in group.rollouts] == [1, 1, 1, 0]
    assert group.correctness_rate == 0.75


def test_format_is_recorded_separately_with_zero_reward() -> None:
    group = score_solver_group(
        _handoff(),
        ("answer 3", r"\boxed{3}\boxed{3}", r"\boxed{x}", r"\boxed{3}"),
    )

    assert [record.correctness for record in group.rollouts] == [0, 0, 0, 1]
    assert [record.format_valid for record in group.rollouts] == [False, False, True, True]
    assert [record.format_reward for record in group.rollouts] == [0.0] * 4
    assert group.rollouts[0].verification.code is VerificationCode.FORMAT_MISSING_BOX
    assert group.rollouts[1].verification.code is VerificationCode.FORMAT_MULTIPLE_BOXES


def test_majority_answer_is_diagnostic_only() -> None:
    group = score_solver_group(
        _handoff(),
        (r"\boxed{4}", r"\boxed{4}", r"\boxed{4}", r"\boxed{3}"),
    )

    assert group.majority_answer == "4"
    assert group.correctness_rate == 0.25
    assert group.proposer_frontier_reward == 0.75


def test_solver_group_requires_exactly_four_rollouts() -> None:
    with pytest.raises(ValueError, match="exactly four"):
        score_solver_group(_handoff(), (r"\boxed{3}",))
