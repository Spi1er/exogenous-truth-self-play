from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TypedDict

from exogenous_truth.answer_parsing import (
    AnswerParseError,
    MissingBoxError,
    MultipleBoxesError,
    extract_single_boxed,
)
from exogenous_truth.equivalence import verify_answer
from exogenous_truth.models import VerificationCode, VerificationResult
from exogenous_truth.solver_handoff import SolverHandoff


SOLVER_SYSTEM_MESSAGE = (
    "Solve the mathematical problem. You may reason in natural language, but "
    "finish with exactly one final answer in the form \\boxed{answer}."
)


class SolverChatMessage(TypedDict):
    role: str
    content: str


@dataclass(frozen=True)
class SolverRolloutRecord:
    rollout_index: int
    raw_output: str
    verification: VerificationResult
    correctness: int
    format_valid: bool
    format_reward: float


@dataclass(frozen=True)
class SolverRewardGroup:
    contract_id: str
    canonical_problem_hash: str
    render_semantic_hash: str
    rollouts: tuple[SolverRolloutRecord, ...]
    correctness_rate: float
    proposer_frontier_reward: float
    majority_answer: str | None
    solver_update_eligible: bool


def build_solver_messages(
    handoff: SolverHandoff,
) -> tuple[SolverChatMessage, SolverChatMessage]:
    return (
        {"role": "system", "content": SOLVER_SYSTEM_MESSAGE},
        {"role": "user", "content": handoff.question_text},
    )


def _boxed_answer(raw_output: str) -> str | None:
    try:
        return extract_single_boxed(raw_output)
    except (MissingBoxError, MultipleBoxesError, AnswerParseError):
        return None


def _majority_answer(boxed_answers: list[str]) -> str | None:
    if not boxed_answers:
        return None
    counts = Counter(boxed_answers)
    highest = max(counts.values())
    winners = [answer for answer, count in counts.items() if count == highest]
    return winners[0] if len(winners) == 1 else None


def score_solver_group(
    handoff: SolverHandoff,
    raw_outputs: tuple[str, ...],
) -> SolverRewardGroup:
    if len(raw_outputs) != 4:
        raise ValueError("a Solver reward group requires exactly four rollouts")

    rollouts = []
    boxed_answers = []
    for index, raw_output in enumerate(raw_outputs):
        boxed = _boxed_answer(raw_output)
        if boxed is not None:
            boxed_answers.append(boxed)
        verification = verify_answer(raw_output, handoff.ground_truth)
        rollouts.append(
            SolverRolloutRecord(
                rollout_index=index,
                raw_output=raw_output,
                verification=verification,
                correctness=int(verification.code is VerificationCode.VALID),
                format_valid=boxed is not None,
                format_reward=0.0,
            )
        )

    correctness_rate = sum(item.correctness for item in rollouts) / 4
    return SolverRewardGroup(
        contract_id=handoff.contract_id,
        canonical_problem_hash=handoff.canonical_problem_hash,
        render_semantic_hash=handoff.render_semantic_hash,
        rollouts=tuple(rollouts),
        correctness_rate=correctness_rate,
        proposer_frontier_reward=4 * correctness_rate * (1 - correctness_rate),
        majority_answer=_majority_answer(boxed_answers),
        solver_update_eligible=0 < correctness_rate < 1,
    )
