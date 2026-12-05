from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from exogenous_truth.formal_solver import (
    BackendKind,
    BackendResult,
    BackendUnavailable,
    solve_checked_ast,
)
from exogenous_truth.models import IntegerTruth, RationalTruth, RationalValue
from exogenous_truth.problem_checker import CheckSuccess
from exogenous_truth.proposer_view import ProposerContractView


class ProblemVerificationCode(str, Enum):
    VERIFIED_EQUAL = "VERIFIED_EQUAL"
    VERIFIED_NOT_EQUAL = "VERIFIED_NOT_EQUAL"
    UNKNOWN = "UNKNOWN"


_VERIFIED_EQUAL_TOKEN = object()


@dataclass(frozen=True, init=False)
class VerifiedEqualArtifact:
    _check_success: CheckSuccess

    def __init__(
        self, success: CheckSuccess, *, _token: object | None = None
    ) -> None:
        if _token is not _VERIFIED_EQUAL_TOKEN:
            raise TypeError(
                "VerifiedEqualArtifact is issued only by verify_checked_problem"
            )
        object.__setattr__(self, "_check_success", success)

    @property
    def canonical_problem_hash(self) -> str:
        return self._check_success.canonical_problem_hash

    @property
    def render_semantic_hash(self) -> str:
        return self._check_success.render_semantic_hash


def _issue_verified_equal_artifact(success: CheckSuccess) -> VerifiedEqualArtifact:
    return VerifiedEqualArtifact(success, _token=_VERIFIED_EQUAL_TOKEN)


@dataclass(frozen=True)
class ProblemVerificationResult:
    code: ProblemVerificationCode
    backend_result: BackendResult | None
    derived_truth: IntegerTruth | RationalTruth | None
    detail: str | None = None
    verified_equal_artifact: VerifiedEqualArtifact | None = None

    def __post_init__(self) -> None:
        has_artifact = self.verified_equal_artifact is not None
        if (self.code is ProblemVerificationCode.VERIFIED_EQUAL) != has_artifact:
            raise ValueError(
                "only VERIFIED_EQUAL results carry a verified-equal artifact"
            )


def _truth_from_fraction(value: Fraction) -> IntegerTruth | RationalTruth:
    if value.denominator == 1:
        return IntegerTruth(value=value.numerator)
    return RationalTruth(
        value=RationalValue(
            numerator=value.numerator,
            denominator=value.denominator,
        )
    )


def verify_checked_problem(
    success: CheckSuccess, view: ProposerContractView
) -> ProblemVerificationResult:
    try:
        backend = solve_checked_ast(success._checked_ast)
    except BackendUnavailable as exc:
        return ProblemVerificationResult(
            ProblemVerificationCode.UNKNOWN,
            backend_result=None,
            derived_truth=None,
            detail=str(exc),
        )
    if backend.kind is not BackendKind.SINGLETON or backend.value is None:
        return ProblemVerificationResult(
            ProblemVerificationCode.VERIFIED_NOT_EQUAL,
            backend_result=backend,
            derived_truth=None,
        )
    derived = _truth_from_fraction(backend.value)
    code = (
        ProblemVerificationCode.VERIFIED_EQUAL
        if derived == view.ground_truth
        else ProblemVerificationCode.VERIFIED_NOT_EQUAL
    )
    return ProblemVerificationResult(
        code,
        backend_result=backend,
        derived_truth=derived,
        verified_equal_artifact=(
            _issue_verified_equal_artifact(success)
            if code is ProblemVerificationCode.VERIFIED_EQUAL
            else None
        ),
    )
