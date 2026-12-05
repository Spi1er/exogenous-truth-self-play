"""December 2026 portfolio walkthrough; fixed examples, no model or training run."""
import json
from exogenous_truth.models import (
    AnswerClass, AnswerType, CoreDomain, DomainControl, IntegerTruth,
    ProblemContract, RootTask, TaskFamilyControl,
)
from exogenous_truth.problem_pipeline import process_proposal
from exogenous_truth.solver_rollouts import build_solver_messages, score_solver_group


def contract():
    return ProblemContract(
        contract_id="portfolio-affine-3", seed=0,
        answer_class=AnswerClass.EXACT_SCALAR, answer_type=AnswerType.INTEGER,
        ground_truth=IntegerTruth(value=3),
        truth_invariants={"answer_type": "integer", "sign": "positive"},
        domain=CoreDomain.ALGEBRA, task_family=None,
        domain_control=DomainControl.SAMPLED,
        task_family_control=TaskFamilyControl.DERIVED,
        compatible_domains=(CoreDomain.ALGEBRA,),
        compatible_task_families=(RootTask.SOLVE,),
        verifier_id="typed-exact-v1", sampler_metadata={},
    )


def proposal(rhs):
    def integer(n):
        return {"kind": "integer_literal", "value": n}
    return json.dumps({
        "dsl_version": "exogenous_truth.problem.v1", "domain": "algebra",
        "declarations": [{"name": "x", "sort": "rational", "base_domain": {"kind": "all"}}],
        "definitions": [],
        "constraints": [{"kind": "eq", "left": {"kind": "add", "operands": [
            {"kind": "mul", "operands": [integer(2), {"kind": "symbol_ref", "name": "x"}]},
            integer(5)]}, "right": integer(rhs)}],
        "task": {"kind": "solve", "targets": ["x"]},
    })


def run():
    print("FIXTURE DEMO — no LLM calls, no training, no benchmark measurement")
    c = contract()
    print("Target held by generator/scorer:", c.ground_truth.value)
    for label, raw in [("2x + 5 = 11", proposal(11)),
                       ("2x + 5 = 13", proposal(13)),
                       ("Malformed proposal", "{bad")]:
        result = process_proposal(c, raw)
        print(f"\n{label}: {result.terminal_category.value}")
        if result.solver_handoff is None:
            print("Rejected before Solver; validity reward:", result.validity_reward)
            continue
        print("Actual Solver messages (ground_truth is not serialized here):")
        print(json.dumps(build_solver_messages(result.solver_handoff), indent=2))
        group = score_solver_group(result.solver_handoff, (
            r"x = \boxed{3}", r"\boxed{3}", r"\boxed{4}", "No final answer"))
        print("Fixture correctness:", [r.correctness for r in group.rollouts])
        print("p =", group.correctness_rate,
              "; frontier reward 4p(1-p) =", group.proposer_frontier_reward)


if __name__ == "__main__":
    run()
