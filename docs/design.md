# Method: making truth a constraint on generation

## 1. Change the order of the problem

A conventional unlabeled self-play loop generates a problem, samples solutions, and constructs a reward from those solutions. When agreement supplies the label, the same model family participates in both proposing knowledge and deciding what counts as true. More samples can estimate that agreement more precisely without fixing a shared misconception.

My design changes the order:

1. Sample a typed target independently of model completions.
2. Ask a Proposer to construct a problem satisfying that target and a task contract.
3. Independently solve the proposed problem and compare its result with the target.
4. Give only verified questions to the Solver, keeping the target in the scorer.
5. Use objective correctness for Solver feedback and observed difficulty for Proposer feedback.

“Exogenous” describes the source of the target relative to the model's generated solutions. It does not mean an external human-labeled dataset, nor does it establish novelty over every form of answer-conditioned generation. The contribution presented here is the concrete supervision design, its interfaces, and the reasoning that motivated it.

## 2. The typed contract

Write the conceptual contract as

\[
C=(T,y^*,D,F),
\]

where \(T\) is the answer type, \(y^*\) the target value, \(D\) the mathematical domain and \(F\) the task family. The implementation also records identity, seed, schema/verifier versions, compatibility information and sampling metadata.

The sampler first chooses a type and then a value from its configured support. Integer and rational values can be controlled directly; rationals use canonical reduced representations with a positive denominator. A compatibility layer restricts which domains and root tasks can be paired with the target. A reduced Proposer view exposes the task-relevant fields rather than the entire internal record.

This is an interface between distribution design and learned generation. For example, I can prescribe the requested answer-type mix without relying on the Proposer's spontaneous preferences. **The accepted mix can still shift** when some contracts are harder to satisfy. Acceptance must therefore be measured by stratum; sampling control alone does not establish balance in the actual training data.

Inspect: [models](../src/exogenous_truth/models.py), [sampler](../src/exogenous_truth/sampler.py), [truth sampling](../src/exogenous_truth/truth_sampling.py), [compatibility](../src/exogenous_truth/compatibility.py), [Proposer view](../src/exogenous_truth/proposer_view.py).

## 3. Structured generation, then independent verification

The Proposer emits a structured mathematical problem: declarations, definitions, constraints and a task. The JSON transport is parsed into a typed representation. Static checks establish that symbols, types and operations are supported before an exact backend attempts to solve the problem.

For the implemented task slices, acceptance requires

\[
\operatorname{Check}(q,C)=\mathrm{valid}
\quad\land\quad
\operatorname{Solve}(q)\equiv_T y^*.
\]

The checker and solver have different jobs. A well-formed problem can have the wrong answer. An equation can also fail to have a unique solution, or require a capability outside the supported backend. Such cases are not promoted to accepted examples. An unknown verification result remains unknown.

The curated implementation includes exact arithmetic evaluation and single-variable affine equations over supported integer/rational targets. The broader schema can represent additional answer families; their presence in a type definition is not evidence that all corresponding problem families can be generated and verified.

A successful verification produces an internal artifact bound to the canonical problem and rendering semantics. The renderer then builds an English mathematical question and validates its round trip. This maintains the connection between the object that was solved and the question presented to the model.

Inspect: [pipeline](../src/exogenous_truth/problem_pipeline.py), [checker](../src/exogenous_truth/problem_checker.py), [exact solver](../src/exogenous_truth/formal_solver.py), [verifier](../src/exogenous_truth/problem_verifier.py), [renderer](../src/exogenous_truth/problem_renderer.py).

### Why sampling an answer is insufficient

Suppose the target is `3`. Conditioning the Proposer on `3` does not make `2x + 5 = 13` correct for that target. The verifier derives `4` and rejects it. This independent computation is the essential check. Conversely, the accepted question `2x + 5 = 11` is narrow and easy to verify; its usefulness for learning is a separate empirical question.

## 4. Keep supervision out of the Solver prompt

There are two distinct interfaces:

- The **scoring handoff** contains the verified question, answer type, ground truth and provenance hashes.
- The **Solver messages** contain a generic answering instruction and the rendered question only.

The handoff is not itself a prompt. `build_solver_messages` is the boundary that prevents ground-truth metadata from being serialized to the model. The actual question necessarily carries mathematical information sufficient to solve it; hiding the target means excluding the explicit answer and private contract fields, not removing every occurrence of its numeric value.

The demonstration prints these messages so that this distinction can be inspected directly. The verifier establishes correctness of the supported structured representation; it is not a claim that unrestricted natural-language questions can be checked the same way.

Inspect: [handoff](../src/exogenous_truth/solver_handoff.py), [Solver messages and scoring](../src/exogenous_truth/solver_rollouts.py).

## 5. Correctness and difficulty are separate signals

For a verified question, sample \(K\) Solver completions. Score each against the fixed target:

\[
r_i=\mathbb{1}[\operatorname{Answer}(s_i)\equiv_T y^*],
\qquad \hat p=\frac{1}{K}\sum_i r_i.
\]

The curated scorer uses **exactly four completions**. The model must return one boxed final answer. Missing, ambiguous or invalid final answers receive zero correctness and remain in the denominator. Operational inference failures belong in separate failure accounting rather than being silently removed from completed groups.

The Proposer's frontier signal is

\[
R_P=4\hat p(1-\hat p).
\]

It peaks at intermediate empirical success and is zero when all four completions succeed or all fail. This encourages questions near the current Solver's empirical frontier. With four samples it is a noisy estimate. It is a difficulty heuristic, **not a measurement of causal learning progress**.

Malformed or unverified proposals receive stage-specific validity penalties before Solver inference. These penalties teach interface compliance; they are distinct from the frontier reward for accepted tasks. A majority-answer field is retained as diagnostic metadata in the scorer but does not set the label or override the target.

An important remaining issue is task degeneracy: a valid question may reveal the answer too directly, repeat a template, or test an uninteresting shortcut. Correctness is necessary for this design, but it is not enough to establish task diversity or educational value.

## 6. Proposed alternating training

The training design separates updates so each phase has a clear counterpart:

1. Freeze Solver \(S_t\). Train Proposer \(P_t\) using verification outcomes and the Solver's frontier signal.
2. Use the updated \(P_{t+1}\) to generate a fresh, independently verified curriculum.
3. Freeze the Proposer. Train Solver \(S_t\) on that curriculum using objective answer rewards.
4. Evaluate held-out behavior and repeat with \(S_{t+1}\), re-estimating difficulty as the Solver changes.

This ordering matters: the curriculum should reflect the updated Proposer, and difficulty is relative to a particular Solver state. Historical integration work included orchestration interfaces, but this repository curates the CPU verification core rather than bundling the training stack. Full alternating GPU training and its benefits remain to be validated.

## 7. Insights that shaped the architecture

**An additional internal signal may share the original error.** Solution agreement, confidence and similarity can be useful diagnostics without providing an independent correctness reference. My failed similarity hypothesis motivated changing the source of supervision.

**Verification can be part of generation, not just final evaluation.** Rejecting a mismatched task before Solver rollouts prevents it from becoming an apparently useful training example. Whether this saves total compute depends on generation acceptance and verifier cost; it needs measurement.

**Narrow correctness can be a productive starting point.** Restricting the first backend to arithmetic and affine tasks makes the contract inspectable and runnable. Broader coverage requires additional verified semantics, not merely a longer prompt.

**Task distributions and model preferences need not be the same object.** Sampling a target first gives a separate control surface for the requested curriculum. The acceptance funnel then reveals where the learned generator fails to satisfy that specification.

**Difficulty and teaching value must remain distinct.** My earlier delayed learning-progress work made attribution problems concrete. The frontier reward here is deliberately described as a heuristic; later experiments must test whether it produces better held-out learning.

These insights define the next research questions in [the validation plan](next-experiments.md). The historical numerical evidence is collected separately in [evidence and limitations](evidence-and-limitations.md).
