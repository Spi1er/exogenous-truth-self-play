# Next experiments

The following is a proposed validation plan, not completed internship work. Its purpose is to test the final design's remaining claims in an order that makes failures interpretable.

## 1. Measure the generation bottleneck

Use a fixed, stratified set of supported contracts. Report parse failures, static failures, mismatches, unknowns and accepted problems separately. Compare prompting or supervised formatting changes with the same contracts and decoding budget. Measure generation tokens and wall time per accepted, nonduplicate task—not only acceptance percentage.

Inspect acceptance by answer type, target magnitude and task family. Compare the requested distribution with the accepted distribution. This tests whether the sampler's controllability survives the generation funnel.

## 2. Test usefulness beyond correctness

Audit accepted problems for direct answer exposure, repeated templates and shortcut solutions. Hold out structural templates as well as random seeds. Compare basic valid tasks with a nondegenerate curriculum under equal accepted-task budgets; also report compute-normalized results so low acceptance is not hidden.

A valid question can still be trivial. The decision criterion is whether the additional constraints improve held-out learning enough to justify their generation cost.

## 3. Run a minimal controlled Solver update

Freeze the base Solver and generate a fixed verified dataset before updating it. Compare no update, verified-task training, and an appropriate agreement-labeled baseline while keeping optimizer settings and budgets comparable. Evaluate on independent held-out questions rather than the training generator's own scores.

Track exact accuracy, answer formatting, length, reward–correctness disagreements and representative failure cases. Repeat seeds where feasible; report uncertainty. This is the first test of whether the final design improves learning rather than merely producing reliable labels.

## 4. Isolate the curriculum heuristic

Compare `4p(1-p)` selection with random verified tasks and simple difficulty strata. Use the same task pool where possible. Check whether extra Solver samples change the selected curriculum materially, since four-rollout estimates are coarse.

A gain over random verified tasks would support the frontier heuristic. Without it, reliable verification may still be useful while the particular curriculum objective is not.

## 5. Only then alternate Proposer and Solver updates

Run multiple outer iterations, regenerating the curriculum after each Proposer update. Track accepted-task cost, diversity, reward distributions and independent validation over time. Include a frozen-Proposer control to distinguish benefits of continued generation from benefits of learning the generator.

Only after these controls would I claim that the full self-play system sustains improvement. Broader mathematical backends should be added one at a time, with independent correctness checks and coverage measurements for each new family.
