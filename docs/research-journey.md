# Research journey: from agreement to independent truth

The final workflow grew out of attempts to answer two questions: **Are the generated problems useful? Are their rewards trustworthy?** I began with reproductions, then tested several ways to improve the signal. The work below explains my decisions; these were separate experiments, not one continuous controlled trial.

## 1. Reproduce the loop and inspect its behavior

**Hypothesis.** Self-generated problems and solution-based feedback could sustain improvement without a fixed external labeled training set.

**Work and observation.** I reproduced SQLM and R-Zero workflows with Qwen models, working across generation, rollouts, filtering, Solver updates and validation. The SQLM arithmetic run initially improved and later collapsed. My R-Zero first outer iteration improved Math12K validation accuracy from 44.6% to 64.0%, but its generated data and reward construction still needed inspection. Some questions had a correct candidate that was outvoted by an incorrect majority.

**Takeaway.** Successful execution and an early validation gain do not establish that the self-generated learning signal remains reliable. A collapse is an observation, not proof of a particular cause.

**Decision.** Audit the relation between candidate solutions, pseudo-labels and correctness instead of relying only on aggregate reward curves. Baseline results and conditions appear in [the evidence table](evidence-and-limitations.md).

## 2. Test whether solution diversity adds information

**Hypothesis.** Different reasoning paths arriving at the same answer might provide stronger evidence than repeated variants of one reasoning path. Solution similarity could therefore add information beyond answer counts.

**Observation.** The offline tests did not show the consistent separation of majority-vote errors I hoped for. In a small conditional method-diversity analysis, a diversity rule improved one fixed-coverage comparison, worsened another, and tied at the smallest retained set. That evidence did not support treating the signal as a dependable correction to the label.

**Takeaway.** An appealing mechanism needs a discriminating test. Diversity of expression or approach is not automatically independent evidence of mathematical correctness. A signal derived from the same model can retain correlated errors.

**Decision.** Stop treating solution similarity as an established remedy. This was the pivotal change in direction toward independently established targets.

## 3. Diagnose the consequences of a wrong reward

**Question.** When majority-vote supervision is wrong, does the induced update direction agree with the update suggested by a gold answer?

**Observation.** In a separate audit of 400 questions and 9,600 rollouts, I compared CountSketch approximations of last-block gradients under majority-vote and gold rewards. For 111 majority-wrong questions with a correct candidate, mean cosine similarity was approximately −0.46. Confidence and entropy analyses also showed that simple signal-based selection could fail to outperform the majority baseline, while aggressive filtering could trade coverage for accuracy.

**Takeaway.** The gradient result is evidence of conflicting learning signals in a specific subset. It does not prove why an entire training run collapsed, and **it is not the experiment that tested solution similarity**. Approximation, layer selection and conditioning matter.

**Decision.** Use such audits to locate failure modes. Do not turn an offline diagnostic into an unsupported claim of end-to-end training benefit.

## 4. Explore delayed learning-progress feedback

**Hypothesis.** A Proposer should be rewarded for helping the Solver learn, rather than only for producing questions that are currently difficult. A frozen reward bank and before/after Solver evaluations could make improvement observable.

**Work and observation.** I implemented delayed feedback and attribution plumbing around a Solver update. In one round, fixed-bank accuracy improved from 74.65% to 78.13%. Yet only 278 of 2,048 proposal records received nonzero learning-progress credit, and the combined reward was almost perfectly rank-correlated with the existing frontier term.

**Takeaway.** A global before/after gain does not identify which generated problems caused it. Sparse credit and a dominant older reward term can leave the new objective with little influence even when the pipeline runs correctly.

**Decision.** Keep learning value as a question requiring controlled evidence. For the final design, establish correctness first, then treat frontier difficulty as an explicit heuristic rather than claiming it measures teaching value.

## 5. Change the source of supervision

The preceding experiments changed the question I was asking. Instead of “Which combination of internal signals should I trust?”, I asked: **“Can generation be constrained so correctness is established independently before the Solver sees the question?”**

I independently designed a target-first workflow: sample a typed target, generate a structured problem around it, independently solve it, compare with the target, and pass only verified questions to the Solver. I implemented the contract, exact-checking and rendering interfaces for restricted mathematical tasks.

This moves uncertainty to a more inspectable place. The Proposer can fail to satisfy the contract, but failure is rejected and categorized rather than converted into a pseudo-label. Correctness does not depend on a majority of model outputs. Usefulness, diversity, acceptance cost and downstream learning remain empirical questions.

The resulting design is the central contribution of this repository. [Read the method](design.md) for its mechanics and [the next experiments](next-experiments.md) for how I would validate the remaining claims.
