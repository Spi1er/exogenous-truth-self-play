# Evidence and limitations

This page separates historical measurements from implementation checks and proposed training effects. Results below are transcribed from the internship handoff reports, not rerun in this portfolio. Source identifiers resolve in [REFERENCES.md](../REFERENCES.md); [evidence provenance](evidence-sources.json) records the archived report paths and hashes without requiring public access to the original private archive.

## Historical experiments

| Work | Conditions and observation | What the result supports |
|---|---|---|
| SQLM reproduction [E1] | Qwen2.5-3B-Instruct, four A800 GPUs, three-digit multiplication. Estimated exact-answer accuracy rose from 19.8% to 91.8% at step 45, then fell to about 1% by step 400. | A reproduction with a short-term gain and later collapse; no isolated causal explanation. |
| R-Zero reproduction [E2] | Qwen3-4B-Base, four A800 GPUs, first outer iteration. Math12K validation 44.6% → 64.0%. Of 4,000 generated problems, 3,942 were parsed and 1,806 became training rows. | A baseline reproduction gain and a measurable data funnel. This predates the exogenous-truth method. |
| Method-diversity analysis [E3] | 34 eligible questions with non-tied majority support in the specified 10–22 of 32 range. Under the strict-resolution rule, at retained sizes 25, 17 and 8, support-only vs diversity selection obtained 21/25 vs 22/25, 16/17 vs 15/17, and 8/8 vs 8/8 correct. | Small, conditional and inconsistent improvements; insufficient evidence for a robust replacement signal. |
| Gradient diagnostic [E4] | 400 questions × 24 rollouts; 221 questions had a correct candidate. For 111 majority-wrong questions with a correct candidate, CountSketch last-block gradient cosine averaged −0.460 (median −0.567). | Reward-induced directions can conflict in the selected subset. Not a whole-model causal intervention or proof of generalization. |
| Confidence/entropy analysis [E5] | On the 221-question conditional subset, the analyzed signal-based selection achieved 16.29% vs majority voting's 49.77%. A retained top-quarter set of 55 reached 92.73%. | Selection and abstention differ: higher retained-set accuracy can come with sharply reduced coverage. Not a validated deployment rule. |
| Delayed learning progress [E6] | Frozen bank of 5,999: 4,478 → 4,687 correct (74.65% → 78.13%, +3.48 pp); 452 wrong→right and 243 right→wrong. Nonzero LP credit on 278/2,048 proposal records; overall reward vs frontier Spearman ≈ 0.9984. | The loop can measure before/after changes; the combined signal remained dominated by the frontier component. No causal per-task credit claim. |
| Exogenous-truth paired generation audit [E7] | Qwen3-4B, fixed 128 contracts: one-shot 40/128 accepted (31.25%) vs zero-shot 1/128 (0.78%). | Prompting affects compliance with the verification pipeline. Acceptance is not downstream learning gain. |
| Stricter nondegenerate audit [E8] | Qwen3-8B, 64 contracts × two prompt arms: 0/128 accepted; 86 answer mismatches and 42 parse failures. | A concrete generation bottleneck under this protocol. This is not a controlled 4B-vs-8B model ranking. |

The generation audits used different protocols and constraints. They should not be pooled into a single acceptance rate or used to claim that a larger model performed worse under identical conditions.

## Implementation status

| Layer | Status in this repository |
|---|---|
| Typed target sampling and compatibility | Included historical source; schema supports more types than the question backend. |
| Structured parsing and static checks | Included; errors are categorized before Solver inference. |
| Exact mathematical checking | Included for arithmetic evaluation and single-variable affine tasks. |
| Verified-only English rendering | Included, with round-trip checks and problem binding. |
| Objective Solver scoring | Included; four completions, fixed target, explicit invalid-answer treatment. |
| Frontier reward | Included as `4p(1-p)`; no claim of causal teaching value. |
| CPU walkthrough | New December 2026 illustration using fixed fixtures. |
| GPU orchestration / full framework | Historical integration work exists in the source archive; intentionally not bundled here. |
| Sustained alternating-training improvement | Not established. Requires new experiments. |

## What remains uncertain

- **Acceptance and diversity:** strict checking may make useful tasks expensive to obtain. Repeated or trivial accepted tasks may provide weak learning value.
- **Verifier scope:** exactness applies to supported semantics. Broader natural-language reasoning is not covered by merely adding answer types.
- **Representation and rendering:** the typed problem and the presented question must remain semantically aligned; round-trip checks cover the implemented renderer, not arbitrary paraphrases.
- **Sampling:** controlled requested targets do not guarantee a balanced accepted curriculum or eliminate model biases.
- **Optimization:** correct rewards do not guarantee efficient learning, and four-sample difficulty estimates are noisy.
- **End-to-end evidence:** full multi-round GPU training was not completed in the recorded work. No superiority or benchmark improvement is attributed to this final method.

These are research questions with concrete tests in [next experiments](next-experiments.md), rather than reasons to conflate the prototype with an unimplemented idea. The verification path itself is inspectable and runnable today.
