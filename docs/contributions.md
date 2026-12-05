# Contributions and code map

## My technical ownership

My central independent contribution is the exogenous-truth self-play design: target sampling, problem generation conditioned on that target, independent verification before Solver exposure, and separate correctness and difficulty feedback. I implemented the standalone interfaces and the first supported mathematical slices.

The earlier work supplied motivation and engineering experience: reproducing SQLM and R-Zero, inspecting generated data, testing solution-similarity hypotheses, conducting reward diagnostics, and implementing delayed learning-progress bookkeeping. I do not claim authorship of the upstream self-play frameworks or their original algorithms.

## What is curated here

| Component | Files | Purpose |
|---|---|---|
| Contract and distribution | `models.py`, `config.py`, `sampler.py`, `truth_sampling.py`, `compatibility.py` | Define and reproducibly sample targets with compatible task constraints. |
| Proposer interface | `proposer_view.py`, `proposer_prompts.py` | Supply task-relevant information and structured-output instructions. |
| Problem representation | `problem_dsl.py`, `problem_ast.py`, `problem_transport.py` | Parse a structured mathematical object. |
| Verification | `problem_checker.py`, `formal_solver.py`, `problem_verifier.py` | Check supported semantics, derive the answer and compare it to the target. |
| Rendering and handoff | `problem_renderer.py`, `solver_handoff.py`, `problem_pipeline.py` | Connect verified objects to English Solver questions and scoring records. |
| Answer scoring | `answer_parsing.py`, `equivalence.py`, `solver_rollouts.py` | Compare final answers with the target and estimate frontier difficulty. |

All listed modules live under [`src/exogenous_truth`](../src/exogenous_truth). Supporting modules provide versions, canonical representations and result types. The evaluation configuration and its fixed cohort are preserved because selected historical tests depend on them; the remote inference evaluation runner is not included.

The [source manifest](source-manifest.json) records a SHA-256 hash for every copied file. These files are unchanged selections from the standalone project archived at revision `a3ab1dd`. This preserves a distinction between historical implementation and portfolio editing; a later archive commit is not evidence that every component originated on that date.

## December 2026 portfolio additions

- The English README and research documents reorganize the story around the final contribution.
- [`examples/walkthrough.py`](../examples/walkthrough.py) adds a small deterministic demonstration using the existing APIs.
- Packaging and test selection make the CPU core independently inspectable.
- Source manifests record provenance; they do not grant publication rights.

The fixture completions are constructed for explanation. They are not generated model outputs, a new benchmark, or evidence that the alternating system has been trained.

## Upstream and excluded work

SQLM and R-Zero were reproduction baselines. Their full frameworks, model weights, checkpoints, laboratory infrastructure and training data are not vendored. SymPy supplies symbolic computation and Pydantic supplies data validation; this project does not claim to have built those systems.

The full historical archive also contains evaluation services, storage, external training adapters and orchestration. This repository intentionally selects the core verification path rather than pretending to be a complete training release. See [references](../REFERENCES.md) and [distribution status](../NOTICE.md).
