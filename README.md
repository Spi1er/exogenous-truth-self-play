# Exogenous-Truth Self-Play

**Generate the problem around an independently sampled answer. Verify it before learning from it.**

A research portfolio by **Peiyan Sun**, based on my summer 2026 internship at Guangming Laboratory. This repository presents my independently designed self-play workflow, a curated slice of its implementation, and the experiments that led me to change how supervision is established.

## The research question

Self-play can generate its own training problems, but it still needs a trustworthy answer to each problem. In my reproductions and audits, a model could produce a correct solution while an incorrect majority answer received the reward. Agreement was available; correctness was not established by agreement.

I first explored whether solution similarity could add information beyond answer agreement. The offline evidence did not provide the separation I expected. My eventual change was more fundamental: **establish a target independently of the model's solutions, and admit a generated problem only if an independent verifier solves it to that target.**

## The final design

```mermaid
flowchart LR
    A[Non-LLM sampler: typed target and task constraints] --> B[Proposer: structured problem]
    B --> C[Parse and type check]
    C --> D[Exact solve and compare with target]
    D -->|Mismatch or unsupported| R[Reject and record reason]
    D -->|Verified equal| E[Render question without target metadata]
    E --> F[Solver: independent attempts]
    A --> G[Objective answer scoring]
    F --> G
    G --> H[Difficulty feedback for Proposer]
    G --> I[Verified training data for Solver]
```

The target is a **constraint to satisfy**, not evidence that the generated question is correct. Independent solving is what closes that gap. The Solver sees the question; the scoring system retains the answer.

Three decisions anchor the design:

1. **Move supervision outside model agreement.** A wrong consensus cannot redefine the target.
2. **Separate correctness from curriculum value.** Verification establishes the answer. Solver success estimates difficulty; it does not prove a task will improve learning.
3. **Make the contract explicit.** Typed answers, structured problems, exact verification and controlled rendering make failures inspectable and task distributions configurable.

### A concrete example

| Step | Example |
|---|---|
| Sample target | Integer `3`, algebra, solve for one variable |
| Generate | `2x + 5 = 11` |
| Verify | Solve independently: `x = 3`; matches target |
| Present | Ask Solver to solve the equation, without the target field |
| Score | Compare each final answer with `3` |
| Estimate difficulty | Two correct of four attempts gives `p = 0.5`, frontier reward `4p(1-p) = 1` |

`2x + 5 = 13` is rejected for this same target before Solver inference. A malformed proposal is rejected even earlier. The example's Solver outputs are fixed fixtures, not experimental results.

## Run the CPU walkthrough

Python 3.10 or later; no GPU, model weights, API key or paid inference required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python examples/walkthrough.py
python -m pytest -q
```

The [walkthrough](examples/walkthrough.py) prints the actual Solver messages, accepted/rejected outcomes and reward calculation. Dependencies are Pydantic and SymPy; pytest is needed only for tests. See [verification](docs/verification.md) for the checked environment and results.

## What I contributed

I reproduced SQLM and R-Zero pipelines, investigated unreliable self-play supervision, tested alternative signals, and independently designed the target-first verification workflow. I implemented its structured contract and verification interfaces, including exact arithmetic and single-variable affine tasks. The selected source files here come unchanged from that standalone implementation; the walkthrough and English narrative were added for this portfolio in December 2026.

This is a **working verification prototype and a training design**. The full alternating training loop has not established an end-to-end capability gain. Earlier R-Zero validation gains belong to the baseline reproduction, not to this new method. The [contribution map](docs/contributions.md) identifies my work, upstream dependencies and exactly what is included.

## Read the research

- **[Method and insights](docs/design.md)** — contracts, verification, reward design, alternating updates and their implications.
- **[Research journey](docs/research-journey.md)** — hypotheses, failed attempts, observations and decisions.
- **[Evidence and limitations](docs/evidence-and-limitations.md)** — experimental conditions, results and what each supports.
- **[Next experiments](docs/next-experiments.md)** — how I would test the remaining claims.
- **[Sources and attribution](REFERENCES.md)** — research sources and implementation provenance.

The mathematical question-generation backend supports a narrower slice than the answer schema can represent. Exact arithmetic and affine equations are the demonstrated task families; broader types are extension interfaces, not a claim of unrestricted verification.

Local review edition. Distribution and licensing status are recorded in [NOTICE.md](NOTICE.md).
