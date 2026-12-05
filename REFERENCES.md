# References and source provenance

## Research baselines

- **SQLM / Self-Questioning Language Models** — original implementation: [lili-chen/self-questioning-lm](https://github.com/lili-chen/self-questioning-lm). Used as a reproduction baseline; framework not included here.
- **R-Zero** — original implementation: [Chengsong-Huang/R-Zero](https://github.com/Chengsong-Huang/R-Zero). The internship archive records upstream revision `5699329` and internship modifications separately. Framework not included here.
- **SymPy** — [symbolic mathematics library](https://www.sympy.org/), used by the selected mathematical implementation.
- **Pydantic** — [data validation library](https://docs.pydantic.dev/), used for typed contracts and schemas.

These are attribution links, not a claim that the new design reproduces or supersedes every method in this literature.

## Historical evidence index

Source files were reviewed in the private internship handoff. The narrative presents selected findings in English. Exact archive-relative paths and file hashes are recorded in [evidence-sources.json](docs/evidence-sources.json); the original reports and raw experiment artifacts are not distributed in this portfolio.

| ID | Source | Role |
|---|---|---|
| E1 | SQLM reproduction report | Initial gain and later collapse in arithmetic training. |
| E2 | R-Zero first-iteration analysis | Validation gain, generated data and filtering. |
| E3 | Conditional method-diversity report | Small-sample comparison of support and diversity selection. |
| E4 | Gradient direction report | Majority-vote versus gold-reward gradient diagnostics. |
| E5 | Entropy/gradient reliability report | Signal selection and retained-subset accuracy. |
| E6 | Learning-progress round-one analysis | Before/after bank evaluation and reward dominance. |
| E7 | Paired 128-contract summary | Zero-shot versus one-shot generation acceptance. |
| E8 | Nondegenerate 64-contract summary | Stricter generation audit and failure categories. |

## Design and implementation sources

The design account draws on my Chinese internship report, the detailed October 2026 design manuscript, and the implemented standalone Exogenous-Truth project. The manuscript supplies conceptual extensions; implementation claims are checked against code. Its filename and legal drafting format are not used to infer a filed or granted patent.

The standalone implementation was recorded at revision `a3ab1dd` in the handoff archive. Selected source, tests and test configuration are copied unchanged and identified by [source-manifest.json](docs/source-manifest.json). The English presentation and fixture walkthrough were prepared in December 2026. See [contributions](docs/contributions.md) for the boundary between original work, upstream reproduction and portfolio additions, and [NOTICE.md](NOTICE.md) for distribution status.
