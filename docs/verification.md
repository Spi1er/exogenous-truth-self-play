# Local verification record

Verified on December 5, 2026, on macOS ARM64 with Python 3.10.20.

## Installation and checks

A fresh virtual environment was created and the README installation command completed successfully:

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python examples/walkthrough.py
python -m pip check
```

Installed versions: Pydantic 2.14.4, SymPy 1.14.0, pytest 8.4.2. **248 tests passed.** The same selected tests also passed with the existing source environment's Pydantic 2.13.4. No GPU or model service was used.

The walkthrough produced:

| Fixture | Outcome |
|---|---|
| `2x + 5 = 11`, target `3` | `VERIFIED_VALID`; rendered question reaches Solver message builder. |
| `2x + 5 = 13`, target `3` | `ANSWER_MISMATCH`; no Solver handoff. |
| Malformed JSON | `PARSE_FAILURE`; no Solver handoff. |
| Four constructed Solver answers | Correctness `[1, 1, 0, 0]`; `p = 0.5`; frontier reward `1.0`. |

The printed messages contain the question and generic instruction, not the handoff's ground-truth field. The fixed outputs validate the demonstration's mechanics, not model capability or a training gain.

## Provenance and documentation

All 44 copied implementation, test and configuration files match their recorded SHA-256 hashes. Local Markdown links were checked. The curated source, tests and configuration were scanned for private absolute paths and leftover Chinese text; none were found.

An independent review checked the narrative, selected historical figures, contribution attribution and implementation boundaries. The missing verification record was added and the method-diversity table was clarified to identify its strict-resolution comparison.

These checks cover the curated CPU package. They do not rerun the historical GPU experiments or validate the proposed alternating training benefits.
