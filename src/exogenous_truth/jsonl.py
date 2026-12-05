from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from exogenous_truth.models import ProblemContract


def write_contracts(
    path: str | Path, contracts: Iterable[ProblemContract]
) -> None:
    destination = Path(path)
    with destination.open("wb") as stream:
        for contract in contracts:
            stream.write(contract.model_dump_json().encode("utf-8"))
            stream.write(b"\n")


def read_contracts(path: str | Path) -> tuple[ProblemContract, ...]:
    source = Path(path)
    contracts = []
    with source.open("r", encoding="utf-8", newline="") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise ValueError(f"invalid contract JSONL at line {line_number}: blank line")
            try:
                contracts.append(ProblemContract.model_validate_json(line))
            except Exception as error:
                raise ValueError(
                    f"invalid contract JSONL at line {line_number}: {error}"
                ) from error
    return tuple(contracts)
