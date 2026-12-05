from __future__ import annotations

import hashlib
import json
import random

from exogenous_truth.compatibility import (
    compatible_domains,
    compatible_root_tasks,
    truth_invariants,
)
from exogenous_truth.config import SamplerConfig
from exogenous_truth.models import (
    AnswerClass,
    AnswerType,
    DomainControl,
    ProblemContract,
    RootTask,
    TaskFamilyControl,
)
from exogenous_truth.truth_sampling import (
    RandomSource,
    _sample_weighted_value,
    sample_truth,
)


def sample_answer_class(
    config: SamplerConfig, rng: RandomSource
) -> AnswerClass:
    return _sample_weighted_value(
        (AnswerClass.EXACT_SCALAR, AnswerClass.EXACT_STRUCTURE),
        config.answer_class_weights,
        rng.random(),
    )


def sample_answer_type(
    answer_class: AnswerClass, config: SamplerConfig, rng: RandomSource
) -> AnswerType:
    if answer_class is AnswerClass.EXACT_SCALAR:
        values = (
            AnswerType.INTEGER,
            AnswerType.NONINTEGER_RATIONAL,
            AnswerType.QUADRATIC_SURD,
            AnswerType.RESTRICTED_EXACT_CONSTANT,
        )
        weights = config.exact_scalar_weights
    else:
        values = (
            AnswerType.ORDERED_TUPLE,
            AnswerType.FINITE_SET,
            AnswerType.INTERVAL_UNION,
        )
        weights = config.exact_structure_weights
    return _sample_weighted_value(values, weights, rng.random())


def _ordered_family_union(domains, truth) -> tuple[RootTask, ...]:
    available = {
        task
        for domain in domains
        for task in compatible_root_tasks(domain, truth)
    }
    return tuple(task for task in RootTask if task in available)


def _contract_id(payload: dict) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"etc1-{hashlib.sha256(encoded).hexdigest()[:24]}"


def sample_contract(config: SamplerConfig, seed: int) -> ProblemContract:
    rng = random.Random(seed)
    answer_class = sample_answer_class(config, rng)
    answer_type = sample_answer_type(answer_class, config, rng)
    ground_truth = sample_truth(answer_type, config, rng)
    invariants = truth_invariants(ground_truth)
    domains = compatible_domains(ground_truth)

    if config.domain_control is DomainControl.SAMPLED:
        domain = rng.choice(domains)
        families = compatible_root_tasks(domain, ground_truth)
    else:
        domain = None
        families = _ordered_family_union(domains, ground_truth)

    if config.task_family_control is TaskFamilyControl.SAMPLED:
        task_family = rng.choice(families)
    else:
        task_family = None

    sampler_metadata = {
        "sampler_version": "exogenous_truth.phase1.v1",
        "config": config.model_dump(mode="json"),
    }
    identity_payload = {
        "seed": seed,
        "answer_class": answer_class.value,
        "answer_type": answer_type.value,
        "ground_truth": ground_truth.model_dump(mode="json"),
        "truth_invariants": invariants,
        "domain": domain.value if domain is not None else None,
        "task_family": task_family.value if task_family is not None else None,
        "domain_control": config.domain_control.value,
        "task_family_control": config.task_family_control.value,
        "compatible_domains": [item.value for item in domains],
        "compatible_task_families": [item.value for item in families],
        "verifier_id": "typed-exact-v1",
        "sampler_metadata": sampler_metadata,
    }
    return ProblemContract(
        contract_id=_contract_id(identity_payload),
        seed=seed,
        answer_class=answer_class,
        answer_type=answer_type,
        ground_truth=ground_truth,
        truth_invariants=invariants,
        domain=domain,
        task_family=task_family,
        domain_control=config.domain_control,
        task_family_control=config.task_family_control,
        compatible_domains=domains,
        compatible_task_families=families,
        verifier_id="typed-exact-v1",
        sampler_metadata=sampler_metadata,
    )
