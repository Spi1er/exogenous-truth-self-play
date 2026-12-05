from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from exogenous_truth.models import DomainControl, TaskFamilyControl


class SamplerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    answer_class_weights: tuple[float, float] = (0.80, 0.20)
    exact_scalar_weights: tuple[float, float, float, float] = (
        0.35,
        0.35,
        0.20,
        0.10,
    )
    exact_structure_weights: tuple[float, float, float] = (0.40, 0.40, 0.20)
    domain_control: DomainControl = DomainControl.SAMPLED
    task_family_control: TaskFamilyControl = TaskFamilyControl.DERIVED

    set_empty_probability: float = Field(default=0.05, ge=0.0, le=1.0)
    set_nonempty_cardinalities: tuple[StrictInt, ...] = (1, 2, 3, 4)
    interval_component_counts: tuple[StrictInt, ...] = (1, 2)
    interval_outer_infinity_probability: float = Field(
        default=0.20, ge=0.0, le=1.0
    )
    interval_finite_endpoint_closed_probability: float = Field(
        default=0.50, ge=0.0, le=1.0
    )
    interval_finite_endpoint_type_weights: tuple[float, float, float] = (
        7 / 18,
        7 / 18,
        4 / 18,
    )

    integer_zero_probability: float = Field(default=0.02, ge=0.0, le=1.0)
    integer_magnitude_min: StrictInt = Field(default=1, ge=1)
    integer_magnitude_max: StrictInt = Field(default=999, ge=1)

    rational_denominator_min: StrictInt = Field(default=2, ge=2)
    rational_denominator_max: StrictInt = Field(default=50, ge=2)
    rational_abs_max: StrictInt = Field(default=20, ge=1)

    surd_coefficient_abs_max: StrictInt = Field(default=10, ge=1)
    surd_coefficient_denominator_max: StrictInt = Field(default=10, ge=1)
    surd_radicand_min: StrictInt = Field(default=2, ge=2)
    surd_radicand_max: StrictInt = Field(default=30, ge=2)

    restricted_constant_weights: tuple[float, float, float, float] = (
        0.50,
        0.20,
        0.20,
        0.10,
    )
    q_numerator_max: StrictInt = Field(default=10, ge=1)
    q_denominator_max: StrictInt = Field(default=10, ge=1)
    log_arguments: tuple[StrictInt, ...] = (2, 3, 5, 7, 11, 13)
    exp_exponents: tuple[StrictInt, ...] = (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)

    @model_validator(mode="after")
    def validate_ranges(self) -> "SamplerConfig":
        if self.integer_magnitude_min > self.integer_magnitude_max:
            raise ValueError("integer magnitude bounds must be ordered")
        if self.rational_denominator_min > self.rational_denominator_max:
            raise ValueError("rational denominator bounds must be ordered")
        if self.surd_radicand_min > self.surd_radicand_max:
            raise ValueError("surd radicand bounds must be ordered")
        for name, weights in (
            ("answer_class_weights", self.answer_class_weights),
            ("exact_scalar_weights", self.exact_scalar_weights),
            ("exact_structure_weights", self.exact_structure_weights),
            ("restricted_constant_weights", self.restricted_constant_weights),
            (
                "interval_finite_endpoint_type_weights",
                self.interval_finite_endpoint_type_weights,
            ),
        ):
            if any(weight < 0 for weight in weights) or abs(sum(weights) - 1.0) > 1e-12:
                raise ValueError(f"{name} must be nonnegative and sum to one")
        if not self.log_arguments or any(
            argument <= 0 or argument == 1 for argument in self.log_arguments
        ):
            raise ValueError("log arguments must be nonempty, positive, and not one")
        if not self.exp_exponents or any(
            exponent == 0 for exponent in self.exp_exponents
        ):
            raise ValueError("exp exponents must be nonempty and nonzero")
        if self.set_nonempty_cardinalities != (1, 2, 3, 4):
            raise ValueError("set nonempty cardinalities must be exactly 1, 2, 3, 4")
        if self.interval_component_counts != (1, 2):
            raise ValueError("interval component counts must be exactly 1, 2")
        return self
