from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from exogenous_truth.models import (
    AnswerType,
    CoreDomain,
    DomainControl,
    RootTask,
    TaskFamilyControl,
)
from exogenous_truth.phase2_versions import (
    EVALUATE_PROFILE_ID,
    MAX_DEPTH,
    MAX_NODES,
    SOLVE_PROFILE_ID,
)
from exogenous_truth.problem_ast import (
    Add,
    CheckedTypedAST,
    Div,
    Eq,
    EvaluateTask,
    IntegerLiteral,
    Mul,
    Neg,
    NumericExpr,
    RationalLiteral,
    SolveTask,
    Sort,
    Symbol,
    SymbolRef,
    TypedDeclaration,
    TypedDefinition,
    numeric_lub,
)
from exogenous_truth.problem_canonical import (
    canonical_ast_json,
    canonical_problem_hash,
    normalize_ast,
    render_semantic_hash,
)
from exogenous_truth.problem_dsl import (
    AddCandidate,
    DefinitionCandidate,
    DivCandidate,
    EqCandidate,
    EvaluateTaskCandidate,
    Expression,
    IntegerLiteralCandidate,
    MulCandidate,
    NegCandidate,
    ParsedProblemCandidate,
    RationalLiteralCandidate,
    SolveTaskCandidate,
    SymbolRefCandidate,
)
from exogenous_truth.problem_results import (
    CheckFailure,
    CheckStage,
    EffectiveVersions,
    ResourceUsage,
    TerminalCategory,
    effective_versions,
)
from exogenous_truth.problem_transport import TransportPayload, parse_problem_output
from exogenous_truth.proposer_view import ProposerContractView


@dataclass(frozen=True)
class CheckEvidence:
    capability_profile_id: str
    resource_usage: ResourceUsage
    inferred_root_sort: Sort
    domain_compatible: bool
    task_family_compatible: bool
    answer_type_compatible: bool
    effective_versions: EffectiveVersions


@dataclass(frozen=True)
class CheckSuccess:
    _checked_ast: CheckedTypedAST
    canonical_json: bytes
    canonical_problem_hash: str
    render_semantic_hash: str
    _evidence: CheckEvidence


class _ZeroDivisor(ValueError):
    def __init__(self, path: str):
        super().__init__(path)
        self.path = path


@dataclass(frozen=True)
class _AffineValue:
    coefficient: Fraction
    constant: Fraction
    variable_bearing: bool
    undefined_path: str | None = None


class _AffineCapabilityFailure(ValueError):
    def __init__(self, code: str, path: str):
        super().__init__(code)
        self.code = code
        self.path = path


def _profile_for(candidate: ParsedProblemCandidate) -> str | None:
    if (
        candidate.domain is CoreDomain.ARITHMETIC_PREALGEBRA
        and isinstance(candidate.task, EvaluateTaskCandidate)
    ):
        return EVALUATE_PROFILE_ID
    if candidate.domain is CoreDomain.ALGEBRA and isinstance(
        candidate.task, SolveTaskCandidate
    ):
        return SOLVE_PROFILE_ID
    return None


def _failure(
    stage: CheckStage,
    code: str,
    path: str,
    reason: str,
    usage: ResourceUsage,
    profile: str | None,
) -> CheckFailure:
    return CheckFailure(
        terminal_category=TerminalCategory.STATIC_INVALID,
        stage=stage,
        stable_error_code=code,
        json_path=path,
        reason=reason,
        observed_resource_usage=usage,
        effective_versions=effective_versions(profile),
    )


def _expr_usage(expression: Expression) -> tuple[int, int]:
    if isinstance(expression, (IntegerLiteralCandidate, RationalLiteralCandidate, SymbolRefCandidate)):
        return 1, 1
    if isinstance(expression, (AddCandidate, MulCandidate)):
        children = [_expr_usage(item) for item in expression.operands]
    elif isinstance(expression, NegCandidate):
        children = [_expr_usage(expression.operand)]
    elif isinstance(expression, DivCandidate):
        children = [_expr_usage(expression.numerator), _expr_usage(expression.denominator)]
    else:
        raise TypeError(f"unsupported candidate expression: {type(expression).__name__}")
    return 1 + sum(item[0] for item in children), 1 + max(item[1] for item in children)


def _resource_usage(candidate: ParsedProblemCandidate) -> ResourceUsage:
    roots: list[tuple[int, int]] = [
        _expr_usage(item.expression) for item in candidate.definitions
    ]
    for constraint in candidate.constraints:
        left_count, left_depth = _expr_usage(constraint.left)
        right_count, right_depth = _expr_usage(constraint.right)
        roots.append((1 + left_count + right_count, 1 + max(left_depth, right_depth)))
    if isinstance(candidate.task, EvaluateTaskCandidate):
        roots.append(_expr_usage(candidate.task.target))
    return ResourceUsage(
        node_count=sum(item[0] for item in roots),
        max_depth=max((item[1] for item in roots), default=0),
    )


def _collect_refs(expression: Expression) -> tuple[str, ...]:
    if isinstance(expression, SymbolRefCandidate):
        return (expression.name,)
    if isinstance(expression, (IntegerLiteralCandidate, RationalLiteralCandidate)):
        return ()
    if isinstance(expression, (AddCandidate, MulCandidate)):
        return tuple(
            name for operand in expression.operands for name in _collect_refs(operand)
        )
    if isinstance(expression, NegCandidate):
        return _collect_refs(expression.operand)
    if isinstance(expression, DivCandidate):
        return _collect_refs(expression.numerator) + _collect_refs(expression.denominator)
    raise TypeError(f"unsupported candidate expression: {type(expression).__name__}")


def _collect_ref_paths(
    expression: Expression, path: str
) -> tuple[tuple[str, str], ...]:
    if isinstance(expression, SymbolRefCandidate):
        return ((expression.name, f"{path}.name"),)
    if isinstance(expression, (IntegerLiteralCandidate, RationalLiteralCandidate)):
        return ()
    if isinstance(expression, (AddCandidate, MulCandidate)):
        return tuple(
            item
            for index, operand in enumerate(expression.operands)
            for item in _collect_ref_paths(operand, f"{path}.operands[{index}]")
        )
    if isinstance(expression, NegCandidate):
        return _collect_ref_paths(expression.operand, f"{path}.operand")
    if isinstance(expression, DivCandidate):
        return _collect_ref_paths(
            expression.numerator, f"{path}.numerator"
        ) + _collect_ref_paths(expression.denominator, f"{path}.denominator")
    raise TypeError(f"unsupported candidate expression: {type(expression).__name__}")


def _binding_order(
    candidate: ParsedProblemCandidate,
    usage: ResourceUsage,
    profile: str | None,
) -> tuple[DefinitionCandidate, ...] | CheckFailure:
    declaration_names = [item.name for item in candidate.declarations]
    definition_names = [item.name for item in candidate.definitions]
    seen_declarations: set[str] = set()
    for index, name in enumerate(declaration_names):
        if name in seen_declarations:
            return _failure(CheckStage.BINDING, "binding.duplicate_name", f"$.declarations[{index}].name", "duplicate declaration name", usage, profile)
        seen_declarations.add(name)

    namespace = set(declaration_names) | set(definition_names)
    seen_definitions: set[str] = set()
    for index, definition in enumerate(candidate.definitions):
        if definition.name in seen_definitions:
            return _failure(CheckStage.BINDING, "binding.duplicate_name", f"$.definitions[{index}].name", "duplicate definition name", usage, profile)
        if definition.name in seen_declarations:
            return _failure(CheckStage.BINDING, "binding.name_collision", f"$.definitions[{index}].name", f"declaration and definition share name {definition.name}", usage, profile)
        seen_definitions.add(definition.name)
        for name, ref_path in _collect_ref_paths(
            definition.expression, f"$.definitions[{index}].expression"
        ):
            if name not in namespace:
                return _failure(CheckStage.BINDING, "binding.unbound_symbol", ref_path, f"unbound symbol {name}", usage, profile)

    by_name = {item.name: item for item in candidate.definitions}
    remaining = {
        name: set(_collect_refs(item.expression)).intersection(by_name)
        for name, item in by_name.items()
    }
    ordered: list[DefinitionCandidate] = []
    while remaining:
        ready = sorted(name for name, dependencies in remaining.items() if not dependencies)
        if not ready:
            return _failure(CheckStage.BINDING, "binding.definition_cycle", "$.definitions", "definition dependency cycle", usage, profile)
        for name in ready:
            ordered.append(by_name[name])
            remaining.pop(name)
        for dependencies in remaining.values():
            dependencies.difference_update(ready)

    for index, constraint in enumerate(candidate.constraints):
        for side, expression in (("left", constraint.left), ("right", constraint.right)):
            for name, ref_path in _collect_ref_paths(
                expression, f"$.constraints[{index}].{side}"
            ):
                if name not in namespace:
                    return _failure(CheckStage.BINDING, "binding.unbound_symbol", ref_path, f"unbound symbol {name}", usage, profile)

    if isinstance(candidate.task, EvaluateTaskCandidate):
        for name, ref_path in _collect_ref_paths(candidate.task.target, "$.task.target"):
            if name not in namespace:
                return _failure(CheckStage.BINDING, "binding.unbound_symbol", ref_path, f"unbound symbol {name}", usage, profile)
    else:
        for index, name in enumerate(candidate.task.targets):
            if name not in namespace:
                return _failure(CheckStage.BINDING, "binding.unbound_symbol", f"$.task.targets[{index}]", f"unbound target {name}", usage, profile)
    return tuple(ordered)


def _typed_expr(expression: Expression, symbols: dict[str, Symbol]) -> NumericExpr:
    if isinstance(expression, IntegerLiteralCandidate):
        return IntegerLiteral(expression.value)
    if isinstance(expression, RationalLiteralCandidate):
        return RationalLiteral(Fraction(expression.numerator, expression.denominator))
    if isinstance(expression, SymbolRefCandidate):
        symbol = symbols[expression.name]
        return SymbolRef(symbol.symbol_id, symbol.sort)
    if isinstance(expression, AddCandidate):
        operands = tuple(_typed_expr(item, symbols) for item in expression.operands)
        return Add(operands, numeric_lub(*(item.inferred_sort for item in operands)))
    if isinstance(expression, MulCandidate):
        operands = tuple(_typed_expr(item, symbols) for item in expression.operands)
        return Mul(operands, numeric_lub(*(item.inferred_sort for item in operands)))
    if isinstance(expression, NegCandidate):
        operand = _typed_expr(expression.operand, symbols)
        return Neg(operand, operand.inferred_sort)
    if isinstance(expression, DivCandidate):
        numerator = _typed_expr(expression.numerator, symbols)
        denominator = _typed_expr(expression.denominator, symbols)
        inferred_sort = (
            Sort.REAL
            if Sort.REAL in {numerator.inferred_sort, denominator.inferred_sort}
            else Sort.RATIONAL
        )
        return Div(numerator, denominator, inferred_sort)
    raise TypeError(f"unsupported candidate expression: {type(expression).__name__}")


def _build_typed_ast(
    candidate: ParsedProblemCandidate, ordered_definitions: tuple[DefinitionCandidate, ...]
) -> CheckedTypedAST:
    symbols: dict[str, Symbol] = {}
    declarations: list[TypedDeclaration] = []
    for index, declaration in enumerate(candidate.declarations):
        symbol = Symbol(index, "declaration", Sort(declaration.sort), declaration.name)
        symbols[declaration.name] = symbol
        declarations.append(TypedDeclaration(symbol, declaration.base_domain.kind))
    definitions: list[TypedDefinition] = []
    for definition in ordered_definitions:
        expression = _typed_expr(definition.expression, symbols)
        symbol = Symbol(
            len(symbols), "definition", expression.inferred_sort, definition.name
        )
        symbols[definition.name] = symbol
        definitions.append(TypedDefinition(symbol, expression))
    constraints = tuple(
        Eq(_typed_expr(item.left, symbols), _typed_expr(item.right, symbols))
        for item in candidate.constraints
    )
    if isinstance(candidate.task, EvaluateTaskCandidate):
        task = EvaluateTask(_typed_expr(candidate.task.target, symbols))
    else:
        task = SolveTask(tuple(symbols[name].symbol_id for name in candidate.task.targets))
    return CheckedTypedAST(
        domain=candidate.domain,
        declarations=tuple(declarations),
        definitions=tuple(definitions),
        constraints=constraints,
        task=task,
    )


def _eval_expr(
    expression: NumericExpr, values: dict[int, Fraction], path: str
) -> Fraction:
    if isinstance(expression, IntegerLiteral):
        return Fraction(expression.value)
    if isinstance(expression, RationalLiteral):
        return expression.value
    if isinstance(expression, SymbolRef):
        return values[expression.symbol_id]
    if isinstance(expression, Add):
        return sum(
            (
                _eval_expr(item, values, f"{path}.operands[{index}]")
                for index, item in enumerate(expression.operands)
            ),
            Fraction(),
        )
    if isinstance(expression, Mul):
        result = Fraction(1)
        for index, operand in enumerate(expression.operands):
            result *= _eval_expr(operand, values, f"{path}.operands[{index}]")
        return result
    if isinstance(expression, Neg):
        return -_eval_expr(expression.operand, values, f"{path}.operand")
    if isinstance(expression, Div):
        denominator = _eval_expr(
            expression.denominator, values, f"{path}.denominator"
        )
        if denominator == 0:
            raise _ZeroDivisor(f"{path}.denominator")
        return _eval_expr(expression.numerator, values, f"{path}.numerator") / denominator
    raise TypeError(f"unsupported typed expression: {type(expression).__name__}")


def _affine_expr(
    expression: NumericExpr, values: dict[int, _AffineValue], path: str
) -> _AffineValue:
    if isinstance(expression, IntegerLiteral):
        return _AffineValue(Fraction(), Fraction(expression.value), False)
    if isinstance(expression, RationalLiteral):
        return _AffineValue(Fraction(), expression.value, False)
    if isinstance(expression, SymbolRef):
        return values[expression.symbol_id]
    if isinstance(expression, Add):
        operands = [
            _affine_expr(item, values, f"{path}.operands[{index}]")
            for index, item in enumerate(expression.operands)
        ]
        return _AffineValue(
            sum((item.coefficient for item in operands), Fraction()),
            sum((item.constant for item in operands), Fraction()),
            any(item.variable_bearing for item in operands),
            next(
                (item.undefined_path for item in operands if item.undefined_path),
                None,
            ),
        )
    if isinstance(expression, Neg):
        operand = _affine_expr(expression.operand, values, f"{path}.operand")
        return _AffineValue(
            -operand.coefficient,
            -operand.constant,
            operand.variable_bearing,
            operand.undefined_path,
        )
    if isinstance(expression, Mul):
        operands = [
            _affine_expr(item, values, f"{path}.operands[{index}]")
            for index, item in enumerate(expression.operands)
        ]
        if sum(item.variable_bearing for item in operands) >= 2:
            raise _AffineCapabilityFailure("capability.nonlinear_product", path)
        result = _AffineValue(Fraction(), Fraction(1), False)
        for operand in operands:
            result = _AffineValue(
                result.coefficient * operand.constant
                + result.constant * operand.coefficient,
                result.constant * operand.constant,
                result.variable_bearing or operand.variable_bearing,
                result.undefined_path or operand.undefined_path,
            )
        return result
    if isinstance(expression, Div):
        numerator = _affine_expr(expression.numerator, values, f"{path}.numerator")
        denominator = _affine_expr(
            expression.denominator, values, f"{path}.denominator"
        )
        if denominator.variable_bearing:
            raise _AffineCapabilityFailure(
                "capability.variable_denominator", f"{path}.denominator"
            )
        if denominator.constant == 0 or denominator.undefined_path:
            return _AffineValue(
                numerator.coefficient,
                numerator.constant,
                numerator.variable_bearing,
                denominator.undefined_path or f"{path}.denominator",
            )
        return _AffineValue(
            numerator.coefficient / denominator.constant,
            numerator.constant / denominator.constant,
            numerator.variable_bearing,
            numerator.undefined_path,
        )
    raise TypeError(f"unhandled internal affine node: {type(expression).__name__}")


def _analyze_solve_affinity(
    ast: CheckedTypedAST, candidate: ParsedProblemCandidate
) -> str | None:
    if not isinstance(ast.task, SolveTask):
        raise TypeError("affine analysis requires a solve task")
    if len(ast.declarations) != 1:
        raise TypeError("affine analysis requires one declaration")
    target_id = ast.declarations[0].symbol.symbol_id
    values: dict[int, _AffineValue] = {
        target_id: _AffineValue(Fraction(1), Fraction(), True)
    }
    undefined_path: str | None = None
    definition_indices = {
        item.name: index for index, item in enumerate(candidate.definitions)
    }
    for definition in ast.definitions:
        definition_path = (
            f"$.definitions[{definition_indices[definition.symbol.original_name]}].expression"
        )
        value = _affine_expr(definition.expression, values, definition_path)
        values[definition.symbol.symbol_id] = value
        undefined_path = undefined_path or value.undefined_path
    for index, constraint in enumerate(ast.constraints):
        left = _affine_expr(constraint.left, values, f"$.constraints[{index}].left")
        right = _affine_expr(constraint.right, values, f"$.constraints[{index}].right")
        undefined_path = undefined_path or left.undefined_path or right.undefined_path
    return undefined_path


def _check_contract(
    ast: CheckedTypedAST,
    view: ProposerContractView,
    usage: ResourceUsage,
    profile: str,
) -> CheckFailure | None:
    if view.domain_control is DomainControl.SAMPLED:
        if ast.domain is not view.domain:
            return _failure(CheckStage.CONTRACT, "contract.domain_mismatch", "$.domain", "subject domain does not match sampled domain", usage, profile)
    elif ast.domain not in view.compatible_domains:
        return _failure(CheckStage.CONTRACT, "contract.domain_not_compatible", "$.domain", "subject domain is outside compatible domains", usage, profile)
    root = RootTask.EVALUATE if isinstance(ast.task, EvaluateTask) else RootTask.SOLVE
    if view.task_family_control is TaskFamilyControl.SAMPLED:
        if root is not view.task_family:
            return _failure(CheckStage.CONTRACT, "contract.task_family_mismatch", "$.task.kind", "root task does not match sampled task family", usage, profile)
    elif root not in view.compatible_task_families:
        return _failure(CheckStage.CONTRACT, "contract.task_family_not_compatible", "$.task.kind", "root task is outside compatible task families", usage, profile)
    if view.answer_type not in {AnswerType.INTEGER, AnswerType.NONINTEGER_RATIONAL}:
        return _failure(CheckStage.CONTRACT, "contract.answer_type_mismatch", "$.task", "answer type is outside the enabled slice", usage, profile)
    return None


def check_candidate(
    candidate: ParsedProblemCandidate, view: ProposerContractView
) -> CheckSuccess | CheckFailure:
    profile = _profile_for(candidate)
    usage = _resource_usage(candidate)
    if usage.node_count > MAX_NODES:
        return _failure(CheckStage.RESOURCE, "resource.max_nodes_exceeded", "$", "node budget exceeded", usage, profile)
    if usage.max_depth > MAX_DEPTH:
        return _failure(CheckStage.RESOURCE, "resource.max_depth_exceeded", "$", "depth budget exceeded", usage, profile)
    ordered = _binding_order(candidate, usage, profile)
    if isinstance(ordered, CheckFailure):
        return ordered

    ast = _build_typed_ast(candidate, ordered)
    is_evaluate = profile == EVALUATE_PROFILE_ID and isinstance(ast.task, EvaluateTask)
    is_solve = profile == SOLVE_PROFILE_ID and isinstance(ast.task, SolveTask)
    if not (is_evaluate or is_solve):
        return _failure(CheckStage.CAPABILITY, "capability.unsupported_node", "$.task.kind", "no implemented capability accepts this root", usage, profile)
    if is_evaluate:
        if ast.declarations:
            return _failure(CheckStage.CAPABILITY, "capability.invalid_slice_shape", "$.declarations", "candidate does not have the evaluate-slice shape", usage, profile)
        if ast.constraints:
            return _failure(CheckStage.CAPABILITY, "capability.invalid_slice_shape", "$.constraints", "candidate does not have the evaluate-slice shape", usage, profile)
        if ast.task.target.inferred_sort not in {Sort.INTEGER, Sort.RATIONAL}:
            return _failure(CheckStage.CAPABILITY, "capability.invalid_slice_shape", "$.task.target", "candidate does not have the evaluate-slice shape", usage, profile)
        inferred_root_sort = ast.task.target.inferred_sort
        solve_zero_divisor_path = None
    else:
        if len(ast.declarations) != 1:
            return _failure(CheckStage.CAPABILITY, "capability.invalid_slice_shape", "$.declarations", "candidate does not have the solve-slice shape", usage, profile)
        inferred_root_sort = ast.declarations[0].symbol.sort
        try:
            solve_zero_divisor_path = _analyze_solve_affinity(ast, candidate)
        except _AffineCapabilityFailure as exc:
            return _failure(CheckStage.CAPABILITY, exc.code, exc.path, "expression is outside the affine capability", usage, profile)
        if not ast.constraints:
            return _failure(CheckStage.CAPABILITY, "capability.invalid_slice_shape", "$.constraints", "candidate does not have the solve-slice shape", usage, profile)
        if len(ast.task.targets) != 1:
            return _failure(CheckStage.CAPABILITY, "capability.invalid_slice_shape", "$.task.targets", "candidate does not have the solve-slice shape", usage, profile)
        if ast.task.targets[0] != ast.declarations[0].symbol.symbol_id:
            return _failure(CheckStage.CAPABILITY, "capability.invalid_slice_shape", "$.task.targets[0]", "candidate does not have the solve-slice shape", usage, profile)

    contract_failure = _check_contract(ast, view, usage, profile)
    if contract_failure is not None:
        return contract_failure
    if is_evaluate:
        values: dict[int, Fraction] = {}
        definition_indices = {
            item.name: index for index, item in enumerate(candidate.definitions)
        }
        try:
            for definition in ast.definitions:
                path = f"$.definitions[{definition_indices[definition.symbol.original_name]}].expression"
                values[definition.symbol.symbol_id] = _eval_expr(
                    definition.expression, values, path
                )
            _eval_expr(ast.task.target, values, "$.task.target")
        except _ZeroDivisor as exc:
            return _failure(CheckStage.SEMANTIC, "semantic.division_by_zero", exc.path, "closed divisor evaluates to zero", usage, profile)
    elif solve_zero_divisor_path:
        return _failure(CheckStage.SEMANTIC, "semantic.division_by_zero", solve_zero_divisor_path, "closed divisor evaluates to zero", usage, profile)

    ast = normalize_ast(ast)
    versions = effective_versions(profile)
    evidence = CheckEvidence(
        capability_profile_id=profile,
        resource_usage=usage,
        inferred_root_sort=inferred_root_sort,
        domain_compatible=True,
        task_family_compatible=True,
        answer_type_compatible=True,
        effective_versions=versions,
    )
    return CheckSuccess(
        _checked_ast=ast,
        canonical_json=canonical_ast_json(ast),
        canonical_problem_hash=canonical_problem_hash(ast),
        render_semantic_hash=render_semantic_hash(ast),
        _evidence=evidence,
    )


def check_problem_output(
    raw_output: str, view: ProposerContractView
) -> CheckSuccess | CheckFailure:
    parsed = parse_problem_output(raw_output)
    if isinstance(parsed, CheckFailure):
        return parsed
    if not isinstance(parsed, TransportPayload):
        raise TypeError("unexpected transport result")
    return check_candidate(parsed.candidate, view)
