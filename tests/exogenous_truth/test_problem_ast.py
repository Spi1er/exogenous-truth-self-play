from fractions import Fraction

from exogenous_truth.models import CoreDomain
from exogenous_truth.problem_ast import (
    Add,
    CheckedTypedAST,
    Div,
    EvaluateTask,
    IntegerLiteral,
    Neg,
    RationalLiteral,
    Sort,
    Symbol,
    SymbolRef,
    TypedDeclaration,
)
from exogenous_truth.problem_canonical import (
    canonical_ast_json,
    canonical_problem_hash,
    render_semantic_hash,
)


def evaluate_ast(target):
    return CheckedTypedAST(
        domain=CoreDomain.ARITHMETIC_PREALGEBRA,
        declarations=(),
        definitions=(),
        constraints=(),
        task=EvaluateTask(target=target),
    )


def test_add_flattens_and_sorts_without_constant_folding():
    nested = evaluate_ast(
        Add(
            operands=(
                IntegerLiteral(3),
                Add(
                    operands=(IntegerLiteral(2), IntegerLiteral(1)),
                    inferred_sort=Sort.INTEGER,
                ),
            ),
            inferred_sort=Sort.INTEGER,
        )
    )
    flat = evaluate_ast(
        Add(
            operands=(IntegerLiteral(1), IntegerLiteral(2), IntegerLiteral(3)),
            inferred_sort=Sort.INTEGER,
        )
    )
    folded = evaluate_ast(IntegerLiteral(6))

    assert canonical_problem_hash(nested) == canonical_problem_hash(flat)
    assert canonical_problem_hash(nested) != canonical_problem_hash(folded)
    assert b'"kind":"add"' in canonical_ast_json(nested)


def test_symbol_ids_ignore_names_but_declaration_order_remains_semantic():
    left_symbol = Symbol(0, "declaration", Sort.INTEGER, "x")
    renamed_symbol = Symbol(0, "declaration", Sort.INTEGER, "renamed")
    left = CheckedTypedAST(
        domain=CoreDomain.ALGEBRA,
        declarations=(TypedDeclaration(left_symbol, "all"),),
        definitions=(),
        constraints=(),
        task=EvaluateTask(SymbolRef(0, Sort.INTEGER)),
    )
    renamed = CheckedTypedAST(
        domain=CoreDomain.ALGEBRA,
        declarations=(TypedDeclaration(renamed_symbol, "all"),),
        definitions=(),
        constraints=(),
        task=EvaluateTask(SymbolRef(0, Sort.INTEGER)),
    )
    reordered = CheckedTypedAST(
        domain=CoreDomain.ALGEBRA,
        declarations=(
            TypedDeclaration(Symbol(0, "declaration", Sort.RATIONAL, "y"), "all"),
            TypedDeclaration(Symbol(1, "declaration", Sort.INTEGER, "x"), "all"),
        ),
        definitions=(),
        constraints=(),
        task=EvaluateTask(SymbolRef(1, Sort.INTEGER)),
    )
    original_order = CheckedTypedAST(
        domain=CoreDomain.ALGEBRA,
        declarations=(
            TypedDeclaration(Symbol(0, "declaration", Sort.INTEGER, "x"), "all"),
            TypedDeclaration(Symbol(1, "declaration", Sort.RATIONAL, "y"), "all"),
        ),
        definitions=(),
        constraints=(),
        task=EvaluateTask(SymbolRef(0, Sort.INTEGER)),
    )

    assert canonical_problem_hash(left) == canonical_problem_hash(renamed)
    assert canonical_problem_hash(original_order) != canonical_problem_hash(reordered)
    assert b"renamed" not in canonical_ast_json(renamed)


def test_render_hash_merges_only_confirmed_display_aliases():
    signed = evaluate_ast(IntegerLiteral(-2))
    negated = evaluate_ast(Neg(IntegerLiteral(2), Sort.INTEGER))
    divided = evaluate_ast(
        Div(IntegerLiteral(1), IntegerLiteral(2), Sort.RATIONAL)
    )
    rational = evaluate_ast(RationalLiteral(Fraction(1, 2)))
    added = evaluate_ast(
        Add((IntegerLiteral(1), IntegerLiteral(1)), Sort.INTEGER)
    )

    assert render_semantic_hash(signed) == render_semantic_hash(negated)
    assert render_semantic_hash(divided) == render_semantic_hash(rational)
    assert canonical_problem_hash(signed) != canonical_problem_hash(negated)
    assert render_semantic_hash(added) != render_semantic_hash(evaluate_ast(IntegerLiteral(2)))
