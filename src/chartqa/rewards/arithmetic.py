"""Restricted chart arithmetic with exact execution and operand-preserving signatures."""

import ast
import re
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction


ALLOWED_TEXT = re.compile(r"[0-9a-z_.,()*/+\- \t]+")
LITERAL = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
OPERATORS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


@dataclass(frozen=True)
class Expression:
    op: str
    args: tuple
    value: Fraction


def parse_expression(text):
    text = text.translate(str.maketrans({"×": "*", "÷": "/", "−": "-"})).strip()
    if len(text) > 512 or not ALLOWED_TEXT.fullmatch(text):
        raise ValueError("Unsupported expression characters or length")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, RecursionError) as error:
        raise ValueError("Invalid expression") from error
    if sum(1 for _ in ast.walk(tree)) > 80:
        raise ValueError("Too many expression nodes")

    def visit(node, depth):
        if depth > 14:
            raise ValueError("Expression nesting limit")
        if isinstance(node, ast.Constant):
            literal = text[node.col_offset:node.end_col_offset]
            if len(literal) > 30 or not LITERAL.fullmatch(literal):
                raise ValueError("Unsupported numeric operand")
            return Expression("number", (), Fraction(Decimal(literal)))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            term = visit(node.operand, depth + 1)
            if isinstance(node.op, ast.UAdd):
                return term
            if term.op == "number":
                return Expression("number", (), -term.value)
            return Expression("negate", (term,), -term.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            op = OPERATORS[type(node.op)]
            a, b = (visit(child, depth + 1) for child in (node.left, node.right))
            if op == "+":
                result = a.value + b.value
            elif op == "-":
                result = a.value - b.value
            elif op == "*":
                result = a.value * b.value
            else:
                result = a.value / b.value
            if max(result.denominator.bit_length(), result.numerator.bit_length()) > 256:
                raise ValueError("Expression magnitude limit")
            return Expression(op, (a, b), result)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if (name == "abs" and len(node.args) == 1) or (name == "count_above_mean" and 2 <= len(node.args) <= 5):
                terms = tuple(visit(child, depth + 1) for child in node.args)
                if name == "abs":
                    result = abs(terms[0].value)
                else:
                    total = sum(term.value for term in terms)
                    result = Fraction(sum(term.value * len(terms) > total for term in terms))
                return Expression(name, terms, result)
        raise ValueError("Unsupported expression syntax")

    return visit(tree.body, 0)


def signature(expr, shape=False):
    """Canonicalize safe algebra without cancelling or substituting chart operands."""
    def addends(term):
        if term.op == "+":
            return [item for child in term.args for item in addends(child)]
        return [signature(term, shape)]

    def factors(term, denominator=False):
        if term.op in {"*", "/"}:
            a, b = term.args
            return factors(a, denominator) + factors(b, denominator ^ (term.op == "/"))
        return [(denominator, signature(term, shape))]

    if expr.op == "number":
        return ("number",) if shape else ("number", expr.value)
    if expr.op == "+":
        return ("+", tuple(sorted(addends(expr))))
    if expr.op in {"*", "/"}:
        return ("product", tuple(sorted(factors(expr))))
    if expr.op == "abs" and expr.args[0].op == "-":
        return ("abs_difference", tuple(sorted(signature(t, shape) for t in expr.args[0].args)))
    args = tuple(signature(child, shape) for child in expr.args)
    return (expr.op, tuple(sorted(args)) if expr.op == "count_above_mean" else args)


def parse_calculation(text):
    if not text or len(text) > 700 or text.count("=") > 1:
        return None, ""
    lhs, _, rhs = text.partition("=")
    try:
        return parse_expression(lhs), rhs.strip()
    except (ArithmeticError, ValueError):
        return None, ""
