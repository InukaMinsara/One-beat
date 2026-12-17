from __future__ import annotations

import ast
import math
import operator


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_calculate(expression: str) -> float | int:
    """Evaluate a small arithmetic expression without eval() or code execution."""
    if not expression.strip() or len(expression) > 200:
        raise ValueError("Enter a short arithmetic expression.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError("Invalid arithmetic expression.") from error

    def visit(node: ast.AST, depth: int = 0) -> float | int:
        if depth > 24:
            raise ValueError("Expression is too deeply nested.")
        if isinstance(node, ast.Expression):
            return visit(node.body, depth + 1)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            value = node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left = visit(node.left, depth + 1)
            right = visit(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and abs(float(right)) > 12:
                raise ValueError("Exponent magnitude must be 12 or less.")
            value = _BINARY[type(node.op)](left, right)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            value = _UNARY[type(node.op)](visit(node.operand, depth + 1))
        else:
            raise ValueError("Only numbers and +, -, *, /, //, %, ** and parentheses are allowed.")
        if not math.isfinite(float(value)) or abs(float(value)) > 1e100:
            raise ValueError("Result is outside the supported numeric range.")
        return value

    try:
        return visit(tree)
    except ZeroDivisionError as error:
        raise ValueError("Division by zero is not allowed.") from error
    except OverflowError as error:
        raise ValueError("Result is too large.") from error
