#!/usr/bin/env python3
"""Calculate UB buffer budgets from a JSON description.

Example:
{
  "ub_limit_kb": 192,
  "variables": {"BT": 64, "K": 256, "V": 512, "BUFFER_NUM": 1, "FP32": 4, "DT": 2},
  "buffers": [
    {"name": "inQue1", "expr": "BUFFER_NUM * BT * K * FP32", "note": "input staging"},
    {"name": "outQue1", "expr": "BUFFER_NUM * BT * K * DT", "note": "output"}
  ]
}

Expression grammar is intentionally limited to + - * / // % and numeric variables.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)


class ExprError(ValueError):
    pass


def eval_expr(expr: str, variables: dict) -> float:
    tree = ast.parse(expr, mode="eval")

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise ExprError(f"unknown variable: {node.id}")
            return variables[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = visit(node.operand)
            return +val if isinstance(node.op, ast.UAdd) else -val
        if isinstance(node, ast.BinOp) and isinstance(node.op, ALLOWED_BINOPS):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            return left % right
        raise ExprError(f"unsupported expression node: {ast.dump(node, include_attributes=False)}")

    return float(visit(tree))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("spec", help="JSON budget specification")
    ap.add_argument("--format", choices=["md", "json"], default="md")
    args = ap.parse_args()

    path = Path(args.spec)
    if not path.is_file():
        print(f"error: spec not found: {path}", file=sys.stderr)
        return 2
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    variables = {k: float(v) for k, v in spec.get("variables", {}).items()}
    buffers = spec.get("buffers", [])
    limit_kb = float(spec.get("ub_limit_kb", 192))
    rows = []
    total = 0.0
    for buf in buffers:
        name = buf.get("name", "<unnamed>")
        expr = buf.get("expr", "0")
        try:
            value = eval_expr(expr, variables)
        except ExprError as exc:
            print(f"error: buffer {name}: {exc}", file=sys.stderr)
            return 2
        total += value
        rows.append({"name": name, "expr": expr, "bytes": value, "note": buf.get("note", "")})

    total_kb = total / 1024.0
    margin_kb = limit_kb - total_kb
    ok = margin_kb >= 0
    result = {
        "limit_kb": limit_kb,
        "total_kb": round(total_kb, 3),
        "margin_kb": round(margin_kb, 3),
        "pass": ok,
        "buffers": rows,
        "variables": variables,
    }
    if args.format == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if ok else 1

    print("# UB budget\n")
    print(f"- Limit: **{limit_kb:.2f} KiB**")
    print(f"- Total: **{total_kb:.2f} KiB**")
    print(f"- Margin: **{margin_kb:.2f} KiB**")
    print(f"- Result: **{'PASS' if ok else 'OVER LIMIT'}**\n")
    print("| buffer | expression | bytes | KiB | note |")
    print("|---|---:|---:|---:|---|")
    for row in rows:
        print(f"| {row['name']} | `{row['expr']}` | {row['bytes']:.0f} | {row['bytes']/1024:.2f} | {row['note']} |")
    if not ok:
        print("\n**Next:** reduce BUFFER_NUM, split K/V into blocks, or reuse buffers; see `02-resource-model.md`.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
