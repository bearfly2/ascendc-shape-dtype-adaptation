#!/usr/bin/env python3
"""Scan an AscendC operator tree for shape/dtype constraints and likely duplicates.

This is a heuristic pre-scan, not a proof of completeness. It prints candidate
locations for human review.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

TEXT_EXTS = {".c", ".cc", ".cpp", ".h", ".hpp", ".py", ".md", ".yaml", ".yml"}
SKIP_DIRS = {"build", "build_out", "output", ".git", "__pycache__", ".venv", "dist"}

PATTERNS = [
    ("shape_constant", re.compile(r"\b(?:K|V|BT|HV|HK|H|D)\s*(?:==|!=|<=|>=|<|>)\s*\d+")),
    ("shape_symbol", re.compile(r"\b(?:K_SIZE|V_SIZE|CHUNK_SIZE|K_DIM|V_DIM|BT_SIZE)\w*\b")),
    ("static_assert", re.compile(r"\bstatic_assert\s*\(")),
    ("init_buffer", re.compile(r"\bInitBuffer\s*\(")),
    ("buffer_num", re.compile(r"\bBUFFER_NUM\b")),
    ("tiling_key", re.compile(r"\b(?:TilingKey|TILING_KEY_IS|SetTilingKey)\b")),
    ("hard_stride", re.compile(r"(?:K|V|BT)\s*/\s*8\b|\b(?:16|32)\b\s*(?:,|\))")),
    ("dtype", re.compile(r"\b(?:DTYPE_|DataType|GType|RoundMode|CAST_[A-Z_]+|BF16|FP16|FP32)\b")),
    ("workspace", re.compile(r"\b(?:workspace|ws[A-Z]\w*|Workspace)\b")),
]


def iter_files(root: Path):
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in TEXT_EXTS:
            yield path


def scan_file(path: Path):
    hits = []
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return hits
    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped:
            continue
        for kind, pattern in PATTERNS:
            if pattern.search(line):
                hits.append({"kind": kind, "line": lineno, "text": stripped[:300]})
                break  # one classification per line is enough
    return hits


def find_duplicate_tiling_files(root: Path):
    names = {}
    for path in iter_files(root):
        if not path.is_file():
            continue
        if path.name.endswith("_tiling.cpp") or path.name.endswith("_tiling_processor.h"):
            names.setdefault(path.name, []).append(str(path))
    return {name: paths for name, paths in names.items() if len(paths) > 1}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", help="operator source root")
    ap.add_argument("--format", choices=["md", "json"], default="md")
    ap.add_argument("--max-lines", type=int, default=1200, help="max output lines in markdown")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 2

    results = []
    for path in sorted(iter_files(root)):
        hits = scan_file(path)
        if hits:
            results.append({"file": str(path.relative_to(root)), "hits": hits})
        if sum(len(r["hits"]) for r in results) > args.max_lines:
            break

    duplicates = find_duplicate_tiling_files(root)
    if args.format == "json":
        print(json.dumps({"root": str(root), "results": results, "duplicate_tiling_files": duplicates},
                         ensure_ascii=False, indent=2))
        return 0

    print(f"# Shape/Dtype constraint scan\n\nRoot: `{root}`\n")
    print("> Heuristic scan only. Review every hit; absence of a hit is not proof of safety.\n")
    for item in results:
        print(f"## `{item['file']}`\n")
        print("| kind | line | text |")
        print("|---|---:|---|")
        for hit in item["hits"]:
            text = hit["text"].replace("|", "\\|")
            print(f"| {hit['kind']} | {hit['line']} | `{text}` |")
        print()
    print("## Likely duplicate tiling implementations\n")
    if duplicates:
        for name, paths in sorted(duplicates.items()):
            print(f"- `{name}`:")
            for p in paths:
                print(f"  - `{p}`")
    else:
        print("No duplicate `*_tiling.cpp` / `*_tiling_processor.h` names found under the root.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
