#!/usr/bin/env python3
"""Read-only architecture inspection of a DiffRhythm 2 install (run on the host that holds the model).

Walks the model root and writes one JSON + one Markdown report with:
  - every file (relative path, size), skipping .git and caches
  - verbatim contents of small config files (.json/.yaml/.yml/.toml/.txt vocab heads)
  - every checkpoint's tensors (name, shape, dtype), grouped by top-level prefix with parameter counts
  - every Python source file's classes, their bases and __init__ signature, parsed with ast (nothing is imported)

Nothing is executed from the model tree: torch checkpoints load with weights_only=True and safetensors are read
header-only. The native port (h3_diffrhythm2_*) is written against this report, so it is the M1 source of truth.

  python tools/inspect_diffrhythm2.py --root D:\\MusicModels\\DiffRhythm2 --out D:\\MusicModels\\dr2_inspect
"""
from __future__ import annotations

import argparse
import ast
import json
import struct
import sys
from collections import OrderedDict
from pathlib import Path

CKPT_EXT = {".pt", ".pth", ".ckpt", ".bin", ".safetensors"}
CONFIG_EXT = {".json", ".yaml", ".yml", ".toml"}
SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", ".cache"}
MAX_CONFIG_BYTES = 256 * 1024


def walk(root: Path):
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.is_file():
            yield path, rel


def safetensors_header(path: Path) -> dict:
    with path.open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    meta = header.pop("__metadata__", None)
    tensors = OrderedDict((k, {"shape": v["shape"], "dtype": v["dtype"]}) for k, v in header.items())
    return {"format": "safetensors", "metadata": meta, "tensors": tensors}


def flatten(obj, prefix: str, out: "OrderedDict[str, dict]", other: "OrderedDict[str, str]") -> None:
    import torch

    if isinstance(obj, torch.Tensor):
        out[prefix] = {"shape": list(obj.shape), "dtype": str(obj.dtype).replace("torch.", "")}
    elif isinstance(obj, dict):
        for k, v in obj.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out, other)
    elif isinstance(obj, (list, tuple)) and obj and all(isinstance(v, torch.Tensor) for v in obj):
        for i, v in enumerate(obj):
            flatten(v, f"{prefix}.{i}", out, other)
    else:
        other[prefix or "<root>"] = repr(obj)[:200]


def torch_checkpoint(path: Path) -> dict:
    import torch

    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    except Exception as exc:  # noqa: BLE001 - report, never fall back to unsafe pickle
        return {"format": "torch", "error": f"weights_only load failed: {type(exc).__name__}: {exc}"[:400]}
    tensors: "OrderedDict[str, dict]" = OrderedDict()
    other: "OrderedDict[str, str]" = OrderedDict()
    flatten(obj, "", tensors, other)
    return {"format": "torch", "top_keys": list(obj.keys()) if isinstance(obj, dict) else None,
            "tensors": tensors, "non_tensor": other}


def group(tensors: dict, depth: int) -> "OrderedDict[str, dict]":
    groups: "OrderedDict[str, dict]" = OrderedDict()
    for name, t in tensors.items():
        key = ".".join(p for p in name.split(".")[:depth] if not p.isdigit()) or name
        n = 1
        for d in t["shape"]:
            n *= int(d)
        g = groups.setdefault(key, {"tensors": 0, "params": 0})
        g["tensors"] += 1
        g["params"] += n
    return groups


def python_classes(path: Path) -> list:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError as exc:
        return [{"error": str(exc)}]
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        init = next((b for b in node.body if isinstance(b, ast.FunctionDef) and b.name == "__init__"), None)
        sig = ast.unparse(init.args) if init is not None else ""
        methods = [b.name for b in node.body if isinstance(b, ast.FunctionDef)]
        out.append({"class": node.name, "bases": [ast.unparse(b) for b in node.bases], "init": sig,
                    "methods": methods, "line": node.lineno})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="output directory for report.json / report.md")
    ap.add_argument("--group-depth", type=int, default=3)
    ap.add_argument("--max-keys", type=int, default=400, help="per-checkpoint tensor rows in the Markdown report")
    args = ap.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        sys.exit(f"not a directory: {root}")

    files, configs, ckpts, sources = [], OrderedDict(), OrderedDict(), OrderedDict()
    for path, rel in walk(root):
        key = rel.as_posix()
        size = path.stat().st_size
        files.append({"path": key, "bytes": size})
        ext = path.suffix.lower()
        if ext in CONFIG_EXT and size <= MAX_CONFIG_BYTES:
            configs[key] = path.read_text(encoding="utf-8", errors="replace")
        elif ext in CKPT_EXT:
            info = safetensors_header(path) if ext == ".safetensors" else torch_checkpoint(path)
            if "tensors" in info:
                info["groups"] = group(info["tensors"], args.group_depth)
                info["total_params"] = sum(g["params"] for g in info["groups"].values())
            ckpts[key] = info
        elif ext == ".py":
            sources[key] = python_classes(path)

    report = {"root": str(root), "files": files, "configs": configs, "checkpoints": ckpts, "sources": sources}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    md = [f"# DiffRhythm 2 inspection: `{root}`", "", "## Files", ""]
    md += [f"- `{f['path']}` {f['bytes']:,} B" for f in files]
    md += ["", "## Configs", ""]
    for k, v in configs.items():
        md += [f"### `{k}`", "", "```", v.rstrip(), "```", ""]
    md += ["## Checkpoints", ""]
    for k, info in ckpts.items():
        md += [f"### `{k}` ({info['format']})", ""]
        if "error" in info:
            md += [f"ERROR: {info['error']}", ""]
            continue
        md += [f"total params: {info['total_params']:,}; top keys: {info.get('top_keys')}", "", "| group | tensors | params |",
               "|---|---:|---:|"]
        md += [f"| `{g}` | {v['tensors']} | {v['params']:,} |" for g, v in info["groups"].items()]
        md += ["", "| tensor | shape | dtype |", "|---|---|---|"]
        rows = list(info["tensors"].items())
        md += [f"| `{n}` | {t['shape']} | {t['dtype']} |" for n, t in rows[: args.max_keys]]
        if len(rows) > args.max_keys:
            md.append(f"| ... {len(rows) - args.max_keys} more (see report.json) | | |")
        if info.get("non_tensor"):
            md += ["", "non-tensor entries: " + ", ".join(f"`{n}`" for n in info["non_tensor"])]
        md.append("")
    md += ["## Python classes", ""]
    for k, classes in sources.items():
        if not classes:
            continue
        md += [f"### `{k}`", ""]
        md += [f"- L{c.get('line')} `{c.get('class')}({', '.join(c.get('bases', []))})` init=`{c.get('init')}`"
               if "class" in c else f"- parse error: {c['error']}" for c in classes]
        md.append("")
    (args.out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {args.out / 'report.json'} and report.md: {len(files)} files, {len(ckpts)} checkpoints, "
          f"{len(sources)} python files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
