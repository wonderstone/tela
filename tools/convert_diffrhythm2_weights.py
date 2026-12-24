#!/usr/bin/env python3
"""Offline DiffRhythm 2 checkpoint -> native tela layout (FP32 safetensors + manifest). No Python at runtime.

Each component becomes one directory the native loaders read (same layout as the ACE Music models):
  <out>/<component>/weights.safetensors   every floating tensor upcast to F32, integer tensors kept, contiguous
  <out>/<component>/config.json           the upstream config, copied verbatim (omitted when none is given)
  <out>/<component>/manifest.json         per-tensor name/shape/dtype + source name/dtype, source sha256, tool version

Component mapping is explicit (no guessed paths): one --component per output directory,
  --component NAME=REL_CKPT[@PREFIX][#CONFIG_REL]
where REL_CKPT is relative to --root, PREFIX (optional) keeps only keys under that dotted prefix and strips it, and
CONFIG_REL (optional) is the config JSON to copy. Nested checkpoints are unwrapped through --unwrap keys (in order,
first match wins at each level) before prefix filtering. Torch files load with weights_only=True.

  python tools/convert_diffrhythm2_weights.py --root D:\\MusicModels\\DiffRhythm2 --out D:\\MusicModels\\dr2_tela ^
      --component dit=<ckpt>#<config.json> --component vocoder=<decoder ckpt>#<decoder config> ...

Fails closed: missing files, zero tensors after filtering, duplicate names, or non-finite values abort the run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import OrderedDict
from pathlib import Path

TOOL_VERSION = "convert_diffrhythm2_weights/1"
DEFAULT_UNWRAP = ("state_dict", "ema_model_state_dict", "model_state_dict", "ema", "model", "generator", "module")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path):
    import torch

    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")
    return torch.load(str(path), map_location="cpu", weights_only=True)


def unwrap(obj, keys):
    import torch

    trail = []
    while isinstance(obj, dict) and not any(isinstance(v, torch.Tensor) for v in obj.values()):
        hit = next((k for k in keys if k in obj and isinstance(obj[k], dict)), None)
        if hit is None:
            break
        trail.append(hit)
        obj = obj[hit]
    if not isinstance(obj, dict):
        sys.exit(f"checkpoint root is {type(obj).__name__}, not a state dict")
    return obj, trail


def parse_component(spec: str):
    if "=" not in spec:
        sys.exit(f"bad --component {spec!r}: want NAME=REL_CKPT[@PREFIX][#CONFIG_REL]")
    name, rest = spec.split("=", 1)
    rest, _, config = rest.partition("#")
    ckpt, _, prefix = rest.partition("@")
    return name.strip(), ckpt.strip(), prefix.strip().rstrip("."), config.strip()


def convert(root: Path, out: Path, spec: str, unwrap_keys, strip_module: bool) -> dict:
    import torch
    from safetensors.torch import save_file

    name, ckpt_rel, prefix, config_rel = parse_component(spec)
    src = root / ckpt_rel
    if not src.is_file():
        sys.exit(f"[{name}] missing checkpoint {src}")
    state, trail = unwrap(load(src), unwrap_keys)

    tensors: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    rows, skipped = [], []
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            skipped.append(key)
            continue
        dst = key[len("module."):] if strip_module and key.startswith("module.") else key
        if prefix:
            if not dst.startswith(prefix + "."):
                continue
            dst = dst[len(prefix) + 1:]
        if dst in tensors:
            sys.exit(f"[{name}] duplicate tensor name after stripping: {dst}")
        t = value.detach()
        if t.is_floating_point():
            t = t.to(torch.float32)
            if not torch.isfinite(t).all():
                sys.exit(f"[{name}] non-finite values in {key}")
        tensors[dst] = t.contiguous()
        rows.append({"name": dst, "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
                     "src_name": key, "src_dtype": str(value.dtype).replace("torch.", "")})
    if not tensors:
        sys.exit(f"[{name}] no tensors under prefix {prefix!r} in {src} (unwrapped via {trail})")

    dst_dir = out / name
    dst_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst_dir / "weights.safetensors"), metadata={"tool": TOOL_VERSION, "component": name})
    config_sha = None
    if config_rel:
        cfg = root / config_rel
        if not cfg.is_file():
            sys.exit(f"[{name}] missing config {cfg}")
        json.loads(cfg.read_text(encoding="utf-8"))  # must be valid JSON for the native loader
        shutil.copyfile(cfg, dst_dir / "config.json")
        config_sha = sha256(cfg)
    params = sum(t.numel() for t in tensors.values())
    manifest = {"tool": TOOL_VERSION, "component": name, "source": ckpt_rel, "source_sha256": sha256(src),
                "unwrap": trail, "prefix": prefix, "config": config_rel or None, "config_sha256": config_sha,
                "tensor_count": len(rows), "param_count": params, "skipped_non_tensor": skipped, "tensors": rows}
    (dst_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"[{name}] {len(rows)} tensors, {params:,} params -> {dst_dir}")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--component", action="append", required=True, help="NAME=REL_CKPT[@PREFIX][#CONFIG_REL]")
    ap.add_argument("--unwrap", default=",".join(DEFAULT_UNWRAP), help="comma list of nesting keys to descend")
    ap.add_argument("--keep-module-prefix", action="store_true", help="do not strip a DataParallel 'module.' prefix")
    args = ap.parse_args()
    keys = tuple(k for k in args.unwrap.split(",") if k)
    summary = [convert(args.root, args.out, spec, keys, not args.keep_module_prefix) for spec in args.component]
    index = {"tool": TOOL_VERSION, "root": str(args.root),
             "components": {m["component"]: {"source": m["source"], "tensors": m["tensor_count"],
                                             "params": m["param_count"]} for m in summary}}
    (args.out / "manifest.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
