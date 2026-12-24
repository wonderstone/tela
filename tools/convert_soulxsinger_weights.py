#!/usr/bin/env python3
"""SoulX-Singer offline weights: inspect the checkpoint tree, convert checkpoints to safetensors + JSON for Tela.

Run on the machine that holds the model (Win3090: D:\\MusicModels\\SoulX-Singer). Nothing here runs at serve time.

  inspect  Writes <out>/soulxsinger_inspect.json: every file with its size and SHA-256 prefix, the text of every
           config (yaml/json), each checkpoint's tensor keys with shape and dtype (and its non-tensor entries), and the
           nn.Module classes defined by the Python sources. This is the architecture record the native port follows.
  convert  Writes one directory per component: <out>/<name>/weights.safetensors (FP32 floats, integers kept) and
           <out>/<name>/config.json, plus <out>/manifest.json (sources, hashes, tensor counts). The rmvpe component
           also gets the exact librosa HTK mel basis the reference MelSpectrogram uses, so Tela needs no librosa.

  python tools/convert_soulxsinger_weights.py inspect --root D:\\MusicModels\\SoulX-Singer --out D:\\MusicModels\\tela\\soulxsinger
  python tools/convert_soulxsinger_weights.py convert --root D:\\MusicModels\\SoulX-Singer --out D:\\MusicModels\\tela\\soulxsinger
      [--component rmvpe=path/rmvpe.pt] [--component svc=path/model-svc.pt] [--component vocoder=path/g.pt] ...

Without --component, convert takes every checkpoint inspect finds whose name matches rmvpe / model-svc / vocoder /
bigvgan / hifigan / vocos / content / whisper / hubert, named by that match. It fails loudly on a missing file or a
checkpoint it cannot reduce to one flat tensor dict.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path

CHECKPOINT_SUFFIXES = {".pt", ".pth", ".ckpt", ".bin", ".safetensors"}
CONFIG_SUFFIXES = {".yaml", ".yml", ".json"}
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".idea", ".vscode"}
WRAPPER_KEYS = ("state_dict", "model", "generator", "net_g", "module", "ema", "model_state_dict", "weight")
MAX_CONFIG_BYTES = 1 << 20
AUTO_COMPONENTS = [
    ("rmvpe", re.compile(r"rmvpe", re.I)),
    ("svc", re.compile(r"model[-_]svc", re.I)),
    ("vocoder", re.compile(r"vocoder|bigvgan|hifi[-_]?gan|vocos", re.I)),
    ("content", re.compile(r"content|whisper|hubert|contentvec|wavlm", re.I)),
]
RMVPE_CONFIG = {
    "sample_rate": 16000,
    "n_fft": 1024,
    "win_length": 1024,
    "hop_length": 160,
    "n_mels": 128,
    "fmin": 30.0,
    "fmax": 8000.0,
    "clamp": 1e-5,
    "threshold": 0.03,
    "frame_pad": "constant",
}


def sha256(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        remaining = limit
        while True:
            chunk = f.read(1 << 22 if remaining is None else min(1 << 22, remaining))
            if not chunk:
                break
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
                if remaining <= 0:
                    break
    return h.hexdigest()


def walk(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            yield Path(dirpath) / name


def load_checkpoint(path: Path):
    import torch

    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - older checkpoints pickle plain objects; the model dir is trusted
        return torch.load(str(path), map_location="cpu", weights_only=False)


def flatten(obj, prefix: str, tensors: dict, extras: dict) -> None:
    import torch

    if isinstance(obj, torch.Tensor):
        tensors[prefix] = obj
    elif isinstance(obj, dict):
        for k in obj:
            flatten(obj[k], f"{prefix}.{k}" if prefix else str(k), tensors, extras)
    elif hasattr(obj, "state_dict") and callable(obj.state_dict):
        flatten(obj.state_dict(), prefix, tensors, extras)
    elif isinstance(obj, (list, tuple)) and obj and all(isinstance(x, torch.Tensor) for x in obj):
        for i, x in enumerate(obj):
            tensors[f"{prefix}.{i}"] = x
    else:
        text = repr(obj)
        extras[prefix or "<root>"] = text if len(text) <= 400 else text[:400] + "..."


def state_dict_of(ckpt) -> tuple[dict, str, dict]:
    """The flat tensor dict of a checkpoint, unwrapping one level of the usual wrapper keys."""
    import torch

    wrapper = ""
    if isinstance(ckpt, dict) and not any(isinstance(v, torch.Tensor) for v in ckpt.values()):
        for key in WRAPPER_KEYS:
            if key in ckpt and isinstance(ckpt[key], dict):
                wrapper, ckpt = key, ckpt[key]
                break
    tensors: dict = {}
    extras: dict = {}
    flatten(ckpt, "", tensors, extras)
    if tensors and all(k.startswith("module.") for k in tensors):
        tensors = {k[len("module."):]: v for k, v in tensors.items()}
        wrapper += "+module."
    return tensors, wrapper, extras


def module_classes(path: Path) -> list[dict]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return []
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            bases = [ast.unparse(b) for b in node.bases]
            if any(re.search(r"Module|nn\.", b) for b in bases):
                out.append({"class": node.name, "bases": bases, "line": node.lineno})
    return out


def inspect(args) -> int:
    root = Path(args.root)
    if not root.is_dir():
        sys.exit(f"inspect: {root} is not a directory")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {"root": str(root), "files": [], "configs": {}, "checkpoints": {}, "modules": {}}
    for path in walk(root):
        rel = path.relative_to(root).as_posix()
        size = path.stat().st_size
        record["files"].append({"path": rel, "bytes": size, "sha256_head": sha256(path, 1 << 20)})
        if path.suffix in CONFIG_SUFFIXES and size <= MAX_CONFIG_BYTES:
            record["configs"][rel] = path.read_text(encoding="utf-8", errors="replace")
        elif path.suffix == ".py":
            classes = module_classes(path)
            if classes:
                record["modules"][rel] = classes
        elif path.suffix in CHECKPOINT_SUFFIXES and size > 1024:
            try:
                tensors, wrapper, extras = state_dict_of(load_checkpoint(path))
            except Exception as e:  # noqa: BLE001 - record and keep walking
                record["checkpoints"][rel] = {"error": f"{type(e).__name__}: {e}"}
                continue
            record["checkpoints"][rel] = {
                "wrapper": wrapper,
                "params": int(sum(t.numel() for t in tensors.values())),
                "tensors": {k: {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", "")}
                            for k, t in sorted(tensors.items())},
                "extras": extras,
            }
            print(f"  {rel}: {len(tensors)} tensors, {record['checkpoints'][rel]['params'] / 1e6:.2f} M params")
    path = out_dir / "soulxsinger_inspect.json"
    path.write_text(json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {path} ({len(record['files'])} files, {len(record['checkpoints'])} checkpoints)")
    return 0


def auto_components(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in walk(root):
        if path.suffix not in CHECKPOINT_SUFFIXES or path.stat().st_size <= 1024:
            continue
        for name, pattern in AUTO_COMPONENTS:
            if pattern.search(path.relative_to(root).as_posix()):
                if name in found:
                    sys.exit(f"convert: both {found[name]} and {path} match {name}; pass --component {name}=<path>")
                found[name] = path
                break
    return found


def rmvpe_mel_basis():
    import librosa
    import torch

    c = RMVPE_CONFIG
    basis = librosa.filters.mel(sr=c["sample_rate"], n_fft=c["n_fft"], n_mels=c["n_mels"], fmin=c["fmin"],
                                fmax=c["fmax"], htk=True)
    return torch.from_numpy(basis).float().contiguous()


def convert(args) -> int:
    import torch
    from safetensors.torch import save_file

    root = Path(args.root)
    out_dir = Path(args.out)
    components: dict[str, Path] = {} if args.component else auto_components(root)
    for spec in args.component or []:
        name, _, rel = spec.partition("=")
        if not name or not rel:
            sys.exit(f"convert: --component wants name=path, got {spec!r}")
        path = Path(rel) if Path(rel).is_absolute() else root / rel
        if not path.is_file():
            sys.exit(f"convert: missing {path}")
        components[name] = path
    if not components:
        sys.exit(f"convert: no checkpoints found under {root}")

    configs = {p.relative_to(root).as_posix(): p for p in walk(root) if p.suffix in {".yaml", ".yml"}}
    manifest = {"root": str(root), "components": {}}
    for name, path in sorted(components.items()):
        tensors, wrapper, extras = state_dict_of(load_checkpoint(path))
        if not tensors:
            sys.exit(f"convert: {path} holds no tensors")
        out: dict = {}
        for key in sorted(tensors):
            t = tensors[key].detach().cpu()
            out[key] = (t.float() if t.is_floating_point() else t).contiguous().clone()
        config: dict = {"source": path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)}
        if name == "rmvpe":
            out["mel_basis"] = rmvpe_mel_basis()
            config.update(RMVPE_CONFIG)
            config["frame_pad"] = args.rmvpe_frame_pad
        else:
            config["yaml"] = {rel: p.read_text(encoding="utf-8", errors="replace") for rel, p in sorted(configs.items())}
        dst = out_dir / name
        dst.mkdir(parents=True, exist_ok=True)
        weights = dst / "weights.safetensors"
        save_file(out, str(weights), metadata={"format": "pt", "source": config["source"]})
        (dst / "config.json").write_text(json.dumps(config, indent=1, sort_keys=True), encoding="utf-8")
        manifest["components"][name] = {
            "source": config["source"],
            "source_sha256": sha256(path),
            "wrapper": wrapper,
            "extras": extras,
            "tensors": len(out),
            "params": int(sum(t.numel() for t in out.values())),
            "weights_sha256": sha256(weights),
        }
        print(f"  {name}: {path.name} -> {weights} ({len(out)} tensors)")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {out_dir / 'manifest.json'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "convert"):
        p = sub.add_parser(name)
        p.add_argument("--root", required=True, help="SoulX-Singer directory (code + checkpoints)")
        p.add_argument("--out", required=True, help="output directory")
        if name == "convert":
            p.add_argument("--component", action="append", help="name=path (relative to --root or absolute)")
            p.add_argument("--rmvpe-frame-pad", choices=("constant", "reflect"), default="constant",
                           help="the F.pad mode of the repo's RMVPE.mel2hidden (dump_soulxsinger_parity.py rmvpe "
                                "prints it)")
    args = parser.parse_args()
    return inspect(args) if args.command == "inspect" else convert(args)


if __name__ == "__main__":
    sys.exit(main())
