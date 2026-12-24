#!/usr/bin/env python3
"""SoulX-Singer offline weights: inspect the checkpoint tree, convert checkpoints to safetensors + JSON for Tela.

Run on the machine that holds the model (Win3090: D:\\MusicModels\\SoulX-Singer). Nothing here runs at serve time.

  inspect  Writes <out>/soulxsinger_inspect.json: every file with its size and SHA-256 prefix, the text of every
           config (yaml/json), each checkpoint's tensor keys with shape and dtype (and its non-tensor entries), and the
           nn.Module classes defined by the Python sources. This is the architecture record the native port follows.
  convert  Writes the five components Svc::load reads, each <out>/<name>/weights.safetensors (FP32) + config.json, and
           <out>/manifest.json (sources, hashes, tensor counts):
             rmvpe    pretrained_models/SoulX-Singer-Preprocess/rmvpe/rmvpe.pt (FP16 on disk) + the librosa HTK mel
                      basis of preprocess/tools/f0_extraction.py's MelSpectrogram
             svc      model-svc.pt f0_encoder.weight, mel.model.{mel_basis,hann_window} + config.yaml audio / infer
             dit      model-svc.pt cfm_decoder.model.* (prefix dropped) + config.yaml model.flow_matching
             vocoder  model-svc.pt vocoder.model.* (prefix dropped) + the Vocos defaults of vocoder.py
             whisper  openai/whisper-base encoder (WhisperEncoder loads it from the HF hub, not model-svc.pt) + the
                      WhisperFeatureExtractor mel_filters [201, 80]
           Any model-svc.pt key outside these prefixes fails the conversion.

  python tools/convert_soulxsinger_weights.py inspect --root D:\\MusicModels\\SoulX-Singer --out D:\\MusicModels\\tela\\soulxsinger
  python tools/convert_soulxsinger_weights.py convert --root D:\\MusicModels\\SoulX-Singer --out D:\\MusicModels\\tela\\soulxsinger
      [--only rmvpe,svc,dit,vocoder,whisper] [--whisper <local whisper-base snapshot>]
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
SVC_MODEL = "pretrained_models/SoulX-Singer/model-svc.pt"
SVC_CONFIG = "soulxsinger/config/soulxsinger.yaml"
RMVPE_PATH = "pretrained_models/SoulX-Singer-Preprocess/rmvpe/rmvpe.pt"
WHISPER = "openai/whisper-base"
COMPONENTS = ("rmvpe", "svc", "dit", "vocoder", "whisper")
SVC_OWN = {"f0_encoder.weight": "f0_encoder.weight", "mel.model.mel_basis": "mel_basis",
           "mel.model.hann_window": "hann_window"}
SVC_SPLIT = (("dit", "cfm_decoder.model."), ("vocoder", "vocoder.model."))
# Vocos of soulxsinger/models/modules/vocoder.py (_get_vocoder_default_cfg; Vocoder() is built with no overrides).
VOCOS_CONFIG = {"input_channels": 128, "dim": 1024, "intermediate_dim": 4096, "num_layers": 30, "n_fft": 1920,
                "hop_size": 480, "padding": "same", "adanorm_num_embeddings": None}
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


def rmvpe_mel_basis():
    import librosa
    import torch

    c = RMVPE_CONFIG
    basis = librosa.filters.mel(sr=c["sample_rate"], n_fft=c["n_fft"], n_mels=c["n_mels"], fmin=c["fmin"],
                                fmax=c["fmax"], htk=True)
    return torch.from_numpy(basis).float().contiguous()


def under(root: Path, rel: str) -> Path:
    path = Path(rel) if Path(rel).is_absolute() else root / rel
    if not path.is_file():
        sys.exit(f"convert: missing {path}")
    return path


def write_component(out_dir: Path, name: str, tensors: dict, config: dict, source: str, source_sha: str,
                    manifest: dict) -> None:
    from safetensors.torch import save_file

    out = {}
    for key in sorted(tensors):
        t = tensors[key].detach().cpu()
        out[key] = (t.float() if t.is_floating_point() else t).contiguous().clone()
    dst = out_dir / name
    dst.mkdir(parents=True, exist_ok=True)
    weights = dst / "weights.safetensors"
    save_file(out, str(weights), metadata={"format": "pt", "source": source})
    config = dict(config, source=source)
    (dst / "config.json").write_text(json.dumps(config, indent=1, sort_keys=True), encoding="utf-8")
    manifest["components"][name] = {
        "source": source,
        "source_sha256": source_sha,
        "tensors": len(out),
        "params": int(sum(t.numel() for t in out.values())),
        "weights_sha256": sha256(weights),
    }
    print(f"  {name}: {source} -> {weights} ({len(out)} tensors)")


def svc_configs(yaml_cfg: dict, dit_tensors: dict) -> tuple[dict, dict]:
    audio, infer = yaml_cfg["audio"], yaml_cfg["infer"]
    enc, fm = yaml_cfg["model"]["encoder"], yaml_cfg["model"]["flow_matching"]
    svc = {
        "sample_rate": int(audio["sample_rate"]), "hop_size": int(audio["hop_size"]), "n_fft": int(audio["n_fft"]),
        "win_size": int(audio["win_size"]), "num_mels": int(audio["num_mels"]), "fmin": float(audio["fmin"]),
        "fmax": float(audio["fmax"]), "mel_mean": float(audio["mel_mean"]), "mel_var": float(audio["mel_var"]),
        "f0_bin": int(enc["f0_bin"]), "f0_dim": int(enc["f0_dim"]), "n_steps": int(infer["n_steps"]),
        "cfg": float(infer["cfg"]),
    }
    hidden = int(fm["hidden_size"])
    dit = {
        "mel_dim": int(fm["mel_dim"]), "hidden_size": hidden, "num_layers": int(fm["num_layers"]),
        "num_heads": int(fm["num_heads"]), "intermediate_size": 4 * hidden,
        "cond_dim": int(dit_tensors["cond_emb.weight"].shape[1]), "use_embedding": bool(fm["use_embedding"]),
        "cond_codebook_size": int(fm["cond_codebook_size"]), "cond_scale_factor": int(fm["cond_scale_factor"]),
        "time_scheduler": str(fm["time_scheduler"]), "sigma": float(fm["sigma"]),
        # LlamaConfig defaults (transformers 4.41.2) and reverse_diffusion's rescale_cfg: not in config.yaml.
        "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "rescale_cfg": 0.75,
    }
    return svc, dit


def split_svc(tensors: dict) -> dict[str, dict]:
    parts: dict[str, dict] = {"svc": {}, "dit": {}, "vocoder": {}}
    for key, t in tensors.items():
        if key in SVC_OWN:
            parts["svc"][SVC_OWN[key]] = t
            continue
        for name, prefix in SVC_SPLIT:
            if key.startswith(prefix):
                parts[name][key[len(prefix):]] = t
                break
        else:
            sys.exit(f"convert: {key} in model-svc.pt belongs to no component (not the SoulXSingerSVC layout)")
    missing = set(SVC_OWN.values()) - set(parts["svc"])
    if missing:
        sys.exit(f"convert: model-svc.pt lacks {sorted(missing)}")
    return parts


def whisper_component(name: str) -> tuple[dict, dict]:
    import torch
    from transformers import WhisperFeatureExtractor, WhisperModel

    fe = WhisperFeatureExtractor.from_pretrained(name)
    model = WhisperModel.from_pretrained(name)
    c = model.config
    if fe.feature_size != c.num_mel_bins or fe.nb_max_frames != 2 * c.max_source_positions:
        sys.exit(f"convert: {name} feature extractor and encoder disagree")
    tensors = dict(model.encoder.state_dict())
    tensors["mel_filters"] = torch.from_numpy(fe.mel_filters).float()
    config = {
        "sampling_rate": int(fe.sampling_rate), "n_fft": int(fe.n_fft), "hop_length": int(fe.hop_length),
        "num_mel_bins": int(c.num_mel_bins), "max_source_positions": int(c.max_source_positions),
        "d_model": int(c.d_model), "encoder_layers": int(c.encoder_layers),
        "encoder_attention_heads": int(c.encoder_attention_heads), "encoder_ffn_dim": int(c.encoder_ffn_dim),
        "activation_function": str(c.activation_function), "layer_norm_eps": 1e-5,
    }
    return tensors, config


def convert(args) -> int:
    import yaml

    root = Path(args.root)
    out_dir = Path(args.out)
    wanted = set(args.only.split(",")) if args.only else set(COMPONENTS)
    unknown = wanted - set(COMPONENTS)
    if unknown:
        sys.exit(f"convert: unknown components {sorted(unknown)} (choose from {', '.join(COMPONENTS)})")
    manifest = {"root": str(root), "components": {}}
    if "rmvpe" in wanted:
        path = under(root, args.rmvpe)
        tensors, _, _ = state_dict_of(load_checkpoint(path))
        tensors["mel_basis"] = rmvpe_mel_basis()
        config = dict(RMVPE_CONFIG, frame_pad=args.rmvpe_frame_pad)
        write_component(out_dir, "rmvpe", tensors, config, args.rmvpe, sha256(path), manifest)
    if wanted & {"svc", "dit", "vocoder"}:
        path = under(root, args.model)
        yaml_cfg = yaml.safe_load(under(root, args.config).read_text(encoding="utf-8"))
        tensors, wrapper, _ = state_dict_of(load_checkpoint(path))
        if wrapper != "state_dict":
            sys.exit(f"convert: {path} must hold {{'state_dict': ...}} (cli/inference_svc.build_model), got {wrapper!r}")
        parts = split_svc(tensors)
        svc_cfg, dit_cfg = svc_configs(yaml_cfg, parts["dit"])
        configs = {"svc": svc_cfg, "dit": dit_cfg, "vocoder": VOCOS_CONFIG}
        digest = sha256(path)
        for name in ("svc", "dit", "vocoder"):
            if name in wanted:
                write_component(out_dir, name, parts[name], configs[name], args.model, digest, manifest)
    if "whisper" in wanted:
        tensors, config = whisper_component(args.whisper)
        write_component(out_dir, "whisper", tensors, config, args.whisper, "", manifest)
    path = out_dir / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        manifest["components"] = {**old.get("components", {}), **manifest["components"]}
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "convert"):
        p = sub.add_parser(name)
        p.add_argument("--root", required=True, help="SoulX-Singer directory (code + checkpoints)")
        p.add_argument("--out", required=True, help="output directory")
        if name == "convert":
            p.add_argument("--only", help="comma list of " + ",".join(COMPONENTS) + " (default: all)")
            p.add_argument("--model", default=SVC_MODEL, help="SVC checkpoint (relative to --root or absolute)")
            p.add_argument("--config", default=SVC_CONFIG, help="the config.yaml cli/inference_svc.py loads")
            p.add_argument("--rmvpe", default=RMVPE_PATH, help="the F0Extractor checkpoint of preprocess/pipeline.py")
            p.add_argument("--whisper", default=WHISPER, help="WhisperEncoder's HF model id or a local snapshot dir")
            p.add_argument("--rmvpe-frame-pad", choices=("constant", "reflect"), default="constant",
                           help="the F.pad mode of RMVPE.mel2hidden (constant in preprocess/tools/f0_extraction.py)")
    args = parser.parse_args()
    return inspect(args) if args.command == "inspect" else convert(args)


if __name__ == "__main__":
    sys.exit(main())
