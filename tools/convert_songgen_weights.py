#!/usr/bin/env python3
"""Offline converter: Tencent SongGeneration (LeVo) checkpoints -> Tela .safetensors + JSON manifests.

Runs once on the machine that holds the release (no Python at Tela runtime). Every source checkpoint is first
inventoried (key, shape, dtype) into <out>/manifest.json; the LM and the Stable Audio VAE are then renamed onto
Tela's canonical layout and validated (an unmatched or missing tensor fails the run and names the key). The flow
decoders and the prompt-audio encoder keep their original (prefix-stripped) names; their config.json records the
tensor groups the native loader resolves.

    python tools/convert_songgen_weights.py --src D:/MusicModels/SongGeneration \
        --ckpt songgeneration_base_new --out E:/TelaModels/songgen [--inspect-only] [--dtype keep|f32|bf16]

Output layout (consumed by h3_songgen):
    manifest.json                        inventory of every source tensor + mapping decisions
    lm/config.json, lm/model.safetensors   canonical LeLM (primary + secondary Llama stacks, bridge, heads, conditioners)
    vae/config.json, vae/diffusion_pytorch_model.safetensors   diffusers AutoencoderOobleck layout (audio_codec loader)
    flow_1rvq/{config.json,model.safetensors}, flow_septoken/{config.json,model.safetensors}   (decode tensors only)
    prompt_encoder/{config.json,model.safetensors}   encode-s12k.pt (prompt audio tokenizer encoder)
    auto_prompt/auto_prompt.safetensors   new_auto_prompt.pt style tokens, skipped when it is a Git LFS pointer
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path

import torch

LM_FORMAT = "tela.songgen.lm/1"
RMS_NORM_EPS = 1e-5  # lm_levo.py hardcodes LlamaConfig(rms_norm_eps=1e-5) for both stacks (config.yaml has no field)
VAE_FORMAT = "tela.songgen.vae/1"
FLOW_FORMAT = "tela.songgen.flow/1"
LFS_MAGIC = b"version https://git-lfs"

# Llama sub-module suffix -> canonical leaf (HF LlamaDecoderLayer naming).
LLAMA_LAYER = {
    "input_layernorm.weight": "attn_norm",
    "self_attn.q_proj.weight": "q",
    "self_attn.k_proj.weight": "k",
    "self_attn.v_proj.weight": "v",
    "self_attn.o_proj.weight": "o",
    "post_attention_layernorm.weight": "mlp_norm",
    "mlp.gate_proj.weight": "gate",
    "mlp.up_proj.weight": "up",
    "mlp.down_proj.weight": "down",
}
LAYER_LEAVES = tuple(LLAMA_LAYER.values())

# Source LM key (after the 'audiolm.' strip) -> canonical name. First match wins; None drops the key on purpose.
# Verified against songgeneration_base_new/model.pt (386 tensors) and codeclm/models/lm_levo.py LmModel.forward:
#   emb.0 embeds codebook 0; layer2_emb.k (k >= 1) are summed into the secondary input (layer2_emb.0 is never read);
#   transformer.lm_head scores codebook 0, linears.{0,1} codebooks 1, 2 (transformer2.lm_head is never read);
#   out_norm is in the checkpoint but its use is commented out in forward; both embed_tokens tables are bypassed
#   (the stacks run on inputs_embeds).
LM_RULES: list[tuple[str, str | None]] = [
    (r"^(.*\.)?rotary_emb\.inv_freq$", None),
    (r"^emb\.0\.weight$", "embed.mixed"),
    (r"^layer2_emb\.0\.weight$", None),
    (r"^layer2_emb\.(\d+)\.weight$", r"embed.track.\1"),
    (r"^out_norm\.(weight|bias)$", None),
    (r"^transformer\.model\.layers\.(\d+)\.(.+)$", "primary.layers.{0}.{1}"),
    (r"^transformer\.model\.norm\.weight$", "primary.norm"),
    (r"^transformer\.lm_head\.weight$", "primary.head"),
    (r"^transformer\.model\.embed_tokens\.weight$", None),
    (r"^transformer2\.model\.layers\.(\d+)\.(.+)$", "secondary.layers.{0}.{1}"),
    (r"^transformer2\.model\.norm\.weight$", "secondary.norm"),
    (r"^transformer2\.lm_head\.weight$", None),
    (r"^transformer2\.model\.embed_tokens\.weight$", None),
    (r"^mlp\.0\.(weight|bias)$", r"bridge.fc1.\1"),
    (r"^mlp\.2\.(weight|bias)$", r"bridge.fc2.\1"),
    (r"^linears\.(\d+)\.weight$", "heads.{+1}"),
    (r"^condition_provider\.conditioners\.(.+)$", r"cond.\1"),
]


def log(msg: str) -> None:
    print(f"[songgen-convert] {msg}", flush=True)


def fail(msg: str) -> None:
    raise SystemExit(f"[songgen-convert] ERROR: {msg}")


def is_lfs_pointer(path: Path) -> bool:
    if path.stat().st_size > 1024:
        return False
    with path.open("rb") as f:
        return f.read(len(LFS_MAGIC)) == LFS_MAGIC


def flatten(obj, prefix: str = "", out: OrderedDict | None = None) -> OrderedDict:
    out = OrderedDict() if out is None else out
    if isinstance(obj, torch.Tensor):
        out[prefix] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(obj, (list, tuple)) and obj and all(isinstance(v, torch.Tensor) for v in obj):
        for i, v in enumerate(obj):
            out[f"{prefix}.{i}" if prefix else str(i)] = v
    return out


def load_state(path: Path) -> OrderedDict:
    if is_lfs_pointer(path):
        fail(f"{path} is a Git LFS pointer ({path.stat().st_size} B): fetch the real file first")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return OrderedDict(load_file(str(path)))
    # Trusted local release file: some checkpoints pickle OmegaConf/Lightning objects next to the tensors.
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    for key in ("state_dict", "model", "module"):
        if isinstance(obj, dict) and key in obj and isinstance(obj[key], dict):
            nested = flatten(obj[key])
            if nested:
                return nested
    state = flatten(obj)
    if not state:
        fail(f"{path}: no tensors found (top-level type {type(obj).__name__})")
    return state


def inventory(state: OrderedDict) -> list[dict]:
    return [{"key": k, "shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")} for k, v in state.items()]


def cast(t: torch.Tensor, dtype: str) -> torch.Tensor:
    t = t.detach().contiguous()
    if not t.is_floating_point() or dtype == "keep":
        return t
    return t.to(torch.float32 if dtype == "f32" else torch.bfloat16)


def save(tensors: dict, path: Path, metadata: dict) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path), metadata={k: str(v) for k, v in metadata.items()})
    total = sum(v.numel() * v.element_size() for v in tensors.values())
    log(f"wrote {path} ({len(tensors)} tensors, {total / 2**20:.1f} MiB)")


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    log(f"wrote {path}")


def first(paths: list[Path], what: str) -> Path:
    if not paths:
        fail(f"no {what} found")
    return sorted(paths, key=lambda p: (-p.stat().st_size, p.name))[0]


# ---------------------------------------------------------------- LM


def read_yaml(path: Path) -> dict:
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    # OmegaConf interpolations (${...}) stay strings; the LM fields used below are literal in the release config.
    return yaml.load(path.read_text(encoding="utf-8"), Loader=Loader) or {}


def literal(d: dict, key: str, default, provenance: dict, where: str):
    v = d.get(key, None) if isinstance(d, dict) else None
    if v is None or (isinstance(v, str) and "${" in v):
        provenance[key] = f"default ({where} lacks a literal {key})"
        return default
    provenance[key] = f"config.yaml:{where}.{key}"
    return v


def map_lm_key(key: str) -> str | None | bool:
    for pattern, target in LM_RULES:
        m = re.match(pattern, key)
        if not m:
            continue
        if target is None:
            return None
        if target == "heads.{+1}":
            return f"heads.{int(m.group(1)) + 1}"
        if "{0}" in target:
            leaf = LLAMA_LAYER.get(m.group(2))
            if leaf is None:
                return False
            return target.format(m.group(1), leaf)
        return m.expand(target)
    return False


def convert_lm(ckpt_dir: Path, out: Path, dtype: str, manifest: dict, inspect_only: bool) -> None:
    model_path = first([p for p in ckpt_dir.glob("*.pt")] + list(ckpt_dir.glob("*.safetensors")), f"LM checkpoint in {ckpt_dir}")
    cfg_path = ckpt_dir / "config.yaml"
    if not cfg_path.exists():
        fail(f"missing {cfg_path}")
    log(f"LM: {model_path} ({model_path.stat().st_size / 2**30:.2f} GiB)")
    raw = load_state(model_path)
    manifest["sources"]["lm"] = {"file": str(model_path), "config": str(cfg_path), "tensors": inventory(raw)}
    if inspect_only:
        return

    state = OrderedDict()
    others = []
    for k, v in raw.items():
        if k.startswith("audiolm."):
            state[k[len("audiolm."):]] = v
        else:
            others.append(k)
    if not state:
        state = raw  # bare LmModel state dict
        others = []
    mapped, dropped, unmatched = OrderedDict(), [], []
    for k, v in state.items():
        name = map_lm_key(k)
        if name is False:
            unmatched.append(k)
        elif name is None:
            dropped.append(k)
        else:
            if name in mapped:
                fail(f"two source tensors map to {name}")
            mapped[name] = v
    if unmatched:
        fail("unmatched LM tensors (extend LM_RULES after checking manifest.json):\n  " + "\n  ".join(unmatched[:60]))

    cfg_yaml = read_yaml(cfg_path)
    lm_cfg = cfg_yaml.get("lm", {}) or {}
    prov: dict = {}
    dim = int(mapped["embed.mixed"].shape[1])
    primary = sorted({int(n.split(".")[2]) for n in mapped if n.startswith("primary.layers.")})
    secondary = sorted({int(n.split(".")[2]) for n in mapped if n.startswith("secondary.layers.")})
    heads = sorted(int(n.split(".")[1]) for n in mapped if re.match(r"^heads\.\d+$", n))
    tracks = sorted(int(n.split(".")[2]) for n in mapped if n.startswith("embed.track."))
    code_depth = int(literal(lm_cfg, "code_depth", 1 + len(heads), prov, "lm"))
    num_heads = int(literal(lm_cfg, "num_heads", 12, prov, "lm"))

    required = ["embed.mixed", "primary.norm", "primary.head", "secondary.norm",
                "bridge.fc1.weight", "bridge.fc2.weight"]
    required += [f"primary.layers.{i}.{leaf}" for i in range(len(primary)) for leaf in LAYER_LEAVES]
    required += [f"secondary.layers.{i}.{leaf}" for i in range(len(secondary)) for leaf in LAYER_LEAVES]
    required += [f"heads.{k}" for k in range(1, code_depth)]
    missing = [n for n in required if n not in mapped]
    if primary != list(range(len(primary))) or secondary != list(range(len(secondary))):
        fail(f"non-contiguous layer indices: primary={primary} secondary={secondary}")
    if missing:
        fail("missing canonical LM tensors:\n  " + "\n  ".join(missing[:60]))
    track_codebooks = [k for k in tracks if 1 <= k < code_depth]
    if len(track_codebooks) != code_depth - 1:
        fail(f"embed.track.* covers {tracks}, expected codebooks 1..{code_depth - 1}")

    pattern = (cfg_yaml.get("codebooks_pattern", {}) or {})
    delay = (pattern.get("delay", {}) or {}) if pattern.get("modeling", "delay") == "delay" else {}
    delays = delay.get("delays", [0] * code_depth)
    if not isinstance(delays, list) or len(delays) != code_depth:
        fail(f"codebooks_pattern.delay.delays={delays!r} does not list {code_depth} delays")
    cfg_free = cfg_yaml.get("classifier_free_guidance", {}) or {}
    head_rows = int(mapped["primary.head"].shape[0])
    in_rows = int(mapped["embed.mixed"].shape[0])

    cond_yaml = cfg_yaml.get("conditioners", {}) or {}
    cond_max_len = {}
    for cname, mkey in (("description", "QwTokenizer"), ("type_info", "QwTextTokenizer")):
        val = ((cond_yaml.get(cname) or {}).get(mkey) or {}).get("max_len")
        if isinstance(val, int) and val > 0:
            cond_max_len[cname] = val
    prompt_len_val = float(literal(cfg_yaml, "prompt_len", 10, prov, "root"))
    frame_rate_val = int(literal(cfg_yaml, "audio_tokenizer_frame_rate", 25, prov, "root"))
    cond_max_len["prompt_audio"] = int(round(prompt_len_val * frame_rate_val)) + 2

    config = {
        "format": LM_FORMAT,
        "source": {"checkpoint": str(model_path), "config": str(cfg_path)},
        "dim": dim,
        "num_heads": num_heads,
        "num_layers": len(primary),
        "num_layers_sub": len(secondary),
        "intermediate_size": int(mapped["primary.layers.0.gate"].shape[0]),
        "code_depth": code_depth,
        "code_size": int(literal(lm_cfg, "code_size", head_rows - 1, prov, "lm")),
        "vocab_in": in_rows,
        "vocab_out": head_rows,
        "special_token": in_rows - 1,
        "eos_token": head_rows - 1,
        "rope_theta": float(literal(lm_cfg, "rope_theta", 10000.0, prov, "lm")),
        "rope_theta_sub": float(literal(lm_cfg, "rope_theta_sub", 10000.0, prov, "lm")),
        "rms_norm_eps": RMS_NORM_EPS,
        "max_position_embeddings": int(literal(lm_cfg, "max_position_embeddings", 8196, prov, "lm")),
        "max_position_embeddings_sub": int(literal(lm_cfg, "max_position_embeddings_sub", 10000, prov, "lm")),
        "delays": [int(d) for d in delays],
        "track_codebooks": track_codebooks,
        # LmModel.forward: mlp(cat([fused_input2, transformer(...).hidden_states])); hidden_states is after model.norm.
        "bridge": {"concat": ["track", "hidden"], "hidden": "normed", "activation": "gelu_erf"},
        # Condition rows reach transformer2 through the same bridge, with the conditioner's second output as their
        # track part (QuantizedEmbeddingConditioner: layer2_EOT_emb + sum emb[1..]; text conditioners repeat row 1).
        "secondary_prefix": "bridge_track_rows",
        "cfg_coef": float(literal(cfg_free, "inference_coef", 1.5, prov, "classifier_free_guidance")),
        # generate.py generate_lowmem (the 24 GB path): temp 0.9, top_k 50, top_p 0, cfg 1.5, record_window 50
        # (generate() on > 24 GB uses temp 0.8, top_k 5000). _sample_next_token: tokens seen in the window get
        # logits /= 1.1 per codebook; codebook 0 samples top-k, codebooks >= 1 top-1; prompt codebook-0 tokens banned.
        "sampling": {"temperature": 0.9, "top_k": 50, "top_p": 0.0, "record_window": 50, "repetition_penalty": 1.1,
                     "residual_top_k": 1},
        "eos": "per_codebook",
        "frame_rate": frame_rate_val,
        "sample_rate": int(literal(cfg_yaml, "sample_rate", 48000, prov, "root")),
        "max_dur": float(literal(cfg_yaml, "max_dur", 150, prov, "root")),
        "prompt_len": prompt_len_val,
        "conditioners": sorted({n.split(".")[1] for n in mapped if n.startswith("cond.")}),
        "conditioner_max_len": cond_max_len,
        "provenance": prov,
        "verified": "R2: release source (lm_levo.py, levo.py, conditioners.py, pattern.py, codeclm.py, generate.py) "
                    "and the checkpoint inventory",
    }
    if lm_cfg.get("num_kv_heads") or lm_cfg.get("kv_repeat"):
        config["num_kv_heads_hint"] = lm_cfg.get("num_kv_heads") or lm_cfg.get("kv_repeat")
    tensors = OrderedDict((k, cast(v, dtype)) for k, v in mapped.items())
    write_json(config, out / "lm" / "config.json")
    save(tensors, out / "lm" / "model.safetensors", {"format": LM_FORMAT})
    manifest["lm"] = {"dropped": dropped, "not_audiolm": others[:200], "not_audiolm_count": len(others),
                      "canonical": len(mapped)}
    log(f"LM: dim={dim} layers={len(primary)}+{len(secondary)} heads={num_heads} code_depth={code_depth} "
        f"vocab_in={in_rows} vocab_out={head_rows} delays={config['delays']}")


# ---------------------------------------------------------------- VAE (stable-audio-tools Oobleck -> diffusers names)


def weight_norm_pair(state: dict, src: str) -> dict:
    if f"{src}.weight_g" in state:
        return {"weight_g": state[f"{src}.weight_g"], "weight_v": state[f"{src}.weight_v"]}
    if f"{src}.parametrizations.weight.original0" in state:
        return {"weight_g": state[f"{src}.parametrizations.weight.original0"],
                "weight_v": state[f"{src}.parametrizations.weight.original1"]}
    if f"{src}.weight" in state:
        return {"weight": state[f"{src}.weight"]}
    fail(f"VAE: no weight for {src}")
    return {}


def vae_conv(state: dict, src: str, dst: str, out: dict, used: set) -> None:
    for leaf, t in weight_norm_pair(state, src).items():
        out[f"{dst}.{leaf}"] = t
    for suffix in ("weight_g", "weight_v", "parametrizations.weight.original0", "parametrizations.weight.original1",
                   "weight", "bias"):
        if f"{src}.{suffix}" in state:
            used.add(f"{src}.{suffix}")
    if f"{src}.bias" in state:
        out[f"{dst}.bias"] = state[f"{src}.bias"]


def vae_snake(state: dict, src: str, dst: str, out: dict, used: set) -> None:
    for leaf in ("alpha", "beta"):
        t = state.get(f"{src}.{leaf}")
        if t is None:
            fail(f"VAE: missing {src}.{leaf} (expected SnakeBeta; use_snake must be true)")
        out[f"{dst}.{leaf}"] = t.reshape(1, -1, 1)
        used.add(f"{src}.{leaf}")


def vae_res(state, src, dst, out, used) -> None:
    vae_snake(state, f"{src}.layers.0", f"{dst}.snake1", out, used)
    vae_conv(state, f"{src}.layers.1", f"{dst}.conv1", out, used)
    vae_snake(state, f"{src}.layers.2", f"{dst}.snake2", out, used)
    vae_conv(state, f"{src}.layers.3", f"{dst}.conv2", out, used)


def convert_vae(vae_dir: Path, out: Path, dtype: str, manifest: dict, inspect_only: bool) -> None:
    cfg_path = first(list(vae_dir.glob("*.json")), f"VAE config json in {vae_dir}")
    ckpt = first([p for p in vae_dir.iterdir() if p.suffix in (".ckpt", ".pt", ".pth", ".safetensors")],
                 f"VAE checkpoint in {vae_dir}")
    log(f"VAE: {ckpt} + {cfg_path}")
    raw = load_state(ckpt)
    manifest["sources"]["vae"] = {"file": str(ckpt), "config": str(cfg_path), "tensors": inventory(raw)}
    if inspect_only:
        return
    sa = json.loads(cfg_path.read_text(encoding="utf-8"))
    model = sa.get("model", sa)
    enc, dec = model["encoder"], model["decoder"]
    if enc.get("type") != "oobleck" or dec.get("type") != "oobleck":
        fail(f"VAE: expected oobleck encoder/decoder, got {enc.get('type')}/{dec.get('type')}")
    ec, dc = enc["config"], dec["config"]
    for key, want in (("use_snake", True), ("final_tanh", False), ("use_nearest_upsample", False),
                      ("antialias_activation", False)):
        if dc.get(key, want if key != "use_snake" else False) != want:
            fail(f"VAE decoder {key}={dc.get(key)!r}: the native Oobleck decoder needs {want}")
    strides, c_mults = list(dc["strides"]), list(dc["c_mults"])
    if strides != list(ec["strides"]) or c_mults != list(ec["c_mults"]):
        fail("VAE: encoder/decoder strides or c_mults differ")
    if int(ec["latent_dim"]) != int(ec["channels"]):
        fail(f"VAE: encoder latent_dim {ec['latent_dim']} != channels {ec['channels']} (audio_codec assumes equal)")

    anchor = re.compile(r"^(.*?)decoder\.layers\.0\.(weight_v|parametrizations\.weight\.original1|weight)$")
    prefixes = sorted({m.group(1) for k in raw for m in [anchor.match(k)] if m})
    if not prefixes:
        fail("VAE: no decoder.layers.0 conv found")
    prefix = "autoencoder." if "autoencoder." in prefixes else prefixes[0]
    state = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
    n = len(strides)
    tensors: dict = OrderedDict()
    used: set = set()
    vae_conv(state, "encoder.layers.0", "encoder.conv1", tensors, used)
    for i in range(n):
        s = f"encoder.layers.{i + 1}"
        for r in range(3):
            vae_res(state, f"{s}.layers.{r}", f"encoder.block.{i}.res_unit{r + 1}", tensors, used)
        vae_snake(state, f"{s}.layers.3", f"encoder.block.{i}.snake1", tensors, used)
        vae_conv(state, f"{s}.layers.4", f"encoder.block.{i}.conv1", tensors, used)
    vae_snake(state, f"encoder.layers.{n + 1}", "encoder.snake1", tensors, used)
    vae_conv(state, f"encoder.layers.{n + 2}", "encoder.conv2", tensors, used)
    vae_conv(state, "decoder.layers.0", "decoder.conv1", tensors, used)
    for i in range(n):
        s = f"decoder.layers.{i + 1}"
        vae_snake(state, f"{s}.layers.0", f"decoder.block.{i}.snake1", tensors, used)
        vae_conv(state, f"{s}.layers.1", f"decoder.block.{i}.conv_t1", tensors, used)
        for r in range(3):
            vae_res(state, f"{s}.layers.{r + 2}", f"decoder.block.{i}.res_unit{r + 1}", tensors, used)
    vae_snake(state, f"decoder.layers.{n + 1}", "decoder.snake1", tensors, used)
    vae_conv(state, f"decoder.layers.{n + 2}", "decoder.conv2", tensors, used)
    leftover = sorted(k for k in state if (k.startswith("encoder.") or k.startswith("decoder.")) and k not in used)
    if leftover:
        fail("VAE: unconverted encoder/decoder tensors:\n  " + "\n  ".join(leftover[:40]))

    config = {
        "format": VAE_FORMAT,
        "source": {"checkpoint": str(ckpt), "config": str(cfg_path), "prefix": prefix},
        "audio_channels": int(model.get("io_channels", dc.get("out_channels", 2))),
        "encoder_hidden_size": int(ec["channels"]),
        "decoder_channels": int(dc["channels"]),
        "decoder_input_channels": int(dc["latent_dim"]),
        "sampling_rate": int(sa.get("sample_rate", 48000)),
        "downsampling_ratios": strides,
        "channel_multiples": c_mults,
        "latent_dim": int(model.get("latent_dim", dc["latent_dim"])),
        "bottleneck": (model.get("bottleneck") or {}).get("type"),
    }
    write_json(config, out / "vae" / "config.json")
    save({k: cast(v, "f32" if dtype == "keep" else dtype) for k, v in tensors.items()},
         out / "vae" / "diffusion_pytorch_model.safetensors", {"format": VAE_FORMAT})
    manifest["vae"] = {"prefix": prefix, "candidate_prefixes": prefixes, "tensors": len(tensors)}


# ---------------------------------------------------------------- flow decoders / prompt encoder (names kept)

RVQ_CODEBOOK = re.compile(r"^(.*)\.quantizers\.(\d+)\.codebook\.weight$")


def find_rvq(state: dict) -> list[dict]:
    groups: dict = {}
    for k, v in state.items():
        m = RVQ_CODEBOOK.match(k)
        if m:
            groups.setdefault(m.group(1), {})[int(m.group(2))] = v
    out = []
    for prefix, books in sorted(groups.items()):
        q0 = f"{prefix}.quantizers.0"
        proj = weight_norm_pair(state, f"{q0}.out_proj") if any(k.startswith(f"{q0}.out_proj.") for k in state) else {}
        out_w = proj.get("weight_v", proj.get("weight"))
        out.append({
            "prefix": prefix,
            "n_q": len(books),
            "codebook_size": int(books[0].shape[0]),
            "codebook_dim": int(books[0].shape[1]),
            "out_dim": int(out_w.shape[0]) if out_w is not None else None,
            "weight_norm": "weight_g" in proj,
        })
    return out


def top_groups(state: dict) -> dict:
    groups: dict = {}
    for k, v in state.items():
        top = k.split(".")[0]
        g = groups.setdefault(top, {"tensors": 0, "params": 0})
        g["tensors"] += 1
        g["params"] += int(v.numel())
    return groups


# Flow1dVAE tensors the token -> latent decode reads (model_septoken.py PromptCondAudioDiffusion.inference_codes):
# the GPT2 flow estimator, the RVQ dequantizers, the latent normalizer and the mask embedding. The MusicFM (bestrq)
# and HuBERT encoders only tokenize audio (prompt / training) and the cfm_wrapper.mlp is a training head.
FLOW_KEEP = ("cfm_wrapper.estimator.", "rvq_", "normfeat.", "mask_emb.", "zero_cond_embedding1")

# model_septoken.py: GPT2Config(n_positions=1000, n_layer=16, n_head=20, n_embd=2200, n_inner=4400), activation
# gelu_new, LayerNorm eps 1e-5, eager attention with interleaved RoPE (theta 10000) over each 110-wide head, no mask
# (every latent_masks entry is >= 1 in inference). generate_septoken.py Tango.code2sound: 1000-frame windows, hop 750,
# 10 Euler steps, guidance 1.5; codeclm.py generate_audio fills the silent track with codes 3142 (vocal) / 9670 (bgm).
SEPTOKEN_FLOW = {
    "estimator": {"heads": 20, "layer_norm_eps": 1e-5, "rope_theta": 10000.0, "activation": "gelu_tanh",
                  "timestep_channels": 512, "timestep_scale": 1000.0},
    "latent_dim": 64,
    "tracks": {"vocal": "rvq_bestrq_emb", "bgm": "rvq_bestrq_bgm_emb"},
    "fill_codes": {"vocal": 3142, "bgm": 9670},
    "decode": {"window": 1000, "hop": 750, "steps": 10, "guidance": 1.5, "sigma_min": 1e-4},
}


def convert_named(name: str, path: Path, out: Path, dtype: str, manifest: dict, inspect_only: bool,
                  strip: tuple[str, ...] = ("module.", "model."), keep: tuple[str, ...] | None = None) -> None:
    log(f"{name}: {path}")
    raw = load_state(path)
    manifest["sources"][name] = {"file": str(path), "tensors": inventory(raw)}
    if inspect_only:
        return
    common = next((p for p in strip if all(k.startswith(p) for k in raw)), "")
    state = OrderedDict((k[len(common):], v) for k, v in raw.items())
    if keep is not None:
        dropped = [k for k in state if not k.startswith(keep)]
        state = OrderedDict((k, v) for k, v in state.items() if k.startswith(keep))
        manifest.setdefault("flow_dropped", {})[name] = top_groups({k: raw[common + k] for k in dropped})
    config = {
        "format": FLOW_FORMAT,
        "kind": name,
        "source": {"checkpoint": str(path)},
        "groups": top_groups(state),
        "rvq": find_rvq(state),
        "cond_feature_emb": [k for k in state if re.search(r"(^|\.)cond_feature_emb\.weight$", k)],
    }
    if name == "flow_septoken":
        missing = [k for k in ("cfm_wrapper.estimator.wpe.weight", "mask_emb.weight", "normfeat.sum_x",
                               "cfm_wrapper.estimator.adaln_single.linear.weight") if k not in state]
        if missing:
            fail(f"{name}: missing estimator tensors {missing}")
        config.update(SEPTOKEN_FLOW)
        config["normfeat_counts"] = float(state["normfeat.counts"].reshape(-1)[0])
    write_json(config, out / name / "config.json")
    save({k: cast(v, dtype) for k, v in state.items()}, out / name / "model.safetensors", {"format": FLOW_FORMAT})


def convert_auto_prompt(src: Path, out: Path, manifest: dict, inspect_only: bool) -> None:
    candidates = [p for p in (src / "tools" / "new_auto_prompt.pt", src / "ckpt" / "new_auto_prompt.pt",
                              src / "new_auto_prompt.pt", src / "tools" / "new_prompt.pt", src / "ckpt" / "prompt.pt")
                  if p.exists()]
    if not candidates:
        manifest["auto_prompt"] = {"status": "absent"}
        log("auto prompt: absent (text-only and prompt_audio still work)")
        return
    path = candidates[0]
    if is_lfs_pointer(path):
        manifest["auto_prompt"] = {"status": "lfs_pointer", "file": str(path), "bytes": path.stat().st_size}
        log(f"auto prompt: {path} is a Git LFS pointer ({path.stat().st_size} B) -> skipped, style prompts disabled")
        return
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    tensors, styles = OrderedDict(), {}
    if isinstance(obj, dict):
        for style, value in obj.items():
            items = value if isinstance(value, (list, tuple)) else [value]
            kept = 0
            for i, t in enumerate(items):
                if isinstance(t, torch.Tensor):
                    tensors[f"{style}.{i}"] = t.detach().to(torch.int32).contiguous()
                    kept += 1
            styles[str(style)] = kept
    manifest["auto_prompt"] = {"status": "converted" if tensors else "unrecognized", "file": str(path),
                               "styles": styles, "type": type(obj).__name__}
    if tensors and not inspect_only:
        save(tensors, out / "auto_prompt" / "auto_prompt.safetensors", {"format": "tela.songgen.auto_prompt/1"})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="SongGeneration release root (holds ckpt/)")
    ap.add_argument("--ckpt", default="songgeneration_base_new", help="LM checkpoint folder under ckpt/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dtype", choices=("keep", "f32", "bf16"), default="keep")
    ap.add_argument("--inspect-only", action="store_true", help="write manifest.json only")
    ap.add_argument("--only", nargs="*", default=["lm", "vae", "flow_1rvq", "flow_septoken", "prompt_encoder", "auto_prompt"])
    args = ap.parse_args()

    ckpt_root = args.src / "ckpt"
    if not ckpt_root.is_dir():
        fail(f"missing {ckpt_root}")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"format": "tela.songgen.manifest/1", "src": str(args.src), "ckpt": args.ckpt,
                      "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "sources": {}}
    t0 = time.time()
    try:
        if "lm" in args.only:
            convert_lm(ckpt_root / args.ckpt, args.out, args.dtype, manifest, args.inspect_only)
        if "vae" in args.only:
            convert_vae(ckpt_root / "vae", args.out, args.dtype, manifest, args.inspect_only)
        for name, folder in (("flow_1rvq", "model_1rvq"), ("flow_septoken", "model_septoken")):
            if name in args.only:
                d = ckpt_root / folder
                convert_named(name, first(list(d.glob("*.safetensors")) + list(d.glob("*.pt")), f"checkpoint in {d}"),
                              args.out, args.dtype, manifest, args.inspect_only, keep=FLOW_KEEP)
        if "prompt_encoder" in args.only:
            p = ckpt_root / "encode-s12k.pt"
            if p.exists():
                convert_named("prompt_encoder", p, args.out, args.dtype, manifest, args.inspect_only)
            else:
                manifest["sources"]["prompt_encoder"] = {"status": "absent", "file": str(p)}
        if "auto_prompt" in args.only:
            convert_auto_prompt(args.src, args.out, manifest, args.inspect_only)
    finally:
        manifest["seconds"] = round(time.time() - t0, 1)
        write_json(manifest, args.out / "manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
