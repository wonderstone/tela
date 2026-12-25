#!/usr/bin/env python3
"""Offline DiffRhythm 2 text-frontend converter (OpenMuQ/MuQ-MuLan-large + ASLP-lab/DiffRhythm2 g2p) -> native tela layout.

Produces <out>/ (typically <diffrhythm2-model-dir>/text_encoder/) consumed directly by native C++20
`h3::diffrhythm2::TextEncoder` with ZERO Python at runtime:
  <out>/config.json           format "diffrhythm2_mulan_text/1" with exact roberta + mulan head metadata
  <out>/weights.safetensors   canonical roberta.* + mulan.* tensors (f16 or f32, contiguous, finite-checked)
  <out>/tokenizer.json        HuggingFace SentencePiece Unigram tokenizer (from xlm-roberta-base)
  <out>/manifest.json         source repos, tensor count, param count, sha256 digests, tool version
  <out>/lyric_vocab.json      (when --diffrhythm2-root is given) validated copy of g2p/g2p/vocab.json
  <out>/lyric_lexicon.json    (when --diffrhythm2-root is given) CNENTokenizer word/char/grapheme -> phone ids
  <out>/parity_ref.safetensors (optional, default on) real PyTorch MuQ-MuLan style embeddings for L1 verification

Example on Win3090:
  python tools/convert_diffrhythm2_text_encoder.py ^
      --out D:\\MusicModels\\dr2_tela\\text_encoder ^
      --mulan-repo OpenMuQ/MuQ-MuLan-large ^
      --diffrhythm2-root D:\\MusicModels\\DiffRhythm2 ^
      --dtype f16

Fails closed on missing checkpoints, unexpected module layout, dim_latent != 512, or non-finite values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path

TOOL_VERSION = "convert_diffrhythm2_text_encoder/1"
FORMAT_VERSION = "diffrhythm2_mulan_text/1"
EXPECTED_DIM_LATENT = 512
MAX_F16 = 65504.0
PARITY_PROMPTS = (
    "upbeat acoustic indie pop, warm acoustic guitar, crisp drums, hopeful mood",
    "cinematic orchestral soundtrack, soaring strings, epic brass, emotional build",
    "一首适合海边风景的小提琴曲，节奏欢快，温暖明亮",
    "warm\u00a0piano, 温暖明亮 indie pop",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def cast_tensor(tensor, dtype_name: str, key: str):
    import torch

    t = tensor.detach().cpu().to(torch.float32)
    if not torch.isfinite(t).all():
        sys.exit(f"non-finite values in tensor {key}")
    if dtype_name == "f16":
        peak = float(t.abs().max().item()) if t.numel() > 0 else 0.0
        if peak > MAX_F16:
            sys.exit(f"tensor {key} max |v|={peak:.2f} exceeds FP16 range; re-run with --dtype bf16 or --dtype f32")
        t = t.to(torch.float16)
    elif dtype_name == "bf16":
        t = t.to(torch.bfloat16)
    elif dtype_name != "f32":
        sys.exit(f"unsupported --dtype {dtype_name!r}; expected f32, f16, or bf16")
    return t.contiguous()


def resolve_mulan_submodules(mulan_wrapper, tok_kwargs: dict | None = None):
    """Locate (mulan_core, text_module, hf_roberta, hf_tokenizer) across upstream muq versions."""
    core = getattr(mulan_wrapper, "mulan_module", None) or getattr(mulan_wrapper, "mulan", None) or mulan_wrapper
    text_mod = getattr(core, "text", None) or getattr(mulan_wrapper, "text", None)
    if text_mod is None:
        sys.exit("cannot locate .text module on MuQMuLan instance")

    hf_model = (
        getattr(text_mod, "hf_model", None)
        or getattr(text_mod, "model", None)
        or getattr(text_mod, "text_model", None)
        or getattr(text_mod, "backbone", None)
    )
    if hf_model is None:
        for attr_name in dir(text_mod):
            val = getattr(text_mod, attr_name, None)
            if val is not None and hasattr(val, "embeddings") and hasattr(val, "encoder") and hasattr(val, "config"):
                hf_model = val
                break
    if hf_model is None:
        sys.exit("cannot locate XLM-RoBERTa backbone on MuQMuLan text module")

    tokenizer = (
        getattr(text_mod, "tokenizer", None)
        or getattr(mulan_wrapper, "tokenizer", None)
    )
    if tokenizer is None:
        from transformers import AutoTokenizer

        model_name = getattr(getattr(hf_model, "config", None), "_name_or_path", None) or "xlm-roberta-base"
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, **(tok_kwargs or {}))
    return core, text_mod, hf_model, tokenizer


def resolve_special_token_id(name: str, tokenizer, rcfg, tok_model: dict, vocab: list) -> int:
    tok_id = getattr(tokenizer, f"{name}_token_id", None)
    cfg_id = getattr(rcfg, f"{name}_token_id", None)
    if name == "unk" and tok_id is None:
        tok_id = tok_model.get("unk_id")
    resolved = tok_id if tok_id is not None else cfg_id
    if resolved is None:
        sys.exit(f"cannot resolve {name}_token_id from tokenizer or model config")
    resolved = int(resolved)
    if cfg_id is not None and int(cfg_id) != resolved:
        sys.exit(f"tokenizer {name}_token_id={resolved} disagrees with model config {name}_token_id={int(cfg_id)}")
    if resolved < 0 or resolved >= len(vocab):
        sys.exit(f"{name}_token_id={resolved} out of exported Unigram vocab range [0, {len(vocab) - 1}]")
    if name == "unk":
        model_unk_id = tok_model.get("unk_id")
        if model_unk_id is not None and int(model_unk_id) != resolved:
            sys.exit(f"tokenizer unk_token_id={resolved} disagrees with tokenizer.json model.unk_id={int(model_unk_id)}")
    tok_str = getattr(tokenizer, f"{name}_token", None)
    if tok_str is not None and vocab[resolved][0] != tok_str:
        sys.exit(
            f"exported Unigram vocab[{resolved}]={vocab[resolved][0]!r} does not match {name}_token={tok_str!r}"
        )
    return resolved


def extract_linear(tensors: OrderedDict, dst_prefix: str, mod, dtype_name: str) -> None:
    if not hasattr(mod, "weight"):
        sys.exit(f"expected Linear with .weight for {dst_prefix}, got {type(mod).__name__}")
    tensors[f"{dst_prefix}.weight"] = cast_tensor(mod.weight, dtype_name, f"{dst_prefix}.weight")
    if getattr(mod, "bias", None) is not None:
        tensors[f"{dst_prefix}.bias"] = cast_tensor(mod.bias, dtype_name, f"{dst_prefix}.bias")


def extract_layernorm(tensors: OrderedDict, dst_prefix: str, mod, dtype_name: str, dim: int) -> None:
    import torch

    weight = getattr(mod, "weight", None)
    if weight is None:
        weight = getattr(mod, "gamma", None)
    if weight is None:
        weight = getattr(mod, "learned_gamma", None)
        if isinstance(weight, bool):
            weight = None
    if weight is None:
        weight = torch.ones(dim, dtype=torch.float32)
    tensors[f"{dst_prefix}.weight"] = cast_tensor(weight, dtype_name, f"{dst_prefix}.weight")
    bias = getattr(mod, "bias", None)
    if bias is None:
        bias = getattr(mod, "beta", None)
    if bias is not None and isinstance(bias, torch.Tensor) and bias.numel() == dim:
        if bool((bias.detach().cpu() != 0).any().item()):
            tensors[f"{dst_prefix}.bias"] = cast_tensor(bias, dtype_name, f"{dst_prefix}.bias")


def first_linear(module):
    import torch.nn as nn

    if isinstance(module, nn.Linear):
        return module
    if isinstance(module, nn.Sequential):
        for child in module:
            if isinstance(child, nn.Linear):
                return child
    sys.exit(f"expected nn.Linear (or Sequential containing one), got {type(module).__name__}")


def export_mulan_text(args) -> tuple[dict, list[str]]:
    import torch
    from muq import MuQMuLan
    from safetensors.torch import save_file

    kwargs = {}
    if args.cache_dir:
        kwargs["cache_dir"] = str(args.cache_dir)
    if args.local_files_only:
        kwargs["local_files_only"] = True

    print(f"[text_encoder] loading {args.mulan_repo} ...", flush=True)
    mulan = MuQMuLan.from_pretrained(args.mulan_repo, **kwargs)
    mulan = mulan.to("cpu").float().eval()

    core, text_mod, hf_model, tokenizer = resolve_mulan_submodules(mulan, kwargs)
    rcfg = hf_model.config

    tensors: "OrderedDict[str, torch.Tensor]" = OrderedDict()

    # 1. Export XLM-RoBERTa backbone weights.
    emb = hf_model.embeddings
    tensors["roberta.embeddings.word_embeddings.weight"] = cast_tensor(
        emb.word_embeddings.weight, args.dtype, "roberta.embeddings.word_embeddings.weight"
    )
    tensors["roberta.embeddings.position_embeddings.weight"] = cast_tensor(
        emb.position_embeddings.weight, args.dtype, "roberta.embeddings.position_embeddings.weight"
    )
    tensors["roberta.embeddings.token_type_embeddings.weight"] = cast_tensor(
        emb.token_type_embeddings.weight, args.dtype, "roberta.embeddings.token_type_embeddings.weight"
    )
    extract_layernorm(tensors, "roberta.embeddings.LayerNorm", emb.LayerNorm, args.dtype, rcfg.hidden_size)
    # Ensure RoBERTa LayerNorm always carries explicit bias tensor (expected by native loader).
    if "roberta.embeddings.LayerNorm.bias" not in tensors:
        tensors["roberta.embeddings.LayerNorm.bias"] = cast_tensor(
            emb.LayerNorm.bias, args.dtype, "roberta.embeddings.LayerNorm.bias"
        )

    for idx, layer in enumerate(hf_model.encoder.layer):
        p = f"roberta.encoder.layer.{idx}"
        extract_linear(tensors, f"{p}.attention.self.query", layer.attention.self.query, args.dtype)
        extract_linear(tensors, f"{p}.attention.self.key", layer.attention.self.key, args.dtype)
        extract_linear(tensors, f"{p}.attention.self.value", layer.attention.self.value, args.dtype)
        extract_linear(tensors, f"{p}.attention.output.dense", layer.attention.output.dense, args.dtype)
        tensors[f"{p}.attention.output.LayerNorm.weight"] = cast_tensor(
            layer.attention.output.LayerNorm.weight, args.dtype, f"{p}.attention.output.LayerNorm.weight"
        )
        tensors[f"{p}.attention.output.LayerNorm.bias"] = cast_tensor(
            layer.attention.output.LayerNorm.bias, args.dtype, f"{p}.attention.output.LayerNorm.bias"
        )
        extract_linear(tensors, f"{p}.intermediate.dense", layer.intermediate.dense, args.dtype)
        extract_linear(tensors, f"{p}.output.dense", layer.output.dense, args.dtype)
        tensors[f"{p}.output.LayerNorm.weight"] = cast_tensor(
            layer.output.LayerNorm.weight, args.dtype, f"{p}.output.LayerNorm.weight"
        )
        tensors[f"{p}.output.LayerNorm.bias"] = cast_tensor(
            layer.output.LayerNorm.bias, args.dtype, f"{p}.output.LayerNorm.bias"
        )

    # 2. Export MuQ-MuLan TextTransformer + text_to_latents head.
    tf = getattr(text_mod, "transformer", None)
    layers = list(getattr(tf, "layers", [])) if tf is not None else []
    tf_dim = int(getattr(text_mod, "dim", rcfg.hidden_size))

    pre_proj = getattr(text_mod, "proj", None) or getattr(text_mod, "to_dim", None) or getattr(text_mod, "pre_proj", None)
    has_pre_proj = pre_proj is not None and hasattr(pre_proj, "weight")
    if has_pre_proj:
        extract_linear(tensors, "mulan.pre_proj", pre_proj, args.dtype)

    cls_tok = getattr(text_mod, "cls_token", None)
    has_cls_token = isinstance(cls_tok, torch.Tensor)
    if has_cls_token:
        tensors["mulan.cls_token"] = cast_tensor(cls_tok.reshape(tf_dim), args.dtype, "mulan.cls_token")

    pos_emb = getattr(text_mod, "pos_emb", None)
    has_pos_emb = pos_emb is not None and hasattr(pos_emb, "weight")
    max_seq_len = int(getattr(text_mod, "max_seq_len", 1024))
    if has_pos_emb:
        max_seq_len = int(pos_emb.weight.shape[0])
        tensors["mulan.pos_emb.weight"] = cast_tensor(pos_emb.weight, args.dtype, "mulan.pos_emb.weight")

    heads = 8
    dim_head = 64
    ff_hidden = int(tf_dim * 4 * 2 / 3)
    qk_norm = False
    attn_scale = 0.0
    ff_activation = "geglu"

    for idx, block in enumerate(layers):
        p = f"mulan.layers.{idx}"
        attn, ff = block[0], block[1]
        heads = int(getattr(attn, "heads", heads))
        to_q = getattr(attn, "to_q")
        to_kv = getattr(attn, "to_kv")
        to_out = first_linear(getattr(attn, "to_out"))
        inner_dim = int(to_q.weight.shape[0])
        dim_head = inner_dim // heads
        attn_scale = float(getattr(attn, "scale", dim_head ** -0.5))

        attn_norm = getattr(attn, "norm", None)
        if attn_norm is None:
            sys.exit(f"mulan layer {idx} attention missing .norm")
        extract_layernorm(tensors, f"{p}.attn.norm", attn_norm, args.dtype, tf_dim)
        extract_linear(tensors, f"{p}.attn.to_q", to_q, args.dtype)
        extract_linear(tensors, f"{p}.attn.to_kv", to_kv, args.dtype)
        if hasattr(attn, "q_scale") and hasattr(attn, "k_scale"):
            qk_norm = True
            tensors[f"{p}.attn.q_scale"] = cast_tensor(attn.q_scale.reshape(dim_head), args.dtype, f"{p}.attn.q_scale")
            tensors[f"{p}.attn.k_scale"] = cast_tensor(attn.k_scale.reshape(dim_head), args.dtype, f"{p}.attn.k_scale")
        extract_linear(tensors, f"{p}.attn.to_out", to_out, args.dtype)

        import torch.nn as nn

        ff_children = list(ff) if isinstance(ff, nn.Sequential) else list(ff.children())
        ff_norm = ff_children[0]
        ff_linears = [m for m in ff_children if isinstance(m, nn.Linear)]
        if len(ff_linears) != 2:
            sys.exit(f"mulan layer {idx} FeedForward expected 2 nn.Linear layers, found {len(ff_linears)}")
        w1, w2 = ff_linears[0], ff_linears[1]
        ff_hidden = int(w2.weight.shape[1])
        ff_activation = "geglu" if int(w1.weight.shape[0]) == 2 * ff_hidden else "gelu"
        extract_layernorm(tensors, f"{p}.ff.norm", ff_norm, args.dtype, tf_dim)
        extract_linear(tensors, f"{p}.ff.w1", w1, args.dtype)
        extract_linear(tensors, f"{p}.ff.w2", w2, args.dtype)

    final_norm = getattr(tf, "norm", None) if tf is not None else None
    has_final_norm = final_norm is not None
    if has_final_norm:
        extract_layernorm(tensors, "mulan.norm", final_norm, args.dtype, tf_dim)

    to_latents = getattr(core, "text_to_latents", None) or getattr(core, "to_text_latent", None)
    if to_latents is None:
        sys.exit("cannot locate text_to_latents projection on MuQMuLan")
    to_latents_lin = first_linear(to_latents)
    dim_latent = int(to_latents_lin.weight.shape[0])
    if dim_latent != EXPECTED_DIM_LATENT:
        sys.exit(f"expected dim_latent={EXPECTED_DIM_LATENT}, got {dim_latent}")
    extract_linear(tensors, "mulan.to_latents", to_latents_lin, args.dtype)

    args.out.mkdir(parents=True, exist_ok=True)

    # Export HuggingFace fast tokenizer.json first so special token IDs are verified against the exported Unigram vocab.
    tok_path = args.out / "tokenizer.json"
    if hasattr(tokenizer, "backend_tokenizer"):
        fast_tokenizer = tokenizer
    else:
        from transformers import AutoTokenizer

        model_name = getattr(rcfg, "_name_or_path", None) or "xlm-roberta-base"
        fast_tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, **kwargs)
    fast_tokenizer.backend_tokenizer.save(str(tok_path))

    tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
    tok_model = tok_json.get("model")
    if not isinstance(tok_model, dict) or tok_model.get("type") != "Unigram":
        sys.exit(f"expected exported Unigram tokenizer model in {tok_path}")
    vocab = tok_model.get("vocab")
    if not isinstance(vocab, list) or len(vocab) != int(rcfg.vocab_size):
        sys.exit(f"exported Unigram vocab size {len(vocab) if isinstance(vocab, list) else 'invalid'} != {int(rcfg.vocab_size)}")

    pad_token_id = resolve_special_token_id("pad", fast_tokenizer, rcfg, tok_model, vocab)
    bos_token_id = resolve_special_token_id("bos", fast_tokenizer, rcfg, tok_model, vocab)
    eos_token_id = resolve_special_token_id("eos", fast_tokenizer, rcfg, tok_model, vocab)
    unk_token_id = resolve_special_token_id("unk", fast_tokenizer, rcfg, tok_model, vocab)

    pooling = "cls" if has_cls_token else "mean"
    config = {
        "format": FORMAT_VERSION,
        "source_repo": args.mulan_repo,
        "dim_latent": dim_latent,
        "roberta": {
            "vocab_size": int(rcfg.vocab_size),
            "hidden_size": int(rcfg.hidden_size),
            "num_hidden_layers": int(rcfg.num_hidden_layers),
            "num_attention_heads": int(rcfg.num_attention_heads),
            "intermediate_size": int(rcfg.intermediate_size),
            "max_position_embeddings": int(rcfg.max_position_embeddings),
            "type_vocab_size": int(rcfg.type_vocab_size),
            "pad_token_id": pad_token_id,
            "bos_token_id": bos_token_id,
            "eos_token_id": eos_token_id,
            "unk_token_id": unk_token_id,
            "layer_norm_eps": float(rcfg.layer_norm_eps),
        },
        "mulan": {
            "dim": tf_dim,
            "tf_depth": len(layers),
            "heads": heads,
            "dim_head": dim_head,
            "ff_hidden": ff_hidden,
            "max_seq_len": max_seq_len,
            "has_pre_proj": has_pre_proj,
            "has_cls_token": has_cls_token,
            "has_pos_emb": has_pos_emb,
            "has_final_norm": has_final_norm,
            "qk_norm": qk_norm,
            "attn_scale": attn_scale,
            "ff_activation": ff_activation,
            "pooling": pooling,
            "l2_norm": True,
            "layer_norm_eps": 1e-5,
        },
    }

    weights_path = args.out / "weights.safetensors"
    save_file(tensors, str(weights_path), metadata={"tool": TOOL_VERSION, "format": FORMAT_VERSION})
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    written_files = ["config.json", "weights.safetensors", "tokenizer.json"]

    if not args.no_parity:
        ref = {}
        meta = {"tool": TOOL_VERSION, "source_repo": args.mulan_repo}
        with torch.inference_mode():
            for i, prompt in enumerate(PARITY_PROMPTS):
                # Encode each prompt in an isolated batch-1 call (zero padding), matching runtime /generate.
                emb = mulan(texts=[prompt]).detach().float().cpu().reshape(-1).contiguous()
                tok_ids = fast_tokenizer(prompt, add_special_tokens=True)["input_ids"]
                ref[f"style_{i}"] = emb
                ref[f"token_ids_{i}"] = torch.tensor(tok_ids, dtype=torch.int32).contiguous()
                meta[f"prompt_{i}"] = prompt
        save_file(ref, str(args.out / "parity_ref.safetensors"), metadata=meta)
        written_files.append("parity_ref.safetensors")

    params = sum(t.numel() for t in tensors.values())
    print(f"[text_encoder] wrote {len(tensors)} tensors ({params:,} params, {args.dtype}) -> {args.out}")
    return {"config": config, "tensor_count": len(tensors), "param_count": params,
            "weights_sha256": sha256_file(weights_path)}, written_files


def export_lyric_tables(dr2_root: Path, out_dir: Path, extra_word_list: Path | None) -> dict:
    vocab_src = dr2_root / "g2p" / "g2p" / "vocab.json"
    if not vocab_src.is_file():
        sys.exit(f"missing {vocab_src}; pass --diffrhythm2-root pointing to an ASLP-lab/DiffRhythm2 checkout")
    raw_vocab = json.loads(vocab_src.read_text(encoding="utf-8"))
    vmap = raw_vocab["vocab"] if isinstance(raw_vocab.get("vocab"), dict) else raw_vocab
    for phone, idx in vmap.items():
        if not isinstance(idx, int) or idx < 0 or idx >= 499:
            sys.exit(f"unexpected phone id {idx!r} for {phone!r} in {vocab_src}")
    if "_" not in vmap:
        sys.exit(f"missing word separator '_' in {vocab_src}")
    word_separator_id = int(vmap["_"]) + 1
    (out_dir / "lyric_vocab.json").write_text(json.dumps(raw_vocab, indent=1, ensure_ascii=False), encoding="utf-8")

    # Build real CNENTokenizer lexicon entries (English words + ASCII graphemes + Chinese characters)
    # and validate whole-line word separator emission ('_' -> shifted ID 5 in upstream vocab.json).
    sys.path.insert(0, str(dr2_root))
    import inference as dr2_inf

    tok = dr2_inf.CNENTokenizer()
    words: dict[str, list[int]] = {}
    chars: dict[str, list[int]] = {}
    graphemes: dict[str, list[int]] = {}

    def strip_edge_seps(seq: list[int]) -> list[int]:
        lo, hi = 0, len(seq)
        while lo < hi and seq[lo] == word_separator_id:
            lo += 1
        while hi > lo and seq[hi - 1] == word_separator_id:
            hi -= 1
        return seq[lo:hi]

    seed_words: set[str] = set()
    try:
        from g2p_en import G2p

        seed_words.update(w.lower() for w in G2p().cmu.keys() if w.isalpha())
    except Exception:
        pass
    if extra_word_list is not None:
        if not extra_word_list.is_file():
            sys.exit(f"missing --word-list {extra_word_list}")
        for line in extra_word_list.read_text(encoding="utf-8").splitlines():
            w = line.strip().lower()
            if w:
                seed_words.add(w)
    if not seed_words:
        seed_words.update(
            "a about after again all alone always am an and another any are around as at away back be because been "
            "before behind believe best better between big black blue body boy break breathe bright bring broken "
            "burn but by call came can cannot care catch change child city close cold come could cry dance dark day "
            "dead deep did die do does down dream drink drive drop dry each earth easy end enough even ever every "
            "eyes face fall far fast feel feet fell felt few find fine fire first fly follow for forever forget "
            "found free friend from full game gave get girl give go god going gold gone good got great green ground "
            "grow hand hands happen happy hard have he head hear heart heat heaven heavy held hello help her here "
            "high him his hold home hope hot hour house how i ice idea if in inside into is it its just keep kept "
            "kind king kiss knew know last late laugh lay lead learn leave left let lie life light like line lips "
            "listen little live lonely long look lost loud love low made make man many may me mean meet memory mind "
            "mine minute miss moment money moon more morning most mother move much music must my name near need never "
            "new next night no nobody nothing now ocean of off oh old on once one only open or other our out outside "
            "over own pain part pass past pay peace people place play please point power pull push put rain reach "
            "read ready real reason red remember rest ride right ring rise river road rock roll room round run sad "
            "said same sand save saw say sea see seem seen self send set shadow shake she shine ship shoot short "
            "should shout show shut side sign silence silver sing sit sky sleep slow small smile smoke snow so soft "
            "some somebody someone something sometimes song soon sorry soul sound space speak speed spell spend spin "
            "spirit stand star stars start stay step still stone stop storm story strange street strong summer sun "
            "sweet swim take talk tall tear tears tell ten than thank that the their them then there these they "
            "thing things think this those though thought thousand through throw time tired to today together told "
            "tomorrow tonight too took top touch town track train tree true trust try turn two under understand until "
            "up upon us use very voice wait wake walk wall want war warm was wash watch water wave way we weak wear "
            "week well went were what when where which while whisper white who whole why wide wild will wind window "
            "wings winter wish with without woman wonder wood word words work world worry would write wrong year "
            "years yellow yes yesterday yet you young your".split()
        )

    for w in sorted(seed_words):
        ids = strip_edge_seps([int(x) for x in tok.encode(w) if 1 <= int(x) <= 499])
        if ids:
            words[w] = ids
    for ch in "abcdefghijklmnopqrstuvwxyz":
        ids = strip_edge_seps([int(x) for x in tok.encode(ch) if 1 <= int(x) <= 499])
        if ids:
            graphemes[ch] = ids
    for cp in range(0x4E00, 0x9FA6):
        ch = chr(cp)
        try:
            ids = strip_edge_seps([int(x) for x in tok.encode(ch) if 1 <= int(x) <= 499])
            if ids:
                chars[ch] = ids
        except Exception:
            continue

    for punc in (",", "，", ".", "。", "!", "！", "?", "？"):
        if punc in vmap:
            chars[punc] = [int(vmap[punc]) + 1]
    if "," in vmap and "，" not in chars:
        chars["，"] = [int(vmap[","]) + 1]

    if not words and not chars:
        sys.exit("CNENTokenizer produced zero lexicon entries")

    # Capture upstream whole-line references and verify the word separator token is emitted between words.
    line_parity: dict[str, list[int]] = {}
    for sample_line in ("hello world", "hello 温暖", "温暖明亮", "温暖，明亮"):
        line_ids = [int(x) for x in tok.encode(sample_line) if 1 <= int(x) <= 499]
        if line_ids:
            line_parity[sample_line] = line_ids
    hw_ids = line_parity.get("hello world", [])
    if hw_ids and word_separator_id not in hw_ids:
        sys.exit(
            f"upstream CNENTokenizer.encode('hello world')={hw_ids} did not emit word_separator_id={word_separator_id}"
        )

    lex = {
        "tool": TOOL_VERSION,
        "source": str(dr2_root),
        "word_separator_id": word_separator_id,
        "words": words,
        "chars": chars,
        "graphemes": graphemes,
        "line_parity": line_parity,
    }
    (out_dir / "lyric_lexicon.json").write_text(json.dumps(lex, ensure_ascii=False), encoding="utf-8")
    print(
        f"[lyric_g2p] wrote vocab ({len(vmap)} phones, word_sep={word_separator_id}) + "
        f"lexicon ({len(words)} words, {len(chars)} chars) -> {out_dir}"
    )
    return {
        "vocab_phones": len(vmap),
        "word_separator_id": word_separator_id,
        "words": len(words),
        "chars": len(chars),
        "graphemes": len(graphemes),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="output text_encoder directory (<model_dir>/text_encoder)")
    ap.add_argument("--mulan-repo", default="OpenMuQ/MuQ-MuLan-large", help="HuggingFace repo or local path for MuQ-MuLan")
    ap.add_argument("--cache-dir", type=Path, help="optional HuggingFace cache directory")
    ap.add_argument("--local-files-only", action="store_true", help="refuse network fetches; use cached HF files only")
    ap.add_argument("--dtype", choices=("f16", "bf16", "f32"), default="f16", help="storage dtype for weights.safetensors")
    ap.add_argument("--diffrhythm2-root", type=Path, help="optional ASLP-lab/DiffRhythm2 checkout for lyric G2P export")
    ap.add_argument("--word-list", type=Path, help="optional extra English lyric word list (one word per line)")
    ap.add_argument("--no-parity", action="store_true", help="skip writing parity_ref.safetensors")
    args = ap.parse_args()

    info, files = export_mulan_text(args)
    lyric_info = None
    if args.diffrhythm2_root is not None:
        lyric_info = export_lyric_tables(args.diffrhythm2_root, args.out, args.word_list)
        files += ["lyric_vocab.json", "lyric_lexicon.json"]

    manifest = {
        "tool": TOOL_VERSION,
        "format": FORMAT_VERSION,
        "mulan_repo": args.mulan_repo,
        "dtype": args.dtype,
        "files": files,
        **info,
        "lyric_g2p": lyric_info,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[text_encoder] manifest written -> {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
