#!/usr/bin/env python3
"""Golden FP32 fixtures from the SongGeneration (LeVo) Python reference for test_songgen_parity.

Run inside the SongGeneration repo's Python environment (it imports codeclm and third_party/stable_audio_tools).
The reference is upcast to float32 with autocast off, so the fixtures are exact FP32 targets.

    python tools/dump_songgen_parity.py --repo D:/MusicModels/SongGeneration --ckpt songgeneration_base_new \
        --out E:/TelaParity/songgen --device cuda [--lm] [--vae] [--rvq] [--steps 6] [--seconds 2]

Fixtures (all .safetensors, consumed by native/tests/l1/songgen_parity.cpp):
  songgen_lm_ref.safetensors   per LM call i < steps (call 0 = the prefill over conditions + the first column):
      call{i}.sequence        I32 [B, K, S_i]   codes the LmModel forward received (B = 2: cond, uncond under CFG)
      call{i}.primary_in      F32 [B, R_i, D]   inputs_embeds of the primary Llama (transformer)
      call{i}.secondary_in    F32 [B, R_i, D]   inputs_embeds of the secondary Llama (transformer2)
      call{i}.logits          F32 [B, K, L, V]  the LmModel forward's logits, last L = min(R_i, 4) rows
      tokens                  I32 [K, T]        the generated (pattern-reverted) codes of the short run
  songgen_vae_ref.safetensors  latents F32 [64, T], audio F32 [2, T * 1920] (Stable Audio VAE decode)
  songgen_rvq_ref.safetensors  per RVQ group g: rvq{g}.codes I32 [n_q, T], rvq{g}.features F32 [T, out_dim]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

LOGIT_ROWS = 4


def log(msg: str) -> None:
    print(f"[songgen-dump] {msg}", flush=True)


def save(tensors: dict, path: Path, meta: dict) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(path),
              metadata={"meta": json.dumps(meta)})
    log(f"wrote {path} ({len(tensors)} tensors)")


def register_resolvers() -> None:
    from omegaconf import OmegaConf

    for name, fn in (("eval", lambda x: eval(x)), ("concat", lambda *x: [i for xs in x for i in xs]),
                     ("get_fname", lambda: "tela_dump"),
                     ("load_yaml", lambda x: list(OmegaConf.load(x)))):
        try:
            OmegaConf.register_new_resolver(name, fn)
        except ValueError:
            pass  # generate.py already registered it


def build_lm(repo: Path, ckpt: str, device: str):
    """The LM exactly as generate.py builds it (CodecLM_PL -> CodecLM), upcast to FP32."""
    from omegaconf import OmegaConf

    register_resolvers()
    ckpt_dir = repo / "ckpt" / ckpt
    cfg = OmegaConf.load(str(ckpt_dir / "config.yaml"))
    cfg.mode = "inference"
    try:
        from codeclm.trainer.codec_song_pl import CodecLM_PL
        from codeclm.models import CodecLM
    except ImportError as e:  # adapt here if the release moved these modules
        raise SystemExit(f"cannot import the SongGeneration LM ({e}); run from the repo root with its env") from e
    light = CodecLM_PL(cfg, str(ckpt_dir / "model.pt")).eval().float().to(device)
    light.audiolm.cfg = cfg
    model = CodecLM(name="tela_dump", lm=light.audiolm, max_duration=float(cfg.max_dur), seperate_tokenizer=None)
    return cfg, light.audiolm, model


class LmTap:
    """Records the LmModel forward (codes in, logits out) and both Llama stacks' inputs_embeds per call."""

    def __init__(self, lm, steps: int):
        self.steps, self.calls, self.handles = steps, [], []
        self.handles.append(lm.register_forward_pre_hook(self.pre_lm, with_kwargs=True))
        self.handles.append(lm.register_forward_hook(self.post_lm, with_kwargs=True))
        for attr, key in (("transformer", "primary_in"), ("transformer2", "secondary_in")):
            mod = getattr(lm, attr, None)
            if mod is None:
                raise SystemExit(f"LmModel has no .{attr}: update LmTap to the release's module names")
            self.handles.append(mod.register_forward_pre_hook(self.stack_hook(key), with_kwargs=True))

    def active(self) -> bool:
        return len(self.calls) <= self.steps

    def pre_lm(self, _mod, args, kwargs):
        seq = args[0] if args else kwargs.get("sequence")
        self.calls.append({})
        if self.active() and seq is not None:
            self.calls[-1]["sequence"] = seq.detach().to(torch.int32).cpu()

    def stack_hook(self, key):
        def hook(_mod, args, kwargs):
            x = kwargs.get("inputs_embeds")
            if x is None and args:
                x = args[0] if args[0].is_floating_point() else None
            if self.calls and self.active() and x is not None:
                self.calls[-1][key] = x.detach().float().cpu()
        return hook

    def post_lm(self, _mod, _args, _kwargs, out):
        if not (self.calls and self.active()):
            return
        logits = out[0] if isinstance(out, (tuple, list)) else getattr(out, "logits", out)
        if isinstance(logits, torch.Tensor) and logits.dim() == 4:
            self.calls[-1]["logits"] = logits[:, :, -LOGIT_ROWS:].detach().float().cpu()

    def close(self):
        for h in self.handles:
            h.remove()


def dump_lm(args, out: Path) -> None:
    cfg, lm, model = build_lm(args.repo, args.ckpt, args.device)
    torch.manual_seed(args.seed)
    model.set_generation_params(duration=args.seconds, extend_stride=5, temperature=0.9, cfg_coef=1.5, top_k=50,
                                top_p=0.0, record_tokens=True, record_window=50)
    tap = LmTap(lm, args.steps)
    inp = {"lyrics": [args.lyrics], "descriptions": [args.description], "melody_wavs": None, "vocal_wavs": None,
           "bgm_wavs": None, "melody_is_wav": True}
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        tokens = model.generate(**inp, return_tokens=True)
    tap.close()
    tensors, meta_calls = {}, []
    for i, call in enumerate(tap.calls[: args.steps]):
        for key, t in call.items():
            tensors[f"call{i}.{key}"] = t
        meta_calls.append({k: list(v.shape) for k, v in call.items()})
    if isinstance(tokens, (tuple, list)):
        tokens = tokens[0]
    tensors["tokens"] = tokens.detach().to(torch.int32).cpu().reshape(-1, tokens.shape[-1])
    meta = {"lyrics": args.lyrics, "description": args.description, "seed": args.seed, "seconds": args.seconds,
            "calls": meta_calls, "batch": "0 = cond, 1 = uncond (CFG)", "logit_rows": LOGIT_ROWS}
    save(tensors, out / "songgen_lm_ref.safetensors", meta)


def dump_vae(args, out: Path) -> None:
    sys.path.insert(0, str(args.repo / "codeclm" / "tokenizer" / "Flow1dVAE"))
    sys.path.insert(0, str(args.repo / "third_party" / "stable_audio_tools"))
    from stable_audio_tools.models.factory import create_model_from_config

    vae_dir = args.repo / "ckpt" / "vae"
    cfg_path = next(vae_dir.glob("*.json"))
    ckpt = max((p for p in vae_dir.iterdir() if p.suffix in (".ckpt", ".pt", ".pth")), key=lambda p: p.stat().st_size)
    model = create_model_from_config(json.loads(cfg_path.read_text(encoding="utf-8")))
    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    prefix = "autoencoder." if any(k.startswith("autoencoder.") for k in state) else ""
    missing, unexpected = model.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)},
                                                strict=False)
    if any(k.startswith(("encoder.", "decoder.")) for k in missing):
        raise SystemExit(f"VAE load missed {missing[:8]}")
    model = model.float().eval().to(args.device)
    g = torch.Generator().manual_seed(args.seed)
    latents = torch.randn(1, 64, args.vae_frames, generator=g) * 0.8
    with torch.no_grad():
        audio = model.decode(latents.to(args.device)).float().cpu()
    save({"latents": latents[0], "audio": audio[0]}, out / "songgen_vae_ref.safetensors",
         {"config": str(cfg_path), "checkpoint": str(ckpt), "prefix": prefix, "seed": args.seed})


def dump_rvq(args, out: Path) -> None:
    """RVQ dequantization (codes -> quantized features) of every RVQ group in the flow decoders, from_codes path."""
    from safetensors.torch import load_file

    tensors, meta = {}, []
    for folder in ("model_1rvq", "model_septoken"):
        d = args.repo / "ckpt" / folder
        files = list(d.glob("*.safetensors"))
        if not files:
            continue
        state = load_file(str(max(files, key=lambda p: p.stat().st_size)))
        prefixes = sorted({k.rsplit(".quantizers.", 1)[0] for k in state if ".quantizers." in k and k.endswith("codebook.weight")})
        for prefix in prefixes:
            g = len(meta)
            books, projs = [], []
            q = 0
            while f"{prefix}.quantizers.{q}.codebook.weight" in state:
                books.append(state[f"{prefix}.quantizers.{q}.codebook.weight"].float())
                base = f"{prefix}.quantizers.{q}.out_proj"
                if f"{base}.weight_g" in state:
                    v, gn = state[f"{base}.weight_v"].float(), state[f"{base}.weight_g"].float()
                    w = gn * v / v.flatten(1).norm(dim=1).reshape(-1, 1, 1)
                else:
                    w = state[f"{base}.weight"].float()
                projs.append((w[..., 0], state[f"{base}.bias"].float()))
                q += 1
            gen = torch.Generator().manual_seed(args.seed + g)
            codes = torch.randint(0, books[0].shape[0], (len(books), args.rvq_frames), generator=gen)
            feat = sum(books[i][codes[i]] @ projs[i][0].T + projs[i][1] for i in range(len(books)))
            tensors[f"rvq{g}.codes"] = codes.to(torch.int32)
            tensors[f"rvq{g}.features"] = feat
            meta.append({"group": g, "folder": folder, "prefix": prefix, "n_q": len(books)})
    if tensors:
        save(tensors, out / "songgen_rvq_ref.safetensors", {"groups": meta,
             "note": "DAC ResidualVectorQuantize.from_codes: sum_q out_proj_q(codebook_q[codes_q])"})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--ckpt", default="songgeneration_base_new")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lm", action="store_true")
    ap.add_argument("--vae", action="store_true")
    ap.add_argument("--rvq", action="store_true")
    ap.add_argument("--steps", type=int, default=6, help="LM calls to record (call 0 is the prefill)")
    ap.add_argument("--seconds", type=float, default=2.0, help="generation length of the LM run")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--vae-frames", type=int, default=50)
    ap.add_argument("--rvq-frames", type=int, default=50)
    ap.add_argument("--lyrics", default="[intro-short] ; [verse] 你好世界.我们一起唱歌 ; [outro-short]")
    ap.add_argument("--description", default="female, pop, happy, piano and drums")
    args = ap.parse_args()
    if not (args.lm or args.vae or args.rvq):
        args.lm = args.vae = args.rvq = True
    args.repo, args.out = args.repo.resolve(), args.out.resolve()
    os.chdir(args.repo)  # the release resolves ckpt/ and third_party/ relative to its root
    sys.path.insert(0, str(args.repo))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.vae:
        dump_vae(args, args.out)
    if args.rvq:
        dump_rvq(args, args.out)
    if args.lm:
        dump_lm(args, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
