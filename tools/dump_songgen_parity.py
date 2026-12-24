#!/usr/bin/env python3
"""Golden FP32 fixtures from the SongGeneration (LeVo) Python reference for test_songgen_parity.

Run inside the SongGeneration repo's Python environment (it imports codeclm, the Flow1dVAE tree and
third_party/stable_audio_tools exactly as generate.sh's PYTHONPATH does). Everything runs in float32 with autocast and
TF32 off, so the fixtures are exact FP32 targets.

    python tools/dump_songgen_parity.py --repo D:/MusicModels/SongGeneration --ckpt songgeneration_base_new \
        --out E:/TelaParity/songgen [--lm] [--conditions] [--vae] [--rvq] [--flow] [--flow-seconds 50]

Fixtures (all .safetensors, consumed by native/tests/l1/songgen_parity.cpp):
  songgen_lm_ref.safetensors   per LmModel forward call i < steps (call 0 = the conditions + the first column):
      call{i}.sequence        I32 [B, K, S_i]   codes the forward received (B = 2: cond, uncond under CFG)
      call{i}.primary_in      F32 [B, R_i, D]   inputs_embeds of the primary Llama (transformer)
      call{i}.track_in        F32 [B, R_i, D]   the bridge's track half (fused_input2 before self.mlp)
      call{i}.secondary_in    F32 [B, R_i, D]   inputs_embeds of the secondary Llama (transformer2)
      call{i}.logits          F32 [B, K, L, V]  the forward's logits, last L = min(S_i, 4) rows
      tokens                  I32 [K, T]        the generated codes of the short run (cut at EOS)
  songgen_conditions.safetensors   cond_prefix / cond_track / uncond_prefix / uncond_track F32 [P, D] (fuser order
      description, prompt_audio, type_info), banned_mixed I32 [n]: the e2e conditions file for --conditions in C++
  songgen_vae_ref.safetensors  latents F32 [64, T], audio F32 [2, T * 1920] (Stable Audio VAE decode, unchunked)
  songgen_rvq_ref.safetensors  per RVQ group g: rvq{g}.codes I32 [n_q, T], rvq{g}.features F32 [T, out_dim]
  songgen_flow_ref.safetensors Flow1dVAESeparate (model_septoken) at guidance 1.5, 10 steps:
      flow.codes_vocal / flow.codes_bgm I32 [T], flow.noise F32 [T, 64]
      flow.est_in F32 [2T, W], flow.est_t F32 [1], flow.est_v F32 [2T, 64]   first estimator call (uncond rows first)
      flow.latents F32 [64, T]                    inference_codes without in-context frames
      flow.incontext F32 [64, 250], flow.noise2 F32 [T, 64], flow.latents2 F32 [64, T]   with 250 in-context frames
      audio.codes_vocal / audio.codes_bgm I32 [N], audio.noise F32 [windows, 1000, 64], audio.wav F32 [2, samples]
                                                  Tango.code2sound (chunked VAE decode), only with --flow-seconds > 0
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

import torch

LOGIT_ROWS = 4
FLOW_STEPS = 10
FLOW_GUIDANCE = 1.5
FLOW_INCONTEXT = 250


def log(msg: str) -> None:
    print(f"[songgen-dump] {msg}", flush=True)


def save(tensors: dict, path: Path, meta: dict) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(path),
              metadata={"meta": json.dumps(meta)})
    log(f"wrote {path} ({len(tensors)} tensors)")


def register_resolvers() -> None:
    """generate.py's __main__ resolvers (config.yaml uses ${eval:...} and ${load_yaml:...})."""
    from omegaconf import OmegaConf

    for name, fn in (("eval", lambda x: eval(x)), ("concat", lambda *x: [i for xs in x for i in xs]),
                     ("get_fname", lambda: "tela_dump"),
                     ("load_yaml", lambda x: list(OmegaConf.load(x)))):
        try:
            OmegaConf.register_new_resolver(name, fn)
        except ValueError:
            pass  # already registered


def load_cfg(repo: Path, ckpt: str):
    from omegaconf import OmegaConf

    register_resolvers()
    cfg = OmegaConf.load(str(repo / "ckpt" / ckpt / "config.yaml"))
    cfg.mode = "inference"
    return cfg


@contextlib.contextmanager
def no_autocast():
    """Tango.code2sound opens torch.autocast(fp16) itself; swap it for a no-op so the reference stays FP32."""
    real = torch.autocast
    torch.autocast = lambda *a, **k: contextlib.nullcontext()  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.autocast = real  # type: ignore[assignment]


def build_lm(args, cfg):
    """The LM exactly as generate.py builds it (builders.get_lm_model + the audiolm.* state dict), in FP32."""
    from codeclm.models import builders, CodecLM

    audiolm = builders.get_lm_model(cfg, version="v1")
    state = torch.load(str(args.repo / "ckpt" / args.ckpt / "model.pt"), map_location="cpu")
    missing, unexpected = audiolm.load_state_dict(
        {k.replace("audiolm.", ""): v for k, v in state.items() if k.startswith("audiolm")}, strict=False)
    if missing:
        raise SystemExit(f"LM load missed {missing[:8]}")
    audiolm = audiolm.eval().float().to(args.device)
    model = CodecLM(name="tela_dump", audiotokenizer=None, lm=audiolm, max_duration=float(cfg.max_dur),
                    seperate_tokenizer=None)
    model.set_generation_params(duration=args.seconds, extend_stride=5, temperature=0.9, cfg_coef=1.5, top_k=50,
                                top_p=0.0, record_tokens=True, record_window=50)  # generate_lowmem's values
    return audiolm, model


def condition_rows(audiolm, model, args) -> dict:
    """LmModel.prepare_condition_tensors (+ null conditions) laid out in the fuser's prepend order."""
    texts, audio_qt_embs = model._prepare_tokens_and_attributes(lyrics=[args.lyrics], melody_wavs=None)
    cond = audiolm.prepare_condition_tensors(batch_size=1, text=texts, descriptions=[args.description],
                                             audio_qt_emb=audio_qt_embs, prepare_null_condition=True)
    order = audiolm.fuser.fuse2cond["prepend"]
    first = torch.cat([cond[name][0] for name in order], dim=1).float().cpu()   # [2, P, D]
    second = torch.cat([cond[name][1] for name in order], dim=1).float().cpu()
    banned = audio_qt_embs[0][0]
    banned = banned[banned < 16384].to(torch.int32).cpu()
    return {"cond_prefix": first[0], "cond_track": second[0], "uncond_prefix": first[1], "uncond_track": second[1],
            "banned_mixed": banned if banned.numel() else torch.zeros(0, dtype=torch.int32)}


class LmTap:
    """Records each LmModel forward (codes in, logits out), both stacks' inputs and the bridge's track half."""

    def __init__(self, lm, steps: int):
        self.steps, self.calls, self.handles = steps, [], []
        self.dim = lm.dim
        self.handles.append(lm.register_forward_pre_hook(self.pre_lm, with_kwargs=True))
        self.handles.append(lm.register_forward_hook(self.post_lm, with_kwargs=True))
        for attr, key in (("transformer", "primary_in"), ("transformer2", "secondary_in")):
            self.handles.append(getattr(lm, attr).register_forward_pre_hook(self.stack_hook(key), with_kwargs=True))
        self.handles.append(lm.mlp.register_forward_pre_hook(self.mlp_hook))

    def active(self) -> bool:
        return 0 < len(self.calls) <= self.steps

    def pre_lm(self, _mod, args, kwargs):
        seq = args[0] if args else kwargs.get("sequence")
        self.calls.append({})
        if self.active():
            self.calls[-1]["sequence"] = seq.detach().to(torch.int32).cpu()

    def stack_hook(self, key):
        def hook(_mod, _args, kwargs):
            x = kwargs.get("inputs_embeds")
            if self.active() and x is not None:
                self.calls[-1][key] = x.detach().float().cpu()
        return hook

    def mlp_hook(self, _mod, args):
        if self.active():
            self.calls[-1]["track_in"] = args[0][..., : self.dim].detach().float().cpu()

    def post_lm(self, _mod, _args, _kwargs, out):
        if self.active():
            self.calls[-1]["logits"] = out[:, :, -LOGIT_ROWS:].detach().float().cpu()

    def close(self):
        for h in self.handles:
            h.remove()


def dump_lm(args, cfg, out: Path) -> None:
    audiolm, model = build_lm(args, cfg)
    with torch.no_grad():
        conds = condition_rows(audiolm, model, args)
    save(conds, out / "songgen_conditions.safetensors", {"lyrics": args.lyrics, "description": args.description})
    if not args.lm:
        return
    torch.manual_seed(args.seed)
    tap = LmTap(audiolm, args.steps)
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
    p = conds["cond_prefix"].shape[0]
    got = tensors["call0.primary_in"][0, :p]
    if not torch.equal(got, conds["cond_prefix"]):
        raise SystemExit("call0 prefix rows differ from prepare_condition_tensors (fuser order changed?)")
    tensors["tokens"] = tokens.detach().to(torch.int32).cpu().reshape(-1, tokens.shape[-1])
    meta = {"lyrics": args.lyrics, "description": args.description, "seed": args.seed, "seconds": args.seconds,
            "calls": meta_calls, "batch": "0 = cond, 1 = uncond (CFG)", "logit_rows": LOGIT_ROWS, "prefix_rows": p}
    save(tensors, out / "songgen_lm_ref.safetensors", meta)


def dump_vae(args, out: Path) -> None:
    from stable_audio_tools.models.factory import create_model_from_config

    vae_dir = args.repo / "ckpt" / "vae"
    cfg_path = next(vae_dir.glob("*.json"))
    ckpt = max((p for p in vae_dir.iterdir() if p.suffix in (".ckpt", ".pt", ".pth")), key=lambda p: p.stat().st_size)
    model = create_model_from_config(json.loads(cfg_path.read_text(encoding="utf-8")))
    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    prefix = "autoencoder." if any(k.startswith("autoencoder.") for k in state) else ""
    missing, _ = model.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)},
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
    """RVQ dequantization (codes -> quantized features) of the decode RVQ groups, from_codes path."""
    from safetensors.torch import load_file

    tensors, meta = {}, []
    for folder in ("model_1rvq", "model_septoken"):
        d = args.repo / "ckpt" / folder
        files = list(d.glob("*.safetensors"))
        if not files:
            continue
        state = load_file(str(max(files, key=lambda p: p.stat().st_size)))
        prefixes = sorted({k.rsplit(".quantizers.", 1)[0] for k in state
                           if k.startswith("rvq_") and k.endswith("codebook.weight")})
        for prefix in prefixes:
            g = len(meta)
            books, projs = [], []
            q = 0
            while f"{prefix}.quantizers.{q}.codebook.weight" in state:
                books.append(state[f"{prefix}.quantizers.{q}.codebook.weight"].float())
                base = f"{prefix}.quantizers.{q}.out_proj"
                v, gn = state[f"{base}.weight_v"].float(), state[f"{base}.weight_g"].float()
                w = gn * v / v.flatten(1).norm(dim=1).reshape(-1, 1, 1)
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


def dump_flow(args, cfg, out: Path) -> None:
    """Flow1dVAESeparate as generate.py builds it (builders.get_audio_tokenizer_model), with the initial noise of
    every inference_codes call injected through model_septoken.randn_tensor so the native run can reuse it."""
    from codeclm.models import builders

    tok = builders.get_audio_tokenizer_model(cfg.audio_tokenizer_checkpoint_sep, cfg)
    tango = tok.model
    tango.vae = tango.vae.float().eval().to(args.device)
    pcad = tango.model.float().eval().to(args.device)
    pcad.init_device_dtype(torch.device(args.device), torch.float32)
    mod = sys.modules[type(pcad).__module__]
    counts = float(pcad.normfeat.counts.item())
    frozen = counts < pcad.normfeat.num_samples
    if frozen:  # project_sample would keep updating the statistics on every call: freeze them for a stable target
        log(f"normfeat.counts={counts:.0f} < {pcad.normfeat.num_samples}: freezing the statistics for the fixture")
        pcad.normfeat.num_samples = -1
    queue: list = []
    record: list = []

    def fake_randn(shape, generator=None, device=None, dtype=None):
        noise = queue.pop(0) if queue else torch.randn(*shape, generator=gen)
        record.append(noise.clone())
        return noise.to(device=device, dtype=dtype)

    mod.randn_tensor = fake_randn
    taps: dict = {}

    def pre(_m, _a, kwargs):
        if "est_in" not in taps:
            taps["est_in"] = kwargs["inputs_embeds"].detach().float().cpu()
            taps["est_t"] = kwargs["time_step"].detach().float().cpu().reshape(-1)[:1]

    def post(_m, _a, _k, o):
        if "est_v" not in taps:
            taps["est_v"] = o.last_hidden_state[..., -64:].detach().float().cpu()

    est = pcad.cfm_wrapper.estimator
    handles = [est.register_forward_pre_hook(pre, with_kwargs=True), est.register_forward_hook(post, with_kwargs=True)]
    gen = torch.Generator().manual_seed(args.seed)
    t = args.flow_frames
    cv = torch.randint(0, 16384, (1, 1, t), generator=gen)
    cb = torch.randint(0, 16384, (1, 1, t), generator=gen)
    noise = torch.randn(1, t, 64, generator=gen)
    spk = torch.zeros(1, 32, 1, 32, device=args.device)
    dev = args.device

    def infer(true_latents, incontext, n):
        queue.append(n)
        return pcad.inference_codes([cv.to(dev), cb.to(dev)], spk, true_latents.to(dev), t, additional_feats=[],
                                    incontext_length=incontext, guidance_scale=FLOW_GUIDANCE, num_steps=FLOW_STEPS,
                                    disable_progress=True, scenario="other_seg").float().cpu()

    with torch.no_grad():
        lat = infer(torch.randn(1, t, 64, generator=gen), 0, noise)
        for h in handles:
            h.remove()
        ctx = lat[:, :, -FLOW_INCONTEXT:]
        true2 = torch.cat([ctx.permute(0, 2, 1), torch.randn(1, t - FLOW_INCONTEXT, 64, generator=gen)], 1)
        noise2 = torch.randn(1, t, 64, generator=gen)
        lat2 = infer(true2, FLOW_INCONTEXT, noise2)
    tensors = {
        "flow.codes_vocal": cv.reshape(-1).to(torch.int32), "flow.codes_bgm": cb.reshape(-1).to(torch.int32),
        "flow.noise": noise[0], "flow.est_in": taps["est_in"].reshape(-1, taps["est_in"].shape[-1]),
        "flow.est_t": taps["est_t"].reshape(1), "flow.est_v": taps["est_v"].reshape(-1, 64),
        "flow.latents": lat[0], "flow.incontext": ctx[0], "flow.noise2": noise2[0], "flow.latents2": lat2[0],
    }
    if args.flow_seconds > 0:
        n = int(round(args.flow_seconds * 25))
        av = torch.randint(0, 16384, (1, 1, n), generator=gen)
        ab = torch.randint(0, 16384, (1, 1, n), generator=gen)
        record.clear()
        with torch.no_grad(), no_autocast():
            wav = tango.code2sound([av, ab], prompt_vocal=None, prompt_bgm=None, guidance_scale=FLOW_GUIDANCE,
                                   num_steps=FLOW_STEPS, disable_progress=True, chunked=True, chunk_size=128)
        tensors.update({"audio.codes_vocal": av.reshape(-1).to(torch.int32),
                        "audio.codes_bgm": ab.reshape(-1).to(torch.int32),
                        "audio.noise": torch.cat([r.float().cpu() for r in record], 0),
                        "audio.wav": wav.float().cpu().reshape(2, -1)})
    meta = {"steps": FLOW_STEPS, "guidance": FLOW_GUIDANCE, "frames": t, "incontext": FLOW_INCONTEXT,
            "normfeat_counts": counts, "normfeat_frozen": frozen, "seed": args.seed, "flow_seconds": args.flow_seconds}
    save(tensors, out / "songgen_flow_ref.safetensors", meta)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--ckpt", default="songgeneration_base_new")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lm", action="store_true")
    ap.add_argument("--conditions", action="store_true", help="only the e2e conditions file (no generation)")
    ap.add_argument("--vae", action="store_true")
    ap.add_argument("--rvq", action="store_true")
    ap.add_argument("--flow", action="store_true")
    ap.add_argument("--steps", type=int, default=6, help="LM calls to record (call 0 is the prefill)")
    ap.add_argument("--seconds", type=float, default=2.0, help="generation length of the LM run")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--vae-frames", type=int, default=50)
    ap.add_argument("--rvq-frames", type=int, default=50)
    ap.add_argument("--flow-frames", type=int, default=1000, help="frames of the inference_codes fixtures (<= 1000)")
    ap.add_argument("--flow-seconds", type=float, default=0.0, help="> 0 adds a Tango.code2sound audio fixture")
    ap.add_argument("--lyrics", default="[intro-short] ; [verse] 你好世界.我们一起唱歌 ; [outro-short]")
    ap.add_argument("--description", default="female, pop, happy, piano and drums")
    args = ap.parse_args()
    if not (args.lm or args.conditions or args.vae or args.rvq or args.flow):
        args.lm = args.vae = args.rvq = args.flow = True
    args.repo, args.out = args.repo.resolve(), args.out.resolve()
    here = Path(__file__).resolve().parent
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != here]  # keep Tela's tools/ out of the imports
    os.chdir(args.repo)  # the release resolves ckpt/, conf/ and third_party/ relative to its root
    for p in (args.repo / "codeclm" / "tokenizer" / "Flow1dVAE", args.repo, args.repo / "codeclm" / "tokenizer",
              args.repo / "third_party" / "stable_audio_tools"):
        sys.path.insert(0, str(p))  # generate.sh's PYTHONPATH (+ stable_audio_tools for the VAE fixture)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = load_cfg(args.repo, args.ckpt)
    if args.vae:
        dump_vae(args, args.out)
    if args.rvq:
        dump_rvq(args, args.out)
    if args.flow:
        dump_flow(args, cfg, args.out)
    if args.lm or args.conditions:
        dump_lm(args, cfg, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
