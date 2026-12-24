#!/usr/bin/env python3
"""FP32 golden tensors for test_diffrhythm2_parity, produced by the real DiffRhythm 2 code (run on the model host).

The DiT goldens come from the upstream CFM.sample_block_cache itself, instrumented without changing its math:
  - torch.randn is served from a seeded CPU generator and every block's draw is recorded (`noise`),
  - torchdiffeq.odeint is wrapped to record each block's time grid (`times`) and sampled block (`block0`),
  - transformer.forward is wrapped to record the first velocity forward of blocks 0 and 1 for both CFG branches,
  - Tensor.half() returns the model dtype during sampling: sample_block_cache builds its text/cache time rows
    (exactly -1 and 1) with .half(), which an FP32 model cannot consume. The values are unchanged.
The vocoder goldens are one Generator.decoder forward over a chunk and Generator.decode_audio(overlap=5,
chunk_size=20) over the whole latent (the DiT's when it spans a chunk, else seeded noise).

Text ids come from --lyrics (upstream parse_lyrics + CNENTokenizer, needs the g2p stack) or --text-ids, else a
fixed structure/phone list. The style vector comes from --style-text (MuQ-MuLan, needs muq) or a seeded unit vector.
TF32 is disabled; --device cpu (default) matches the ACE Music references.

  python tools/dump_diffrhythm2_parity.py --root D:\\MusicModels\\DiffRhythm2 ^
      --out D:\\MusicModels\\dr2_tela\\diffrhythm2_ref.safetensors --seconds 6 --steps 16 --cfg 2.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TOOL_VERSION = "dump_diffrhythm2_parity/1"
DEFAULT_IDS = [500, 511, 503, 511, 24, 57, 13, 88, 31, 102, 7, 66, 511, 504, 511, 45, 19, 73, 120, 9, 38, 511]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def text_ids(args) -> list[int]:
    if args.lyrics:
        import inference as upstream

        upstream.lrc_tokenizer = upstream.CNENTokenizer()
        return sum(upstream.parse_lyrics(Path(args.lyrics).read_text(encoding="utf-8")), [])
    if args.text_ids:
        return [int(x) for x in args.text_ids.split(",") if x.strip()]
    return list(DEFAULT_IDS)


def style_vector(args, device):
    import torch

    if args.style_text:
        from muq import MuQMuLan

        mulan = MuQMuLan.from_pretrained("OpenMuQ/MuQ-MuLan-large", cache_dir=str(args.root / "ckpt"))
        mulan = mulan.to(device).eval()
        with torch.no_grad():
            return mulan(texts=[args.style_text]).squeeze(0).float().cpu()
    g = torch.Generator().manual_seed(args.seed + 1)
    v = torch.randn(512, generator=g, dtype=torch.float32)
    return v / v.norm()


class Instrument:
    """Seeded randn, odeint and forward recording around one sample_block_cache call."""

    def __init__(self, model, cfm_module, seed: int, dtype):
        import torch

        self.torch, self.model, self.cfm_module, self.dtype = torch, model, cfm_module, dtype
        self.gen = torch.Generator().manual_seed(seed)
        self.noise, self.times, self.blocks, self.calls = [], [], [], []

    def __enter__(self):
        torch = self.torch
        self.real_randn, self.real_odeint = torch.randn, self.cfm_module.odeint
        self.real_forward = self.model.transformer.forward
        self.own_half = "half" in torch.Tensor.__dict__
        self.real_half = torch.Tensor.__dict__.get("half")

        def randn(*size, device=None, dtype=None, **_):
            t = self.real_randn(*size, generator=self.gen, dtype=torch.float32)
            self.noise.append(t.clone())
            return t.to(device=device, dtype=dtype or torch.float32)

        def odeint(fn, y0, t, **kw):
            out = self.real_odeint(fn, y0, t, **kw)
            self.times.append(t.detach().float().cpu().clone())
            self.blocks.append(out[-1].detach().float().cpu().clone())
            return out

        def forward(*a, **kw):
            out = self.real_forward(*a, **kw)
            cache = kw.get("past_key_value")
            self.calls.append({"text": bool(cache.is_cache_text), "store": bool(cache.is_storage_cache),
                               "uncond": bool((kw["style_prompt"] == 0).all()),
                               "time": float(kw["time"].reshape(-1)[0]),
                               "out": out[0].detach().float().cpu().clone()})
            return out

        torch.randn = randn
        self.cfm_module.odeint = odeint
        self.model.transformer.forward = forward
        if self.dtype != torch.float16:
            dtype = self.dtype
            torch.Tensor.half = lambda t, *a, **k: t.to(dtype)
        return self

    def __exit__(self, *exc):
        torch = self.torch
        torch.randn = self.real_randn
        self.cfm_module.odeint = self.real_odeint
        self.model.transformer.forward = self.real_forward
        if self.own_half:
            torch.Tensor.half = self.real_half
        elif "half" in torch.Tensor.__dict__:
            del torch.Tensor.half
        return False


def velocity_calls(calls, steps: int, blocks: int):
    fn = [c for c in calls if not c["text"] and not c["store"]]
    per_block = 2 * (steps - 1)
    if len(fn) != per_block * blocks:
        sys.exit(f"expected {per_block * blocks} velocity forwards for {blocks} blocks, saw {len(fn)}")
    picked = []
    for b in range(min(blocks, 2)):
        cond, uncond = fn[b * per_block], fn[b * per_block + 1]
        if cond["uncond"] or not uncond["uncond"]:
            sys.exit(f"block {b}: forward order is not (cond, uncond)")
        picked.append((cond["out"], uncond["out"]))
    return picked


def dump_dit(args, device, out: dict, meta: dict):
    import torch
    from safetensors.torch import load_file

    import diffrhythm2.cfm as cfm_module
    from diffrhythm2.backbones.dit import DiT

    cfg = json.loads((args.root / "ckpt" / "config.json").read_text(encoding="utf-8"))
    cfg["use_flex_attn"] = False  # inference.prepare_model
    model = cfm_module.CFM(transformer=DiT(**cfg), num_channels=cfg["mel_dim"], block_size=cfg["block_size"])
    ckpt = args.root / "ckpt" / "model.safetensors"
    model.load_state_dict(load_file(str(ckpt)))
    model = model.to(device).float().eval()
    meta["dit_sha256"] = sha256(ckpt)

    ids = text_ids(args)
    if not ids:
        sys.exit("empty text ids")
    style = style_vector(args, device)
    frames = int(args.seconds * 5)
    text = torch.tensor(ids, dtype=torch.long, device=device)
    with Instrument(model, cfm_module, args.seed, torch.float32) as ins, torch.inference_mode():
        latent = model.sample_block_cache(text=text.unsqueeze(0), duration=frames,
                                          style_prompt=style.to(device).unsqueeze(0), steps=args.steps,
                                          cfg_strength=args.cfg, process_bar=False)
    blocks = len(ins.blocks)
    picked = velocity_calls(ins.calls, args.steps, blocks)
    bs, mel = cfg["block_size"], cfg["mel_dim"]
    out["text_ids"] = torch.tensor(ids, dtype=torch.int64)
    out["style"] = style.float().contiguous()
    out["max_frames"] = torch.tensor([frames], dtype=torch.int64)
    out["steps"] = torch.tensor([args.steps], dtype=torch.int64)
    out["cfg_strength"] = torch.tensor([args.cfg], dtype=torch.float32)
    out["times"] = ins.times[0].contiguous()
    out["noise"] = torch.stack([n.reshape(bs, mel) for n in ins.noise]).contiguous()
    out["velocity_b0_cond"], out["velocity_b0_uncond"] = (t.reshape(bs, mel).contiguous() for t in picked[0])
    out["block0"] = ins.blocks[0].reshape(bs, mel).contiguous()
    if len(picked) > 1:
        out["velocity_b1_cond"], out["velocity_b1_uncond"] = (t.reshape(bs, mel).contiguous() for t in picked[1])
    lat = latent.detach().float().cpu().reshape(-1, mel).contiguous()
    out["latent"] = lat
    print(f"[dit] text={len(ids)} frames={frames} blocks={blocks} latent_frames={lat.shape[0]} steps={args.steps}")
    return lat


def dump_vocoder(args, device, out: dict, meta: dict, latent):
    import torch

    from bigvgan.model import Generator

    ckpt, conf = args.root / "ckpt" / "decoder.bin", args.root / "ckpt" / "decoder.json"
    dec = Generator(str(conf), str(ckpt)).to(device).float().eval()
    meta["vocoder_sha256"] = sha256(ckpt)
    chunk = 20
    if latent is None or latent.shape[0] < chunk:
        g = torch.Generator().manual_seed(args.seed + 2)
        latent = torch.randn(args.voc_frames, 64, generator=g, dtype=torch.float32)
    with torch.inference_mode():
        x = latent.T.unsqueeze(0).to(device)
        one = dec.decoder(x[:, :, :chunk]).float().cpu().reshape(-1)
        wav = dec.decode_audio(x, overlap=5, chunk_size=chunk).float().cpu().reshape(-1)
    out["voc_chunk_latent"] = latent[:chunk].contiguous()
    out["voc_chunk_wav"] = one.contiguous()
    out["voc_latent"] = latent.contiguous()
    out["voc_wav"] = wav.contiguous()
    print(f"[vocoder] latent_frames={latent.shape[0]} samples={wav.numel()} peak={wav.abs().max().item():.4f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path, help="DiffRhythm2 checkout holding ckpt/ and the sources")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lyrics")
    ap.add_argument("--text-ids")
    ap.add_argument("--style-text")
    ap.add_argument("--voc-frames", type=int, default=30)
    ap.add_argument("--skip-dit", action="store_true")
    ap.add_argument("--skip-vocoder", action="store_true")
    args = ap.parse_args()
    if args.steps < 2 or args.cfg < 1e-5:
        sys.exit("the goldens need steps >= 2 and cfg >= 1e-5 (both CFG branches run)")
    if args.voc_frames < 20:
        sys.exit("--voc-frames must cover one 20-frame chunk")

    sys.path.insert(0, str(args.root))
    import torch
    from safetensors.torch import save_file

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    out, meta = {}, {"tool": TOOL_VERSION, "torch": torch.__version__, "device": str(device), "seed": str(args.seed)}
    latent = None if args.skip_dit else dump_dit(args, device, out, meta)
    if not args.skip_vocoder:
        dump_vocoder(args, device, out, meta, latent)
    if not out:
        sys.exit("nothing to dump")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in out.items()}, str(args.out), metadata=meta)
    print(f"wrote {args.out} ({len(out)} tensors) sha256={sha256(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
