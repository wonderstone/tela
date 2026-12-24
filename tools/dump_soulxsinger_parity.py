#!/usr/bin/env python3
"""Golden FP32 tensors from the SoulX-Singer PyTorch reference, for Tela's numerical parity tests.

Run on Win3090 on the CPU (FP32, TF32 off) next to D:\\MusicModels\\SoulX-Singer. Two modes, both read by
test_soulxsinger_parity:

  rmvpe  The repo's RMVPE (preprocess/tools/f0_extraction.py: RMVPE(model_path, is_half=False); --impl builtin uses the
         RVC reference below instead) on a 16 kHz clip: rmvpe.audio [N], rmvpe.mel [T, 128], rmvpe.hidden [T, 360],
         rmvpe.f0 [T], rmvpe.threshold [1].

  svc    The repo's SVC model (cli/inference_svc.build_model on model-svc.pt + soulxsinger/config/soulxsinger.yaml,
         Whisper from openai/whisper-base) running SoulXSingerSVC.infer on a prompt and a source of < 30 s, with every
         stage recorded: svc.prompt_wav / svc.target_wav [N] (24 kHz), svc.prompt_f0 / svc.target_f0 [F] (F0Extractor,
         rounded to FP32 before inference so both sides bin the same values), svc.prompt_mel [P, 128],
         svc.whisper_input.{0,1} [3000, 80] and svc.whisper_out.{0,1} [rows, 512] (prompt, source), svc.coarse [P + G],
         svc.features [P + G, 512], svc.cond [P + G, 1024] (cond_emb output), svc.est.{x,t,out} (the first
         conditioned diff_estimator call), svc.est_u.{x,out} (the first CFG call), svc.noise [G, 128], svc.mel_out
         [G, 128], svc.vocoder_out [G * 480], svc.audio [N_target], svc.{pitch_shift,steps,cfg} [1].

  python tools/dump_soulxsinger_parity.py rmvpe --root D:\\MusicModels\\SoulX-Singer
      --out D:\\MusicModels\\tela\\soulxsinger\\soulxsinger_ref.safetensors [--wav vocal.wav] [--impl auto|repo|builtin]
  python tools/dump_soulxsinger_parity.py svc --root D:\\MusicModels\\SoulX-Singer
      --out D:\\MusicModels\\tela\\soulxsinger\\svc_ref.safetensors [--prompt-wav p.wav --target-wav t.wav]
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import os
import random
import re
import sys
from pathlib import Path

SAMPLE_RATE = 16000
SVC_RATE = 24000
RMVPE_PATH = "pretrained_models/SoulX-Singer-Preprocess/rmvpe/rmvpe.pt"
RMVPE_MODULE = "preprocess/tools/f0_extraction.py"
SVC_MODEL = "pretrained_models/SoulX-Singer/model-svc.pt"
SVC_CONFIG = "soulxsinger/config/soulxsinger.yaml"


def deterministic(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def synthetic_clip(seconds: float = 4.0, rate: int = SAMPLE_RATE, base: float = 220.0, seed: int = 0):
    """A sung-like tone: 0.5 s silence, a base -> 1.5 base glide with 5.5 Hz vibrato and 8 harmonics, 0.5 s silence."""
    import numpy as np

    rng = np.random.RandomState(seed)
    n = int(seconds * rate)
    t = np.arange(n) / rate
    f0 = base * (1.5 ** (t / seconds)) * (1.0 + 0.01 * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(f0) / rate
    voice = sum((0.6 / k) * np.sin(k * phase) for k in range(1, 9))
    env = ((t > 0.5) & (t < seconds - 0.5)).astype(np.float64)
    env = np.convolve(env, np.hanning(801) / np.hanning(801).sum(), mode="same")
    x = 0.3 * voice * env + 1e-3 * rng.randn(n)
    return x.astype(np.float32)


def load_clip(path: str | None):
    import numpy as np

    if not path:
        return synthetic_clip()
    import librosa

    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return np.ascontiguousarray(audio, dtype=np.float32)


# ---- builtin RMVPE reference: RVC's E2E(4, 1, (2, 2)) + MelSpectrogram + RMVPE.decode -----------------------------


def builtin_rmvpe(model_path: str):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from librosa.filters import mel as librosa_mel

    class ConvBlockRes(nn.Module):
        def __init__(self, cin, cout, momentum=0.01):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout, momentum=momentum), nn.ReLU(),
                nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout, momentum=momentum), nn.ReLU())
            self.is_shortcut = cin != cout
            if self.is_shortcut:
                self.shortcut = nn.Conv2d(cin, cout, 1)

        def forward(self, x):
            return self.conv(x) + (self.shortcut(x) if self.is_shortcut else x)

    class ResEncoderBlock(nn.Module):
        def __init__(self, cin, cout, kernel_size, n_blocks):
            super().__init__()
            self.conv = nn.ModuleList([ConvBlockRes(cin, cout)] + [ConvBlockRes(cout, cout) for _ in range(n_blocks - 1)])
            self.kernel_size = kernel_size
            if kernel_size is not None:
                self.pool = nn.AvgPool2d(kernel_size=kernel_size)

        def forward(self, x):
            for c in self.conv:
                x = c(x)
            return (x, self.pool(x)) if self.kernel_size is not None else x

    class Encoder(nn.Module):
        def __init__(self, cin, size, n_enc, kernel_size, n_blocks, cout=16):
            super().__init__()
            self.bn = nn.BatchNorm2d(cin, momentum=0.01)
            self.layers = nn.ModuleList()
            for _ in range(n_enc):
                self.layers.append(ResEncoderBlock(cin, cout, kernel_size, n_blocks))
                cin, cout, size = cout, cout * 2, size // 2
            self.out_channel = cout

        def forward(self, x):
            skips = []
            x = self.bn(x)
            for layer in self.layers:
                t, x = layer(x)
                skips.append(t)
            return x, skips

    class Intermediate(nn.Module):
        def __init__(self, cin, cout, n_inters, n_blocks):
            super().__init__()
            self.layers = nn.ModuleList([ResEncoderBlock(cin, cout, None, n_blocks)] +
                                        [ResEncoderBlock(cout, cout, None, n_blocks) for _ in range(n_inters - 1)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    class ResDecoderBlock(nn.Module):
        def __init__(self, cin, cout, stride, n_blocks):
            super().__init__()
            pad = (0, 1) if stride == (1, 2) else (1, 1)
            self.conv1 = nn.Sequential(nn.ConvTranspose2d(cin, cout, 3, stride, 1, pad, bias=False),
                                       nn.BatchNorm2d(cout, momentum=0.01), nn.ReLU())
            self.conv2 = nn.ModuleList([ConvBlockRes(cout * 2, cout)] +
                                       [ConvBlockRes(cout, cout) for _ in range(n_blocks - 1)])

        def forward(self, x, skip):
            x = torch.cat((self.conv1(x), skip), dim=1)
            for c in self.conv2:
                x = c(x)
            return x

    class Decoder(nn.Module):
        def __init__(self, cin, n_dec, stride, n_blocks):
            super().__init__()
            self.layers = nn.ModuleList()
            for _ in range(n_dec):
                self.layers.append(ResDecoderBlock(cin, cin // 2, stride, n_blocks))
                cin //= 2

        def forward(self, x, skips):
            for i, layer in enumerate(self.layers):
                x = layer(x, skips[-1 - i])
            return x

    class DeepUnet(nn.Module):
        def __init__(self, kernel_size, n_blocks, en_de=5, inters=4, cin=1, en_out=16):
            super().__init__()
            self.encoder = Encoder(cin, 128, en_de, kernel_size, n_blocks, en_out)
            self.intermediate = Intermediate(self.encoder.out_channel // 2, self.encoder.out_channel, inters, n_blocks)
            self.decoder = Decoder(self.encoder.out_channel, en_de, kernel_size, n_blocks)

        def forward(self, x):
            x, skips = self.encoder(x)
            return self.decoder(self.intermediate(x), skips)

    class BiGRU(nn.Module):
        def __init__(self, fin, hidden, layers):
            super().__init__()
            self.gru = nn.GRU(fin, hidden, num_layers=layers, batch_first=True, bidirectional=True)

        def forward(self, x):
            return self.gru(x)[0]

    class E2E(nn.Module):
        def __init__(self, n_blocks, n_gru, kernel_size, en_out=16):
            super().__init__()
            self.unet = DeepUnet(kernel_size, n_blocks)
            self.cnn = nn.Conv2d(en_out, 3, 3, padding=1)
            self.fc = nn.Sequential(BiGRU(3 * 128, 256, n_gru), nn.Linear(512, 360), nn.Dropout(0.25), nn.Sigmoid())

        def forward(self, mel):
            mel = mel.transpose(-1, -2).unsqueeze(1)
            return self.fc(self.cnn(self.unet(mel)).transpose(1, 2).flatten(-2))

    class MelSpectrogram(nn.Module):
        def __init__(self):
            super().__init__()
            basis = librosa_mel(sr=SAMPLE_RATE, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True)
            self.register_buffer("mel_basis", torch.from_numpy(basis).float())

        def forward(self, audio, center=True):
            fft = torch.stft(audio, n_fft=1024, hop_length=160, win_length=1024, window=torch.hann_window(1024),
                             center=center, return_complex=True)
            magnitude = torch.sqrt(fft.real.pow(2) + fft.imag.pow(2))
            return torch.log(torch.clamp(torch.matmul(self.mel_basis, magnitude), min=1e-5))

    class Reference:
        def __init__(self):
            self.model = E2E(4, 1, (2, 2))
            self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
            self.model.eval()
            self.mel_extractor = MelSpectrogram()
            self.cents_mapping = np.pad(20 * np.arange(360) + 1997.3794084376191, (4, 4))

        def mel2hidden(self, mel):
            with torch.no_grad():
                n = mel.shape[-1]
                pad = 32 * ((n - 1) // 32 + 1) - n
                if pad > 0:
                    mel = F.pad(mel, (0, pad), mode="constant")
                return self.model(mel)[:, :n]

        def decode(self, hidden, thred=0.03):
            center = np.argmax(hidden, axis=1)
            salience = np.pad(hidden, ((0, 0), (4, 4)))
            center += 4
            rows = np.arange(hidden.shape[0])[:, None]
            idx = center[:, None] + np.arange(-4, 5)[None, :]
            s = salience[rows, idx]
            cents = (s * self.cents_mapping[idx]).sum(1) / s.sum(1)
            cents[salience.max(1) <= thred] = 0
            f0 = 10 * (2 ** (cents / 1200))
            f0[f0 == 10] = 0
            return f0

    return Reference()


# ---- repo RMVPE discovery -----------------------------------------------------------------------------------------


def find_repo_rmvpe(root: Path) -> Path | None:
    if (root / RMVPE_MODULE).is_file():
        return root / RMVPE_MODULE
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__", ".venv", "venv"}]
        for name in filenames:
            if name.endswith(".py"):
                path = Path(dirpath) / name
                text = path.read_text(encoding="utf-8", errors="replace")
                if "class E2E" in text and "mel2hidden" in text:
                    hits.append(path)
    if len(hits) > 1:
        sys.exit("rmvpe: several RMVPE modules found, pass --impl-file: " + ", ".join(map(str, hits)))
    return hits[0] if hits else None


def repo_rmvpe(module_path: Path, model_path: str, root: Path):
    sys.path[:0] = [str(root), str(module_path.parent)]
    spec = importlib.util.spec_from_file_location("soulx_rmvpe_ref", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    classes = [c for _, c in inspect.getmembers(module, inspect.isclass)
               if c.__module__ == module.__name__ and hasattr(c, "mel2hidden") and hasattr(c, "decode")]
    if len(classes) != 1:
        sys.exit(f"rmvpe: expected one class with mel2hidden + decode in {module_path}, found {classes}")
    cls = classes[0]
    attempts = ({"is_half": False, "device": "cpu"}, {"device": "cpu"}, {})
    for kwargs in attempts:
        try:
            obj = cls(model_path, **kwargs)
            break
        except TypeError:
            continue
    else:
        sys.exit(f"rmvpe: cannot construct {cls.__name__}(model_path, ...)")
    pad = "reflect" if re.search(r"mode\s*=\s*[\"']reflect", inspect.getsource(cls.mel2hidden)) else "constant"
    return obj, pad


def dump_rmvpe(args) -> int:
    import numpy as np
    import torch
    from safetensors.torch import save_file

    deterministic(args.seed)
    root = Path(args.root)
    args.rmvpe = str(Path(args.rmvpe) if Path(args.rmvpe).is_absolute() else root / args.rmvpe)
    if not Path(args.rmvpe).is_file():
        sys.exit(f"rmvpe: missing {args.rmvpe}")
    impl, pad = "builtin", "constant"
    ref = None
    if args.impl in ("auto", "repo"):
        module_path = Path(args.impl_file) if args.impl_file else find_repo_rmvpe(root)
        if module_path is None and args.impl == "repo":
            sys.exit(f"rmvpe: no module defining E2E + mel2hidden under {root}")
        if module_path is not None:
            ref, pad = repo_rmvpe(module_path, args.rmvpe, root)
            impl = f"repo:{module_path}"
    if ref is None:
        ref = builtin_rmvpe(args.rmvpe)
    if hasattr(ref, "model"):
        ref.model.float().eval().to("cpu")
    audio = load_clip(args.wav)
    with torch.no_grad():
        mel = ref.mel_extractor(torch.from_numpy(audio).float().unsqueeze(0), center=True)  # [1, 128, T]
        hidden = ref.mel2hidden(mel)  # [1, T, 360]
    hidden_np = hidden.squeeze(0).float().cpu().numpy()
    f0 = np.asarray(ref.decode(hidden_np, thred=args.threshold), dtype=np.float32)
    tensors = {
        "rmvpe.audio": torch.from_numpy(audio),
        "rmvpe.mel": mel.squeeze(0).transpose(0, 1).contiguous().float(),
        "rmvpe.hidden": torch.from_numpy(hidden_np).contiguous(),
        "rmvpe.f0": torch.from_numpy(f0).contiguous(),
        "rmvpe.threshold": torch.tensor([args.threshold], dtype=torch.float32),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata={"impl": impl, "frame_pad": pad, "wav": args.wav or "synthetic"})
    voiced = int((f0 > 0).sum())
    print(f"rmvpe impl={impl} frame_pad={pad} frames={f0.shape[0]} voiced={voiced} -> {out}")
    if pad != "constant":
        print("NOTE: convert with --rmvpe-frame-pad reflect so rmvpe/config.json matches this reference")
    return 0


# ---- svc ----------------------------------------------------------------------------------------------------------


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def svc_clip(path: str | None, seconds: float, base: float, seed: int, load_wav):
    """[1, N] at 24 kHz: the repo's load_wav (torchaudio + resample + mono mean) or a synthetic sung tone."""
    import torch

    if path:
        return load_wav(path, SVC_RATE).float()
    return torch.from_numpy(synthetic_clip(seconds, SVC_RATE, base, seed)).unsqueeze(0)


def dump_svc(args) -> int:
    import tempfile

    import numpy as np
    import soundfile as sf
    import torch
    from safetensors.torch import save_file

    deterministic(args.seed)
    root = Path(args.root).resolve()
    sys.path.insert(0, str(root))
    os.chdir(root)
    from cli.inference_svc import build_model
    from soulxsinger.utils.audio_utils import load_wav
    from soulxsinger.utils.file_utils import load_config

    config = load_config(args.config)
    model = build_model(args.model, config, device="cpu", use_fp16=False)
    model.eval()
    extractor = load_module(root / RMVPE_MODULE, "soulx_f0_extraction").F0Extractor(
        args.rmvpe, device="cpu", is_half=False, verbose=False)

    prompt = svc_clip(args.prompt_wav, 3.0, 196.0, 1, load_wav)
    target = svc_clip(args.target_wav, 4.0, 262.0, 2, load_wav)
    if target.shape[-1] >= 30 * SVC_RATE:
        sys.exit("svc: the source must be shorter than 30 s (one infer_segment)")
    f0s = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, wav in (("prompt", prompt), ("target", target)):
            path = Path(tmp) / f"{name}.wav"
            sf.write(str(path), wav.squeeze(0).numpy(), SVC_RATE, subtype="FLOAT")
            f0 = extractor.process(str(path), verbose=False).astype(np.float32).astype(np.float64)
            f0s.append(torch.from_numpy(f0).unsqueeze(0))
    pt_f0, gt_f0 = f0s

    rec: dict = {"whisper_in": [], "whisper_out": [], "est": [], "noise": [], "vocoder": [], "rd": None}
    enc = model.whisper_encoder
    encode = enc.encode

    def encode_hook(wav, sr):
        out = encode(wav, sr)
        rec["whisper_out"].append(out.detach().clone())
        return out

    enc.encode = encode_hook
    enc.model.encoder.register_forward_pre_hook(lambda m, a: rec["whisper_in"].append(a[0].detach().clone()))
    est = model.cfm_decoder.model.diff_estimator
    est.register_forward_hook(lambda m, a, o: rec["est"].append([x.detach().clone() for x in a[:3]] + [o.detach().clone()])
                              if len(rec["est"]) < 2 else None)
    model.vocoder.register_forward_hook(lambda m, a, o: rec["vocoder"].append((a[0].detach().clone(), o.detach().clone())))
    reverse = model.cfm_decoder.reverse_diffusion

    def reverse_hook(pt_mel, pt_inp, gt_inp, n_timesteps=32, cfg=1):
        out = reverse(pt_mel, pt_inp, gt_inp, n_timesteps=n_timesteps, cfg=cfg)
        rec["rd"] = (pt_mel.detach().clone(), torch.cat([pt_inp, gt_inp], 1).detach().clone(), out.detach().clone())
        return out

    model.cfm_decoder.reverse_diffusion = reverse_hook
    randn = torch.randn

    def randn_hook(*a, **kw):
        out = randn(*a, **kw)
        if out.dim() == 3 and out.shape[-1] == config.model.flow_matching.mel_dim:
            rec["noise"].append(out.detach().clone())
        return out

    torch.randn = randn_hook
    try:
        with torch.no_grad():
            pt_mel = model.mel(prompt)
            audio, shift = model.infer(prompt, target, pt_f0, gt_f0, auto_shift=False, pitch_shift=args.pitch_shift,
                                       n_steps=args.steps, cfg=args.cfg, use_fp16=False)
            p = pt_mel.shape[1]
            coarse = torch.cat([model.f0_to_coarse(pt_f0[:, :p]), model.f0_to_coarse(gt_f0, f0_shift=shift * 5)], 1)
    finally:
        torch.randn = randn
    if len(rec["whisper_out"]) != 2 or len(rec["est"]) != 2 or not rec["noise"] or rec["rd"] is None:
        sys.exit("svc: a stage did not run as expected (whisper x2, diff_estimator x2, noise, reverse_diffusion)")
    rd_mel, features, mel_out = rec["rd"]
    (x0, t0, cond0, out0), (xu, _, _, outu) = rec["est"]
    voc_in, voc_out = rec["vocoder"][0]
    f32 = lambda t: t.detach().float().contiguous()  # noqa: E731
    tensors = {
        "svc.prompt_wav": f32(prompt.squeeze(0)),
        "svc.target_wav": f32(target.squeeze(0)),
        "svc.prompt_f0": f32(pt_f0.squeeze(0)),
        "svc.target_f0": f32(gt_f0.squeeze(0)),
        "svc.prompt_mel": f32(pt_mel.squeeze(0)),
        "svc.coarse": f32(coarse.squeeze(0)),
        "svc.features": f32(features.squeeze(0)),
        "svc.cond": f32(cond0.squeeze(0)),
        "svc.est.x": f32(x0.squeeze(0)),
        "svc.est.t": f32(t0.reshape(-1)[:1]),
        "svc.est.out": f32(out0.squeeze(0)),
        "svc.est_u.x": f32(xu.squeeze(0)),
        "svc.est_u.out": f32(outu.squeeze(0)),
        "svc.noise": f32(rec["noise"][-1].squeeze(0)),
        "svc.mel_out": f32(mel_out.squeeze(0)),
        "svc.vocoder_out": f32(voc_out.reshape(-1)),
        "svc.audio": f32(audio.reshape(-1)),
        "svc.pitch_shift": torch.tensor([float(shift)]),
        "svc.steps": torch.tensor([float(args.steps)]),
        "svc.cfg": torch.tensor([float(args.cfg)]),
    }
    for i in range(2):
        tensors[f"svc.whisper_input.{i}"] = f32(rec["whisper_in"][i].squeeze(0).transpose(0, 1))
        tensors[f"svc.whisper_out.{i}"] = f32(rec["whisper_out"][i].squeeze(0))
    if not torch.equal(rd_mel, pt_mel) or not torch.equal(voc_in.transpose(1, 2)[0], mel_out[0]):
        sys.exit("svc: the recorded stage boundaries disagree (prompt mel or vocoder input)")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata={"model": str(args.model), "config": str(args.config),
                                           "prompt": args.prompt_wav or "synthetic", "target": args.target_wav or "synthetic"})
    print(f"svc prompt_frames={p} target_frames={gt_f0.shape[1]} shift={shift} steps={args.steps} cfg={args.cfg} -> {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("rmvpe")
    r.add_argument("--root", required=True)
    r.add_argument("--rmvpe", default=RMVPE_PATH, help="rmvpe.pt (relative to --root or absolute)")
    r.add_argument("--out", required=True)
    r.add_argument("--wav", help="clip to analyse (default: a deterministic synthetic sung tone)")
    r.add_argument("--impl", choices=("auto", "repo", "builtin"), default="auto")
    r.add_argument("--impl-file", help="the repo's RMVPE module (default " + RMVPE_MODULE + ")")
    r.add_argument("--threshold", type=float, default=0.03)
    r.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("svc")
    s.add_argument("--root", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--model", default=SVC_MODEL)
    s.add_argument("--config", default=SVC_CONFIG)
    s.add_argument("--rmvpe", default=RMVPE_PATH)
    s.add_argument("--prompt-wav", help="timbre prompt (default: a synthetic 3 s tone)")
    s.add_argument("--target-wav", help="source vocal, < 30 s (default: a synthetic 4 s tone)")
    s.add_argument("--pitch-shift", type=int, default=0)
    s.add_argument("--steps", type=int, default=32)
    s.add_argument("--cfg", type=float, default=3.0)
    s.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "svc":
        for name in ("prompt_wav", "target_wav"):
            value = getattr(args, name)
            if value:
                setattr(args, name, str(Path(value).resolve()))
        args.out = str(Path(args.out).resolve())
        return dump_svc(args)
    return dump_rmvpe(args)


if __name__ == "__main__":
    sys.exit(main())
