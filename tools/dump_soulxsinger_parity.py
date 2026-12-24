#!/usr/bin/env python3
"""Golden FP32 tensors from the SoulX-Singer PyTorch reference, for Tela's numerical parity tests.

Run on Win3090 on the CPU (FP32, TF32 off) next to D:\\MusicModels\\SoulX-Singer. Two modes:

  rmvpe    Runs the repo's own RMVPE (the module defining E2E + mel2hidden, found by search; --impl builtin uses the
           RVC reference below instead) on a clip and writes rmvpe.audio [N] (16 kHz), rmvpe.mel [T, 128],
           rmvpe.hidden [T, 360], rmvpe.f0 [T], rmvpe.threshold [1]. Read by test_soulxsinger_parity.

  capture  Runs any repo entry script (the SVC inference CLI) under a global forward hook and writes the inputs and
           outputs of the first --max-calls calls of every module class matching --match, as <Class>.<call>.in.<i> /
           .kw.<name> / .out.<i>, with a JSON call index in the metadata. These are the per-stage goldens for the DiT,
           vocoder and content encoder ports.

  python tools/dump_soulxsinger_parity.py rmvpe --root D:\\MusicModels\\SoulX-Singer --rmvpe D:\\MusicModels\\SoulX-Singer\\<path>\\rmvpe.pt
      --out D:\\MusicModels\\tela\\soulxsinger\\soulxsinger_ref.safetensors [--wav vocal.wav] [--impl auto|repo|builtin]
  python tools/dump_soulxsinger_parity.py capture --root D:\\MusicModels\\SoulX-Singer --entry <svc entry .py>
      --out D:\\MusicModels\\tela\\soulxsinger\\svc_capture.safetensors [--match "DiT|Encoder|Vocoder|BigVGAN"]
      -- <entry args, e.g. --device cpu ...>
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import random
import re
import runpy
import sys
from pathlib import Path

SAMPLE_RATE = 16000


def deterministic(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def synthetic_clip(seconds: float = 4.0):
    """A sung-like tone: 0.5 s silence, a 220 -> 330 Hz glide with 5.5 Hz vibrato and 8 harmonics, 0.5 s silence."""
    import numpy as np

    rng = np.random.RandomState(0)
    n = int(seconds * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    f0 = 220.0 * (1.5 ** (t / seconds)) * (1.0 + 0.01 * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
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


# ---- capture ------------------------------------------------------------------------------------------------------


def dump_capture(args, entry_args: list[str]) -> int:
    import torch
    from safetensors.torch import save_file

    deterministic(args.seed)
    match = re.compile(args.match)
    budget = int(args.max_mb * (1 << 20))
    tensors: dict = {}
    index: list = []
    calls: dict = {}
    used = [0]

    def keep(key: str, value) -> None:
        if isinstance(value, torch.Tensor):
            t = value.detach().cpu()
            t = (t.float() if t.is_floating_point() else t).contiguous().clone()
            if used[0] + t.numel() * t.element_size() > budget:
                return
            used[0] += t.numel() * t.element_size()
            tensors[key] = t
        elif isinstance(value, (list, tuple)):
            for i, v in enumerate(value):
                keep(f"{key}.{i}", v)
        elif isinstance(value, dict):
            for k, v in value.items():
                keep(f"{key}.{k}", v)
        elif isinstance(value, (int, float, bool)):
            tensors[key] = torch.tensor([float(value)], dtype=torch.float32)

    def hook(module, inputs, output, kwargs=None):
        name = type(module).__name__
        if not match.search(name):
            return
        call = calls.get(name, 0)
        if call >= args.max_calls:
            return
        calls[name] = call + 1
        base = f"{name}.{call}"
        for i, x in enumerate(inputs):
            keep(f"{base}.in.{i}", x)
        for k, v in (kwargs or {}).items():
            keep(f"{base}.kw.{k}", v)
        keep(f"{base}.out", output)
        index.append({"key": base, "class": name, "params": int(sum(p.numel() for p in module.parameters())),
                      "module": type(module).__module__})

    register = torch.nn.modules.module.register_module_forward_hook
    if "with_kwargs" in inspect.signature(register).parameters:
        handle = register(lambda m, a, kw, o: hook(m, a, o, kw), with_kwargs=True)
    else:  # older torch: positional inputs only
        handle = register(lambda m, a, o: hook(m, a, o))
    root = Path(args.root)
    entry = Path(args.entry) if Path(args.entry).is_absolute() else root / args.entry
    sys.path.insert(0, str(root))
    sys.argv = [str(entry)] + entry_args
    cwd = os.getcwd()
    os.chdir(root)
    try:
        runpy.run_path(str(entry), run_name="__main__")
    except SystemExit as e:
        if e.code not in (0, None):
            raise
    finally:
        os.chdir(cwd)
        handle.remove()
    if not tensors:
        sys.exit(f"capture: no module matching {args.match!r} ran")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata={"index": json.dumps(index), "entry": str(entry), "argv": json.dumps(entry_args)})
    print(f"capture {len(index)} calls, {len(tensors)} tensors, {used[0] / (1 << 20):.1f} MiB -> {out}")
    for item in index:
        print(f"  {item['key']:40s} params={item['params']:>12,d} {item['module']}")
    return 0


def main() -> int:
    argv = sys.argv[1:]
    entry_args: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, entry_args = argv[:cut], argv[cut + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("rmvpe")
    r.add_argument("--root", required=True)
    r.add_argument("--rmvpe", required=True, help="rmvpe.pt")
    r.add_argument("--out", required=True)
    r.add_argument("--wav", help="clip to analyse (default: a deterministic synthetic sung tone)")
    r.add_argument("--impl", choices=("auto", "repo", "builtin"), default="auto")
    r.add_argument("--impl-file", help="the repo's RMVPE module when search finds several")
    r.add_argument("--threshold", type=float, default=0.03)
    r.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("capture")
    c.add_argument("--root", required=True)
    c.add_argument("--entry", required=True, help="repo inference script (relative to --root or absolute)")
    c.add_argument("--out", required=True)
    c.add_argument("--match", default=r"DiT|Encoder|Decoder|Vocoder|BigVGAN|HiFi|Vocos|Generator|RMVPE|E2E|Whisper|Hubert")
    c.add_argument("--max-calls", type=int, default=2)
    c.add_argument("--max-mb", type=float, default=2048.0)
    c.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    return dump_rmvpe(args) if args.command == "rmvpe" else dump_capture(args, entry_args)


if __name__ == "__main__":
    sys.exit(main())
