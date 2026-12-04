#!/usr/bin/env python3
"""Lightweight decoupled conditioning extractor for Tela LongCat-Video-Avatar.

Extracts:
  - audio_emb: [T_vid, 5, 5, 1280] BF16 via Whisper-large-v3 encoder ONLY (<0.5s, 1.58 GiB)
  - text_emb:  [512, 4096] BF16 + text_mask [512] INT32 via UMT5-XXL FP8 (cached by prompt SHA256)
  - init_noise (optional): [16, T_lat, H_lat, W_lat] FP32 from torch.Generator(seed) for exact parity

Writes a tiny (~5 MiB) .safetensors file consumed directly by `tela longcat --cond`.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import pyloudnorm as pyln
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


def extract_whisper_audio_emb(
    audio_path: str,
    whisper_dir: str,
    num_frames: int,
    fps: int = 25,
    sample_rate: int = 16000,
    device: str = "cuda",
) -> torch.Tensor:
    """Matches pipeline_longcat_video_avatar.py:106-182 + audio_window=5 expansion."""
    from transformers import WhisperFeatureExtractor, WhisperModel

    t0 = time.perf_counter()
    speech, sr = librosa.load(audio_path, sr=sample_rate)
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(speech)
    if math.isfinite(loudness):
        speech = pyln.normalize.loudness(speech, loudness, -23.0)
        peak = float(np.max(np.abs(speech)))
        if peak > 1.0:
            speech = speech / peak

    # Pad or trim speech to cover num_frames at fps
    target_samples = int(math.ceil(num_frames / float(fps) * sample_rate))
    if len(speech) < target_samples:
        speech = np.pad(speech, (0, target_samples - len(speech)), mode="constant")

    feat_ext = WhisperFeatureExtractor.from_pretrained(whisper_dir)
    model = WhisperModel.from_pretrained(whisper_dir, torch_dtype=torch.float16).encoder.to(device).eval()

    chunk_samples = 30 * sample_rate
    all_layers = []
    with torch.no_grad():
        for start in range(0, len(speech), chunk_samples):
            chunk = speech[start : start + chunk_samples]
            inputs = feat_ext(chunk, sampling_rate=sample_rate, return_tensors="pt")
            feats = inputs.input_features.to(device=device, dtype=torch.float16)
            out = model(feats, output_hidden_states=True)
            hs = out.hidden_states  # tuple of 33 tensors [1, 1500, 1280]
            # Valid frames in this 30s chunk at 50Hz
            n_50hz = min(1500, int(math.ceil(len(chunk) / float(sample_rate) * 50.0)))
            g0 = torch.stack(hs[0:8], dim=0).mean(dim=0)[:, :n_50hz, :]
            g1 = torch.stack(hs[8:16], dim=0).mean(dim=0)[:, :n_50hz, :]
            g2 = torch.stack(hs[16:24], dim=0).mean(dim=0)[:, :n_50hz, :]
            g3 = torch.stack(hs[24:32], dim=0).mean(dim=0)[:, :n_50hz, :]
            g4 = hs[32][:, :n_50hz, :]
            stacked = torch.stack([g0, g1, g2, g3, g4], dim=2).squeeze(0)  # [n_50hz, 5, 1280]
            all_layers.append(stacked.float().cpu())

    del model
    torch.cuda.empty_cache()

    full_50hz = torch.cat(all_layers, dim=0)  # [T_50, 5, 1280]
    # Trim to exact 2 * num_frames (50Hz -> 25Hz via linear interpolation)
    need_50 = num_frames * 2
    if full_50hz.shape[0] < need_50:
        pad = torch.zeros((need_50 - full_50hz.shape[0], 5, 1280), dtype=torch.float32)
        full_50hz = torch.cat([full_50hz, pad], dim=0)
    else:
        full_50hz = full_50hz[:need_50]

    # Interpolate [5, 1280, need_50] -> [5, 1280, num_frames] -> [num_frames, 5, 1280]
    x = full_50hz.permute(1, 2, 0).reshape(5 * 1280, 1, need_50)
    x = F.interpolate(x, size=num_frames, mode="linear", align_corners=True)
    emb_25hz = x.reshape(5, 1280, num_frames).permute(2, 0, 1).contiguous()  # [T_vid, 5, 1280]

    # Build 5-frame sliding window [T_vid, 5, 5, 1280] (pad 2 frames on each side by edge/zero)
    pad_l = emb_25hz[:1].repeat(2, 1, 1)
    pad_r = emb_25hz[-1:].repeat(2, 1, 1)
    padded = torch.cat([pad_l, emb_25hz, pad_r], dim=0)
    windows = torch.stack([padded[i : i + 5] for i in range(num_frames)], dim=0)  # [T_vid, 5, 5, 1280]
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"[longcat_extract_cond] whisper encoder extracted {tuple(windows.shape)} in {dt:.1f} ms", file=sys.stderr)
    return windows.to(torch.bfloat16).contiguous()


def extract_umt5_text_emb(
    prompt: str,
    comfy_root: str,
    umt5_path: str,
    cache_dir: Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract [512, 4096] BF16 + [512] INT32 mask using ComfyUI's UMT5-XXL FP8 loader (with disk cache)."""
    key = hashlib.sha256(f"umt5_v1:{prompt}".encode("utf-8")).hexdigest()[:16]
    cache_file = (cache_dir / f"umt5_{key}.safetensors") if cache_dir else None
    if cache_file and cache_file.exists():
        cached = load_file(str(cache_file))
        print(f"[longcat_extract_cond] umt5 cache hit: {cache_file}", file=sys.stderr)
        return cached["text_emb"], cached["text_mask"]

    t0 = time.perf_counter()
    if comfy_root and comfy_root not in sys.path:
        sys.path.insert(0, comfy_root)
    import comfy.sd  # type: ignore

    clip = comfy.sd.load_clip(
        ckpt_paths=[umt5_path],
        clip_type=comfy.sd.CLIPType.WAN,
        model_options={"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")},
    )
    tokens = clip.tokenize(prompt)
    cond, _ = clip.encode_from_tokens(tokens, return_pooled=True)
    # cond is [1, L, 4096] -> pad/truncate to 512
    seq = cond[0]
    L = min(seq.shape[0], 512)
    text_emb = torch.zeros((512, 4096), dtype=torch.bfloat16)
    text_mask = torch.zeros((512,), dtype=torch.int32)
    text_emb[:L] = seq[:L].to(torch.bfloat16)
    text_mask[:L] = 1
    del clip
    torch.cuda.empty_cache()

    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        save_file({"text_emb": text_emb, "text_mask": text_mask}, str(cache_file))
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"[longcat_extract_cond] umt5 extracted L={L} in {dt:.1f} ms", file=sys.stderr)
    return text_emb, text_mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True, help="Driving WAV path")
    ap.add_argument("--prompt", default="A person speaking naturally to the camera, realistic lighting, clear facial expressions.")
    ap.add_argument("--whisper-dir", default=r"D:\LongCatAvatar\weights\LongCat-Video-Avatar-1.5\whisper-large-v3")
    ap.add_argument("--umt5", default=r"E:\ComfyUI_Official\resources\models\text_encoders\umt5_xxl_fp8_e4m3fn_scaled.safetensors")
    ap.add_argument("--comfy-root", default=r"D:\LongCatAvatar\ComfyUI")
    ap.add_argument("--cache-dir", default=r"E:\TelaRuntime\cache\longcat_text")
    ap.add_argument("--frames", type=int, default=93)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=832)
    ap.add_argument("--seed", type=int, default=-1, help="If >=0, also save PyTorch init_noise for seed parity")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    audio_emb = extract_whisper_audio_emb(args.audio, args.whisper_dir, args.frames)
    text_emb, text_mask = extract_umt5_text_emb(
        args.prompt, args.comfy_root, args.umt5, Path(args.cache_dir) if args.cache_dir else None
    )

    tensors = {
        "audio_emb": audio_emb,
        "text_emb": text_emb,
        "text_mask": text_mask,
    }
    if args.seed >= 0:
        T_lat = 1 + (args.frames - 1) // 4
        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        noise = torch.randn((16, T_lat, args.height // 8, args.width // 8), generator=gen, dtype=torch.float32)
        tensors["init_noise"] = noise.contiguous()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, args.output)
    print(f"[longcat_extract_cond] wrote {args.output} ({os.path.getsize(args.output)/1024:.1f} KiB)", file=sys.stderr)


if __name__ == "__main__":
    main()
