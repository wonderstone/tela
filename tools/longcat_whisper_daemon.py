#!/usr/bin/env python3
"""Warm Whisper-large-v3 Encoder + cached UMT5-FP8 micro-HTTP extractor (<0.3s audio extraction).

Listens on 127.0.0.1:18631 (configurable) and exposes:
  GET  /health
  POST /extract   {"audio": "...", "prompt": "...", "frames": 93, "output": "...safetensors", "seed": -1}
  POST /unload    unloads Whisper encoder from GPU
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import librosa
import numpy as np
import pyloudnorm as pyln
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import WhisperFeatureExtractor, WhisperModel


class ExtractorState:
    def __init__(self, whisper_dir: str, umt5_path: str, comfy_root: str, cache_dir: str, device: str):
        self.whisper_dir = whisper_dir
        self.umt5_path = umt5_path
        self.comfy_root = comfy_root
        self.cache_dir = Path(cache_dir)
        self.device = device
        self.feat_ext = None
        self.encoder = None

    def ensure_whisper(self):
        if self.encoder is None:
            t0 = time.perf_counter()
            self.feat_ext = WhisperFeatureExtractor.from_pretrained(self.whisper_dir)
            self.encoder = WhisperModel.from_pretrained(self.whisper_dir, dtype=torch.float16).encoder.to(self.device).eval()
            print(f"[whisper_daemon] loaded encoder in {(time.perf_counter()-t0)*1000:.1f} ms", file=sys.stderr, flush=True)

    def unload(self):
        if self.encoder is not None:
            del self.encoder
            self.encoder = None
            torch.cuda.empty_cache()

    def extract_audio(self, audio_path: str, num_frames: int, fps: int = 25, sr: int = 16000) -> tuple[torch.Tensor, float]:
        self.ensure_whisper()
        t0 = time.perf_counter()
        speech, _ = librosa.load(audio_path, sr=sr)
        meter = pyln.Meter(sr)
        loudness = meter.integrated_loudness(speech)
        if math.isfinite(loudness):
            speech = pyln.normalize.loudness(speech, loudness, -23.0)
            peak = float(np.max(np.abs(speech)))
            if peak > 1.0:
                speech = speech / peak

        target_samples = int(math.ceil(num_frames / float(fps) * sr))
        if len(speech) < target_samples:
            speech = np.pad(speech, (0, target_samples - len(speech)), mode="constant")

        chunk_samples = 30 * sr
        all_layers = []
        with torch.no_grad():
            for start in range(0, len(speech), chunk_samples):
                chunk = speech[start : start + chunk_samples]
                inputs = self.feat_ext(chunk, sampling_rate=sr, return_tensors="pt")
                feats = inputs.input_features.to(device=self.device, dtype=torch.float16)
                hs = self.encoder(feats, output_hidden_states=True).hidden_states
                n_50hz = min(1500, int(math.ceil(len(chunk) / float(sr) * 50.0)))
                g0 = torch.stack(hs[0:8], dim=0).mean(dim=0)[:, :n_50hz, :]
                g1 = torch.stack(hs[8:16], dim=0).mean(dim=0)[:, :n_50hz, :]
                g2 = torch.stack(hs[16:24], dim=0).mean(dim=0)[:, :n_50hz, :]
                g3 = torch.stack(hs[24:32], dim=0).mean(dim=0)[:, :n_50hz, :]
                g4 = hs[32][:, :n_50hz, :]
                stacked = torch.stack([g0, g1, g2, g3, g4], dim=2).squeeze(0)
                all_layers.append(stacked.float().cpu())

        full_50hz = torch.cat(all_layers, dim=0)
        need_50 = num_frames * 2
        if full_50hz.shape[0] < need_50:
            full_50hz = torch.cat([full_50hz, torch.zeros((need_50 - full_50hz.shape[0], 5, 1280))], dim=0)
        else:
            full_50hz = full_50hz[:need_50]

        x = full_50hz.permute(1, 2, 0).reshape(5 * 1280, 1, need_50)
        x = F.interpolate(x, size=num_frames, mode="linear", align_corners=True)
        emb_25hz = x.reshape(5, 1280, num_frames).permute(2, 0, 1).contiguous()
        padded = torch.cat([emb_25hz[:1].repeat(2, 1, 1), emb_25hz, emb_25hz[-1:].repeat(2, 1, 1)], dim=0)
        windows = torch.stack([padded[i : i + 5] for i in range(num_frames)], dim=0)
        return windows.to(torch.bfloat16).contiguous(), (time.perf_counter() - t0) * 1000.0

    def extract_text(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor, float, bool]:
        key = hashlib.sha256(f"umt5_v1:{prompt}".encode("utf-8")).hexdigest()[:16]
        cf = self.cache_dir / f"umt5_{key}.safetensors"
        if cf.exists():
            d = load_file(str(cf))
            return d["text_emb"], d["text_mask"], 0.0, True
        t0 = time.perf_counter()
        if self.comfy_root and self.comfy_root not in sys.path:
            sys.path.insert(0, self.comfy_root)
        import comfy.sd  # type: ignore

        clip = comfy.sd.load_clip(
            ckpt_paths=[self.umt5_path],
            clip_type=comfy.sd.CLIPType.WAN,
            model_options={"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")},
        )
        cond, _ = clip.encode_from_tokens(clip.tokenize(prompt), return_pooled=True)
        seq = cond[0]
        L = min(seq.shape[0], 512)
        text_emb = torch.zeros((512, 4096), dtype=torch.bfloat16)
        text_mask = torch.zeros((512,), dtype=torch.int32)
        text_emb[:L] = seq[:L].to(torch.bfloat16)
        text_mask[:L] = 1
        del clip
        cf.parent.mkdir(parents=True, exist_ok=True)
        save_file({"text_emb": text_emb, "text_mask": text_mask}, str(cf))
        return text_emb, text_mask, (time.perf_counter() - t0) * 1000.0, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18631)
    ap.add_argument("--whisper-dir", default=r"D:\LongCatAvatar\weights\LongCat-Video-Avatar-1.5\whisper-large-v3")
    ap.add_argument("--umt5", default=r"E:\ComfyUI_Official\resources\models\text_encoders\umt5_xxl_fp8_e4m3fn_scaled.safetensors")
    ap.add_argument("--comfy-root", default=r"D:\LongCatAvatar\ComfyUI")
    ap.add_argument("--cache-dir", default=r"E:\TelaRuntime\cache\longcat_text")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    state = ExtractorState(args.whisper_dir, args.umt5, args.comfy_root, args.cache_dir, args.device)
    state.ensure_whisper()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "loaded": state.encoder is not None, "device": state.device})
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            try:
                if self.path == "/unload":
                    state.unload()
                    self._send(200, {"ok": True, "unloaded": True})
                elif self.path == "/extract":
                    frames = int(body.get("frames", 93))
                    audio_emb, aud_ms = state.extract_audio(body["audio"], frames)
                    text_emb, text_mask, txt_ms, txt_hit = state.extract_text(body.get("prompt", ""))
                    tensors = {"audio_emb": audio_emb, "text_emb": text_emb, "text_mask": text_mask}
                    seed = int(body.get("seed", -1))
                    if seed >= 0:
                        T_lat = 1 + (frames - 1) // 4
                        gen = torch.Generator(device="cpu").manual_seed(seed)
                        tensors["init_noise"] = torch.randn(
                            (16, T_lat, int(body.get("height", 832)) // 8, int(body.get("width", 480)) // 8),
                            generator=gen, dtype=torch.float32,
                        ).contiguous()
                    out = Path(body["output"])
                    out.parent.mkdir(parents=True, exist_ok=True)
                    save_file(tensors, str(out))
                    self._send(200, {
                        "ok": True, "output": str(out),
                        "audio_ms": aud_ms, "text_ms": txt_ms, "text_cache_hit": txt_hit,
                    })
                else:
                    self._send(404, {"ok": False, "error": "not found"})
            except Exception as exc:
                self._send(500, {"ok": False, "error": str(exc)})

        def log_message(self, fmt, *a):
            pass

    srv = HTTPServer((args.host, args.port), Handler)
    print(f"[whisper_daemon] listening on {args.host}:{args.port}", file=sys.stderr, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
