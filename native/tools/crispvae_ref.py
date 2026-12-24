"""crispvae.py reference frames for tests/l1/crispvae_parity: decode one latent safetensors and save .npy.

    python crispvae_ref.py --crispvae-dir E:\\TelaModels\\crispvae --weights E:\\TelaModels\\crispvae\\minimax_h3_crispvae_bf16.safetensors \
        --latent E:\\TelaOut\\crispvae_ab\\s09_latent.safetensors --out E:\\TelaOut\\crispvae_ab\\s09_ref_u8.npy [--float --frames 17]

u8 (default) is decode_clip's [F,H,W,3] uint8; --float saves decode_latent's float32 [0,1] frames (first --frames only).
"""
import argparse
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crispvae-dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--latent", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--float", action="store_true")
    ap.add_argument("--frames", type=int, default=0)
    args = ap.parse_args()
    sys.path.insert(0, args.crispvae_dir)
    import crispvae

    tensors = load_file(args.latent)
    z = tensors["video"] if "video" in tensors else next(iter(tensors.values()))
    z = z.float().reshape(-1, *z.shape[-4:])[:1].cuda()
    model = crispvae.load_crispvae(args.weights, device="cuda")
    for warm in (True, False):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if args.float:
            frames = crispvae.decode_latent(model, z)[0]
        else:
            frames = model.decode_clip(z, out="u8_cpu")
        torch.cuda.synchronize()
        print(f"crispvae.py {'warmup' if warm else 'timed'} decode_ms={(time.perf_counter() - t0) * 1e3:.1f}", flush=True)
    arr = frames.numpy()
    if args.frames > 0:
        arr = arr[: args.frames]
    np.save(args.out, np.ascontiguousarray(arr.astype(np.float32 if args.float else np.uint8)))
    print(f"saved {args.out} shape={arr.shape} dtype={arr.dtype}")


if __name__ == "__main__":
    main()
