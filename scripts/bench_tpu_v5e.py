"""Measure steady-state TPU throughput instead of compile-inclusive step time."""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PJRT_DEVICE", "TPU")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
import torch_xla
import torch_xla.core.xla_model as xm

from accelerator import memory_info
from config import GrowthConfig, ModelConfig
from model import InfiniteAdaptiveLM


def build(dim, layers, seq, batch, device):
    cfg = ModelConfig(
        vocab_size=256,
        d_model=dim,
        n_layers=layers,
        seq_len=seq,
        retrieval_window=seq,
        retrieval_head_dim=64 if dim >= 64 else 16,
        loop_min_steps=2,
        alpha_init=0.1,
    )
    model = InfiniteAdaptiveLM(cfg, GrowthConfig(max_layers=layers)).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)
    return model, opt


def run(model, opt, x, steps, label):
    times = []
    for _ in range(steps):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("xla", dtype=torch.bfloat16):
            out = model(x[:, :-1])
            loss = F.cross_entropy(out.logits.reshape(-1, 256), x[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        xm.mark_step()
        times.append(time.perf_counter() - t0)
    toks = x.shape[0] * (x.shape[1] - 1)
    best = min(times)
    print(f"[bench] {label}: {steps} steps, first={times[0]:.2f}s best={best:.2f}s "
          f"best_rate={toks / best:,.0f} tok/s mean_rate={toks * steps / sum(times):,.0f} tok/s")
    return toks / best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=7)
    ap.add_argument("--no-amp", action="store_true", help="plain bfloat16 params instead of autocast")
    ap.add_argument("--compile", action="store_true", help="wrap forward in torch.compile")
    args = ap.parse_args()

    device = xm.xla_device()
    print(f"[bench] torch={torch.__version__} xla={torch_xla.__version__} "
          f"hw={xm.xla_device_hw(device)} batch={args.batch_size} seq={args.seq_len} "
          f"amp={not args.no_amp} compile={args.compile}")

    model, opt = build(args.d_model, args.layers, args.seq_len, args.batch_size, device)
    if args.compile:
        model = torch.compile(model)
    x = torch.randint(0, 256, (args.batch_size, args.seq_len + 1), device=device)

    # Step 1 pays for compilation; measure the ones after it.
    run(model, opt, x, 1, "warmup")
    rate = run(model, opt, x, args.steps, "steady")
    info = memory_info(device)
    print(f"[bench] HBM used={info['allocated'] / 2**30:.2f}GB "
          f"limit={info['total'] / 2**30:.2f}GB rate={rate:,.0f} tok/s")


if __name__ == "__main__":
    main()
