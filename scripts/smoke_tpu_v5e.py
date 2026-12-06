#!/usr/bin/env python3
"""Pre-flight check for a single-chip TPU v5e (v5e-1, 16 GB HBM).

Run this once before the long job.  It compiles and executes the full
126M model for two optimizer steps so XLA compilation cost is visible.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PJRT_DEVICE", "TPU")

import torch
import torch.nn.functional as F
import torch_xla
import torch_xla.core.xla_model as xm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from accelerator import memory_info, to_cpu_tree
from config import GrowthConfig, ModelConfig
from model import InfiniteAdaptiveLM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="build the real 126M model")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--steps", type=int, default=2)
    args = ap.parse_args()

    device = xm.xla_device()
    hw = xm.xla_device_hw(device)
    print(f"[smoke] torch={torch.__version__} torch_xla={torch_xla.__version__}")
    print(f"[smoke] device={device} hardware={hw}")
    info = memory_info(device)
    print(f"[smoke] HBM limit={info['total'] / 2**30:.2f}GB used={info['allocated'] / 2**30:.2f}GB")
    assert str(device).startswith("xla"), device
    assert "TPU" in str(hw).upper(), f"not a TPU device: {hw}"
    assert torch.tensor([1.0], device=device, dtype=torch.bfloat16).dtype == torch.bfloat16

    if args.full:
        dim, layers = 1024, 7
        batch = args.batch_size or 8
        seq = args.seq_len or 256
    else:
        dim, layers = 256, 2
        batch = args.batch_size or 2
        seq = args.seq_len or 128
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
    print(f"[smoke] params={model.parameter_count():,}")

    x = torch.randint(0, 256, (batch, seq + 1), device=device)
    times = []
    for step in range(max(1, args.steps)):
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("xla", dtype=torch.bfloat16):
            out = model(x[:, :-1])
            loss = F.cross_entropy(out.logits.reshape(-1, 256), x[:, 1:].reshape(-1))
        assert torch.isfinite(loss), f"non-finite loss: {loss}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        xm.mark_step()
        times.append(time.time() - t0)
        print(f"[smoke] step {step + 1}: loss={float(loss):.4f} time={times[-1]:.2f}s")

    # Verify XLA state can be serialized without an XLA-tensor pickle error.
    cpu_state = to_cpu_tree(model.state_dict())
    assert all(t.device.type == "cpu" for t in cpu_state.values())
    print("[smoke] CPU checkpoint conversion: ok")
    info = memory_info(device)
    toks = batch * seq * max(1, args.steps)
    print(f"[smoke] peak-ish HBM used={info['allocated'] / 2**30:.2f}GB "
          f"limit={info['total'] / 2**30:.2f}GB")
    print(f"[smoke] {toks / max(sum(times), 1e-9):,.0f} tok/s over {max(1, args.steps)} steps")
    print("[smoke] TPU forward/backward/optimizer: ok")


if __name__ == "__main__":
    main()