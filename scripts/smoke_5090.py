#!/usr/bin/env python3
"""Pre-flight checks for the RTX 5090 (sm_120) run."""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import GrowthConfig, ModelConfig
from model import InfiniteAdaptiveLM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--full', action='store_true', help='build the real 126M model')
    ap.add_argument('--batch-size', type=int, default=None)
    ap.add_argument('--seq-len', type=int, default=None)
    ap.add_argument('--allow-old-gpu', action='store_true', help='local plumbing check only')
    args = ap.parse_args()

    assert torch.cuda.is_available(), 'CUDA is unavailable'
    cap = torch.cuda.get_device_capability(0)
    print(f'[smoke] torch={torch.__version__} cuda={torch.version.cuda}')
    print(f'[smoke] gpu={torch.cuda.get_device_name(0)} capability={cap}')
    if not args.allow_old_gpu:
        assert cap[0] >= 12, 'expected a Blackwell / sm_120 GPU'
    assert torch.cuda.is_bf16_supported(), 'bf16 is required for the 5090 run'
    torch.backends.cuda.matmul.allow_tf32 = True

    # Exercise the exact SDPA mask path used by retrieval (bool mask: True = keep).
    q = torch.randn(2, 4, 8, 16, device='cuda', dtype=torch.bfloat16)
    mask = torch.ones(8, 8, device='cuda', dtype=torch.bool).tril()
    attn = F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
    assert torch.isfinite(attn).all(), 'SDPA bool-mask path failed'
    print('[smoke] SDPA causal bool mask: ok')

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
    )
    model = InfiniteAdaptiveLM(cfg, GrowthConfig(max_layers=layers)).cuda().train()
    print(f'[smoke] params={model.parameter_count():,}')

    x = torch.randint(0, 256, (batch, seq + 1), device='cuda')
    torch.cuda.synchronize()
    start = time.time()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = model(x[:, :-1])
        loss = F.cross_entropy(out.logits.reshape(-1, 256), x[:, 1:].reshape(-1))
    assert torch.isfinite(loss), f'non-finite loss: {loss}'
    loss.backward()
    torch.cuda.synchronize()
    elapsed = time.time() - start
    peak = torch.cuda.max_memory_allocated() / 2**30
    toks = batch * seq
    print(f'[smoke] loss={float(loss):.4f} step={elapsed:.2f}s peak={peak:.2f}GB')
    print(f'[smoke] throughput~{toks / max(elapsed, 1e-6):,.0f} tok/s (single step)')
    print('[smoke] backward: ok')


if __name__ == '__main__':
    main()