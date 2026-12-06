"""A plain causal transformer baseline for the same streaming byte stream.

The point of this file is honesty: every claim about the TTT / PNE model
needs a like-for-like reference trained on exactly the same windows with the
same optimiser budget.  ``BaselineLM`` is a standard pre-LN GPT block stack -
no fast weights, no loops, no growth - and it is deliberately small.

Usage::

    python baseline.py --dataset synthetic --steps 2000 --batch-size 16
    python baseline.py --dataset memory    --steps 2000 --batch-size 16 --seq-len 128
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from accelerator import autocast_context, mark_step, to_cpu_tree
from config import TrainConfig, resolve_device
from trainer_one_pass import build_stream


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("d_model must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        shape = (b, t, self.heads, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        if q.device.type == "xla":
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            mask = torch.ones((t, t), dtype=torch.bool, device=q.device).tril()
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            out = torch.matmul(torch.softmax(scores, dim=-1), v)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(b, t, d)
        return self.proj(out)


class BaselineBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float) -> None:
        super().__init__()
        hidden = int(round(mlp_ratio * dim))
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.w2(F.gelu(self.w1(self.norm2(x))))
        return x


class BaselineLM(nn.Module):
    """Vanilla decoder-only transformer: the reference implementation."""

    def __init__(self, vocab_size: int = 256, d_model: int = 256, n_layers: int = 4,
                 heads: int = 4, mlp_ratio: float = 4.0, seq_len: int = 256,
                 max_seq_len: int = 2048) -> None:
        super().__init__()
        self.cfg = {
            "vocab_size": vocab_size, "d_model": d_model, "n_layers": n_layers,
            "heads": heads, "mlp_ratio": mlp_ratio, "seq_len": seq_len,
        }
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [BaselineBlock(d_model, heads, mlp_ratio) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight  # tied, as in GPT-2
        self.apply(self._init)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)[None]
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.norm(x))

    def parameter_count(self) -> int:
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
        return total


def train_baseline(cfg: TrainConfig, heads: int = 4, mlp_ratio: float = 4.0) -> str:
    device = torch.device(resolve_device(cfg.device))
    torch.manual_seed(cfg.seed)
    model = BaselineLM(
        d_model=cfg.model.d_model, n_layers=cfg.model.n_layers, heads=heads,
        mlp_ratio=mlp_ratio, seq_len=cfg.seq_len,
    ).to(device)
    print(f"[baseline] {model.parameter_count():,} params | d={cfg.model.d_model} "
          f"L={cfg.model.n_layers} H={heads} | device {device}")

    stream = build_stream(cfg)
    loader = DataLoader(stream, batch_size=cfg.batch_size, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            betas=tuple(cfg.betas), weight_decay=cfg.weight_decay)
    total = max(1, cfg.max_steps)
    warmup = max(1, min(cfg.warmup_steps, total // 10 or 1))

    def lr_at(step: int) -> float:
        if step < warmup:
            return cfg.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cos)

    use_amp = cfg.use_amp and device.type in ("cuda", "xla")
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16
    if device.type == "xla":
        amp_dtype = torch.bfloat16
    start = time.time()
    model.train()
    running = None
    it = iter(loader)
    for step in range(total):
        batch = next(it).to(device)
        x, y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        with autocast_context(device, amp_dtype, use_amp):
            logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        mark_step(device)
        running = float(loss.detach()) if running is None else 0.98 * running + 0.02 * float(loss.detach())
        if (step + 1) % max(1, cfg.log_every) == 0 or step == 0:
            print(f"  step {step + 1:5d} | loss {running:.4f} | lr {lr_at(step):.2e} | {time.time() - start:6.1f}s")

    os.makedirs(cfg.out_dir, exist_ok=True)
    path = os.path.join(cfg.out_dir, "final.pt")
    torch.save({"model": to_cpu_tree(model.state_dict()), "cfg": model.cfg, "step": total,
                "loss": running, "dataset": cfg.dataset,
                "seq_len": cfg.seq_len, "batch_size": cfg.batch_size}, path)
    with open(os.path.join(cfg.out_dir, "run_summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"steps": total, "params": model.parameter_count(),
                   "dataset": cfg.dataset, "final_loss": running,
                   "elapsed_sec": time.time() - start}, fh, indent=2)
    print(f"[baseline] final loss {running:.4f} in {time.time() - start:.1f}s -> {path}")
    return path


def load_baseline(path: str, device: str = "auto") -> BaselineLM:
    dev = resolve_device(device)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = BaselineLM(**payload["cfg"])
    model.load_state_dict(payload["model"])
    model.to(dev)
    model.eval()
    return model


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Vanilla causal transformer baseline")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--dataset", choices=["synthetic", "memory", "hf"], default="synthetic")
    p.add_argument("--hf-dataset", default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--mlp-ratio", type=float, default=4.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--memory-fill", type=int, default=32)
    p.add_argument("--memory-answer-len", type=int, default=8)
    p.add_argument("--out-dir", default="runs/baseline")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--no-amp", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cfg = TrainConfig(
        lr=args.lr, batch_size=args.batch_size, seq_len=args.seq_len,
        max_steps=args.steps, dataset=args.dataset, hf_dataset=args.hf_dataset,
        device=args.device, out_dir=args.out_dir, seed=args.seed,
        warmup_steps=args.warmup_steps, log_every=args.log_every,
        use_amp=not args.no_amp, memory_fill=args.memory_fill,
        memory_answer_len=args.memory_answer_len,
    )
    cfg.model.d_model = args.d_model
    cfg.model.n_layers = args.layers
    train_baseline(cfg, heads=args.heads, mlp_ratio=args.mlp_ratio)


if __name__ == "__main__":
    main()