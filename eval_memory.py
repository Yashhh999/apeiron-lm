"""Answer-position evaluation for the in-context copy task.

The copy task is the only setting in this repo where "does the architecture
actually use its context?" has a crisp numeric answer: the model must emit
VALUE after ? having seen the same bytes ~40 positions earlier.  A
context-free model sits at log(26) = 3.26 nats / 3.8% accuracy.

    python eval_memory.py --ttt runs/memory_ttt_a02/final.pt --baseline runs/baseline_memory/final.pt
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from accelerator import autocast_context, mark_step
from baseline import load_baseline
from config import resolve_device
from sample import load_model
from trainer_one_pass import MemoryTaskStream


@torch.no_grad()
def evaluate(model, seq_len, batches, batch_size, device, is_ttt, seed=9999):
    model.eval()
    stream = MemoryTaskStream(seq_len, seed=seed)
    loader = DataLoader(stream, batch_size=batch_size, drop_last=True)
    positions = stream.answer_positions(seq_len)
    mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    mask[positions] = True

    total_ce = 0.0
    total_tokens = 0
    ans_ce = 0.0
    ans_tokens = 0
    ans_correct = 0
    it = iter(loader)
    for _ in range(batches):
        batch = next(it).to(device)
        x, y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
        with autocast_context(device, torch.bfloat16, str(device) != "cpu"):
            if is_ttt:
                logits = model(x).logits
            else:
                logits = model(x)
        mark_step(device)
        logits = logits.float()
        flat = logits.reshape(-1, logits.shape[-1])
        flat_y = y.reshape(-1)
        total_ce += float(F.cross_entropy(flat, flat_y, reduction="sum"))
        total_tokens += flat_y.numel()
        sel = logits[:, mask, :].reshape(-1, logits.shape[-1])
        sel_y = y[:, mask].reshape(-1)
        ans_ce += float(F.cross_entropy(sel, sel_y, reduction="sum"))
        ans_tokens += sel_y.numel()
        ans_correct += int((sel.argmax(-1) == sel_y).sum())
    return {
        "ce": total_ce / max(1, total_tokens),
        "answer_ce": ans_ce / max(1, ans_tokens),
        "answer_acc": ans_correct / max(1, ans_tokens),
        "tokens": total_tokens,
    }


def build_arg_parser():
    p = argparse.ArgumentParser(description="Evaluate copy-task answer accuracy")
    p.add_argument("--ttt", default=None)
    p.add_argument("--baseline", default=None)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--batches", type=int, default=32)
    p.add_argument("--device", default="auto")
    return p


def main():
    args = build_arg_parser().parse_args()
    device = resolve_device(args.device)
    rows = []
    if args.ttt:
        model, _, _ = load_model(args.ttt, device)
        rows.append(("TTT + PNE", evaluate(model, args.seq_len, args.batches,
                                          args.batch_size, device, True)))
    if args.baseline:
        model = load_baseline(args.baseline, device)
        rows.append(("transformer", evaluate(model, args.seq_len, args.batches,
                                            args.batch_size, device, False)))
    header = "%-12s %9s %12s %13s" % ("model", "CE(all)", "CE(answer)", "acc(answer)")
    print(header)
    for name, r in rows:
        ce = r["ce"]
        ac = r["answer_ce"]
        aa = r["answer_acc"]
        print("%-12s %9.4f %12.4f %13.3f" % (name, ce, ac, aa))
    print()
    print("reference: uniform-over-26 answer CE = %.4f, acc = 0.038" % math.log(26.0))


if __name__ == "__main__":
    main()