r"""Load a trained checkpoint and sample from it.

The model is byte-level, so any UTF-8 text is a valid prompt.  The checkpoint
is replayed through its recorded width/depth growth events before the state
dict is loaded, so the final grown architecture is reconstructed exactly.

Examples:
    python sample.py --prompt-file prompt.txt --max-new-tokens 160
    python sample.py                      # interactive, one line per prompt
    python sample.py --prompt "def fib(n):\n" --temperature 0.5 --top-k 20
"""

import argparse
import os
import sys
import torch

from accelerator import autocast_context
from config import GrowthConfig, ModelConfig, TrainConfig, resolve_device
from model import InfiniteAdaptiveLM


def load_model(path: str, device: str):
    if not os.path.exists(path):
        raise SystemExit(f"checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    d = ckpt["config"]
    train_cfg = TrainConfig(
        **{k: v for k, v in d.items() if k not in ("model", "growth")},
        model=ModelConfig(**d["model"]),
        growth=GrowthConfig(**d["growth"]),
    )
    model = InfiniteAdaptiveLM(train_cfg.model, train_cfg.growth)
    for event in ckpt.get("growth_events", []):
        action = event.get("action")
        if action == "width":
            ok = model.widen_model(int(event["new"]["d_model"]))
        elif action == "depth":
            ok = model.add_layer()
        else:
            continue
        if not ok:
            raise RuntimeError(f"could not replay growth event: {event}")
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt, train_cfg


def make_autocast(device: str):
    return autocast_context(device, torch.bfloat16, True)


def sample_once(model, prompt: str, args, device: str):
    raw = prompt.encode("utf-8")
    if not raw:
        raw = b"\n"
    ids = torch.tensor(list(raw), dtype=torch.long, device=device)[None]
    with torch.no_grad(), make_autocast(device):
        tokens, scores = model.generate(
            ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
    full = bytes(tokens[0].tolist())
    continuation = full[len(raw):]
    text = continuation if args.continuation_only else full
    return text.decode("utf-8", errors="replace"), scores


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=os.path.join("runs", "gpu_full_b16", "final.pt"))
    ap.add_argument("--prompt", default=None, help="prompt text; \\n and \\t escapes are expanded")
    ap.add_argument("--prompt-file", default=None, help="read the prompt from a UTF-8 file")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "tpu", "xla", "cuda", "cpu"])
    ap.add_argument("--continuation-only", action="store_true", help="hide the prompt in the output")
    ap.add_argument("--show-critic", action="store_true", help="print the mean critic score")
    args = ap.parse_args()

    device = resolve_device(args.device)

    torch.manual_seed(args.seed)
    model, ckpt, _ = load_model(args.checkpoint, device)
    print(
        f"[loaded] {args.checkpoint} | step {ckpt.get('step')} | "
        f"{model.parameter_count():,} params | d_model {model.d_model} | "
        f"{len(model.base_blocks)} layers | device {device}",
        file=sys.stderr,
    )

    prompt = None
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as fh:
            prompt = fh.read()
    elif args.prompt is not None:
        prompt = args.prompt.replace("\\n", "\n").replace("\\t", "\t")

    if prompt is not None:
        text, scores = sample_once(model, prompt, args, device)
        print(text)
        if args.show_critic and scores:
            print(f"\n[critic mean {sum(scores) / len(scores):.3f}]", file=sys.stderr)
        return 0

    print("Interactive byte-level sampling. Type a prompt; an empty line quits.", file=sys.stderr)
    print("Use \\n for a newline inside the prompt.", file=sys.stderr)
    while True:
        try:
            line = input(">>> ")
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            break
        if not line.strip():
            break
        text, scores = sample_once(model, line.replace("\\n", "\n"), args, device)
        print(text)
        if args.show_critic and scores:
            print(f"[critic mean {sum(scores) / len(scores):.3f}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())