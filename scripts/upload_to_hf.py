#!/usr/bin/env python3
"""Upload the source snapshot (and optionally checkpoints) to a HF model repo."""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


DEFAULT_REPO = 'Yashhh999/Apeiron'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default=DEFAULT_REPO)
    ap.add_argument('--root', default='.')
    ap.add_argument('--include-checkpoints', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    token = os.environ.get('HF_TOKEN')
    if not token:
        raise SystemExit('set HF_TOKEN in the environment (never pass it on the command line)')

    root = Path(args.root).resolve()
    api = HfApi(token=token)
    api.create_repo(args.repo, repo_type='model', private=True, exist_ok=True)

    ignore = [
        '.git/**', '.venv/**', '**/__pycache__/**', '**/*.pyc',
        'runs/**', 'tb/**', '**/*.pt', '**/*.pth', '**/*.jsonl',
        '.pytest_cache/**', 'node_modules/**',
    ]
    if not args.include_checkpoints:
        ignore.append('**/*.pt')

    if args.dry_run:
        for p in sorted(root.rglob('*')):
            if p.is_file() and not any(p.match(g) for g in ignore):
                print(p.relative_to(root))
        return

    api.upload_folder(
        repo_id=args.repo,
        repo_type='model',
        folder_path=str(root),
        ignore_patterns=ignore,
        commit_message='Apeiron: retrieval-augmented TTT + looped PNE snapshot',
    )
    print(f'[hf] uploaded to https://huggingface.co/{args.repo}')


if __name__ == '__main__':
    main()