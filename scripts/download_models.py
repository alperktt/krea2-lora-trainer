#!/usr/bin/env python3
"""Download training-only model assets for Krea 2 LoRA Trainer.

By default this downloads only the Krea 2 RAW/Base transformer checkpoint used
for LoRA training. Text encoder and VAE are downloaded lazily by Transformers /
Diffusers from their upstream repos.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

DEFAULT_REPO = "AlperKTS/krea2-lora-trainer-assets"
DEFAULT_FILENAME = "raw.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO, help="HF repo containing training assets")
    ap.add_argument("--filename", default=DEFAULT_FILENAME, help="File in repo to download")
    ap.add_argument("--out-dir", default="models", help="Local directory to store checkpoints")
    ap.add_argument("--local-name", default="raw.safetensors", help="Local filename/symlink name")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / args.local_name
    if target.exists():
        print(target)
        return

    downloaded = hf_hub_download(
        repo_id=args.repo,
        filename=args.filename,
        local_dir=str(out_dir),
        local_dir_use_symlinks=False,
    )
    downloaded = Path(downloaded)
    if downloaded.name != target.name:
        target.write_bytes(downloaded.read_bytes())
    print(target)


if __name__ == "__main__":
    main()
