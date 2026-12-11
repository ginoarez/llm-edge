#!/usr/bin/env python3
"""Create a memory-limited Ollama model from an existing one.

Usage:
    python limit_model.py --from-model <tag> --name <new-tag> --num-ctx 8192 --build
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from recommender.ollama_modelfile import build_modelfile, gpu_layers_for


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-model", required=True, help="Existing Ollama model tag")
    ap.add_argument("--name", default=None, help="New model tag (default: <name>:8k)")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--num-gpu", type=int, default=None, help="Layers on GPU (default: auto)")
    ap.add_argument("--num-thread", type=int, default=6)
    ap.add_argument("--model-gb", type=float, default=3.1, help="Model weight size in GB")
    ap.add_argument("--vram-gb", type=float, default=8.0)
    ap.add_argument("--out", default=None, help="Write Modelfile to this path")
    ap.add_argument("--build", action="store_true", help="Run 'ollama create'")
    args = ap.parse_args()

    name = args.name or f"{args.from_model.split(':')[0].split('/')[-1]}:{args.num_ctx // 1024}k"
    num_gpu = args.num_gpu
    if num_gpu is None:
        num_gpu = gpu_layers_for(args.vram_gb, args.model_gb)

    content = build_modelfile(
        base_model=args.from_model,
        num_ctx=args.num_ctx,
        num_gpu=num_gpu,
        num_thread=args.num_thread,
    )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(content)
        print(f"Wrote {args.out}")

    if args.build:
        proc = subprocess.run(
            ["ollama", "create", name, "-f", "-"],
            input=content,
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            sys.exit(proc.returncode)
        print(f"Built {name} (num_ctx={args.num_ctx}, num_gpu={num_gpu})")
    else:
        print(content)


if __name__ == "__main__":
    main()
