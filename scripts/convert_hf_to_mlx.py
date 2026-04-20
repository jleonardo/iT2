#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Hugging Face model directory to MLX format")
    parser.add_argument("--hf-path", required=True, help="Path to local HF checkpoint")
    parser.add_argument("--mlx-path", required=True, help="Output path for MLX checkpoint")
    args = parser.parse_args()

    cmd = [
        "python",
        "-m",
        "mlx_vlm.convert",
        "--hf-path",
        args.hf_path,
        "--mlx-path",
        args.mlx_path,
    ]

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
