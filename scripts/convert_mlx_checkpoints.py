from __future__ import annotations

import argparse
from pathlib import Path

from mlx_conan.convert import convert_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert pinned Conan inference checkpoints to an immutable MLX bundle.")
    parser.add_argument("--conan", type=Path, required=True)
    parser.add_argument("--emformer", type=Path, required=True)
    parser.add_argument("--hifigan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    generation = convert_bundle(args.conan, args.emformer, args.hifigan, args.output_dir)
    print(generation)


if __name__ == "__main__":
    main()
