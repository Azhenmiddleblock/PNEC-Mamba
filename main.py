import argparse
import ctypes
import os
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train or evaluate PNEC-Mamba.")
    parser.add_argument("--mode", choices=("train", "test"), default="train")
    parser.add_argument("--dataset", choices=("UP", "Houston", "HanChuan", "all"), required=True)
    parser.add_argument("--seeds", default="202501", help="Comma-separated training seeds, or all.")
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=root / "checkpoints")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override the dataset training epochs (default: 300 for each dataset).")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    try:
        seeds = ([202501, 202502, 202503, 202504, 202505, 202506, 202507, 202508, 202509, 2025010]
                 if args.seeds == "all" else [int(s.strip()) for s in args.seeds.split(",")])
        if not seeds or any(s < 0 or s >= 2 ** 32 for s in seeds):
            raise ValueError
    except ValueError:
        parser.error("--seeds must be all or comma-separated nonnegative integers below 2**32.")
    if len(set(seeds)) != len(seeds):
        parser.error("--seeds must not contain duplicates.")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.checkpoint and (args.mode != "test" or args.dataset == "all" or len(seeds) != 1):
        parser.error("--checkpoint requires test mode, one dataset and one seed.")
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
        except (AttributeError, OSError):
            pass
    from pnec.engine import run
    datasets = ("UP", "Houston", "HanChuan") if args.dataset == "all" else (args.dataset,)
    for dataset in datasets:
        run(dataset, args.mode, seeds, args.data_dir, args.split_dir, args.output_dir,
            args.checkpoint, args.epochs, args.device)


if __name__ == "__main__":
    main()
