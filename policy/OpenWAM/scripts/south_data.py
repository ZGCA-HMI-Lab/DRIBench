"""Validate complete data, compute training-only stats, or inspect one sample."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openwam.dataloader.robotwin_south import SouthDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "check-data", "stats", "sample"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()
    ds = SouthDataset(os.environ["OPENWAM_DATASET"], os.environ["OPENWAM_STATS"],
                      seed=args.seed, val_fraction=args.val_fraction, load_stats=args.mode == "sample")
    print(f"South: {len(ds.splits['train'])} train, {len(ds.splits['val'])} validation episodes; {len(ds)} training windows")
    if args.mode == "stats":
        print(ds.compute_stats())
    elif args.mode == "sample":
        sample = ds[0]
        print({k: (tuple(v.shape) if hasattr(v, "shape") else len(v) if isinstance(v, list) else v)
               for k, v in sample.items()})
    else:
        if args.mode == "check":
            model = Path(os.environ["OPENWAM_VIDEO_MODEL"])
            for name in ("config.json", "Wan2.2_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth",
                         "diffusion_pytorch_model.safetensors.index.json", "google/umt5-xxl/tokenizer_config.json"):
                if not (model / name).is_file():
                    raise FileNotFoundError(model / name)
        for episode in ds.splits["train"] + ds.splits["val"]:
            parquet, videos = ds.paths(episode)
            for path in [parquet] + videos:
                if not path.is_file():
                    raise FileNotFoundError(path)
        print("South data files OK" + (f"; Wan assets: {model}" if args.mode == "check" else ""))


if __name__ == "__main__":
    main()
