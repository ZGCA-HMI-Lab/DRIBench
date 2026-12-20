"""Check contracts, compute training statistics, or decode a real data sample."""
import json
import os
import sys
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from fastwam.datasets.lerobot.south_dataset import validate_south_dataset
from fastwam.utils import misc


def main():
    mode, *overrides = sys.argv[1:]
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "configs")):
        cfg = compose(config_name="train", overrides=["task=robotwin_south", *overrides])
    for dataset in cfg.data.train.dataset_dirs:
        info = validate_south_dataset(dataset)
        print(f"Dataset OK: {dataset}: {info['total_episodes']} episodes, {info['total_frames']} frames")
    import fastwam
    if Path(fastwam.__file__).resolve() != root / "src/fastwam/__init__.py":
        raise RuntimeError(f"Wrong FastWAM source: {fastwam.__file__}")
    print(f"Source OK: {fastwam.__file__}")
    if mode == "check":
        model_root = Path(os.environ["FASTWAM_MODEL_ROOT"])
        required = [
            model_root / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors",
            model_root / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors",
            model_root / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/spiece.model",
            Path(cfg.model.action_dit_pretrained_path),
        ]
        dit_dir = model_root / "Wan-AI/Wan2.2-TI2V-5B"
        index = json.loads((dit_dir / "diffusion_pytorch_model.safetensors.index.json").read_text())
        required.extend(dit_dir / name for name in set(index["weight_map"].values()))
        for path in required:
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing local model asset: {path}")
        print(f"Local model assets OK: {model_root} (downloads disabled)")
        return
    work_dir = Path(cfg.output_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    misc.register_work_dir(work_dir)
    node = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))
    node.use_text_embed_cache = False
    if mode == "stats":
        node.pretrained_norm_stats = None
    dataset = instantiate(node)
    if mode == "stats":
        print(f"Statistics: {work_dir / 'dataset_stats.json'}")
        return
    if mode != "sample":
        raise ValueError(f"Unknown mode: {mode}")
    sample = dataset[0]
    shapes = {k: list(v.shape) for k, v in sample.items() if isinstance(v, torch.Tensor)}
    assert shapes["video"] == [3, 9, 384, 320], shapes
    assert shapes["action"] == [32, 14], shapes
    assert shapes["proprio"] == [32, 14], shapes
    assert all(torch.isfinite(v).all() for v in sample.values() if isinstance(v, torch.Tensor))
    print(json.dumps({"shapes": shapes, "prompt": sample["prompt"]}, indent=2))


if __name__ == "__main__":
    main()
