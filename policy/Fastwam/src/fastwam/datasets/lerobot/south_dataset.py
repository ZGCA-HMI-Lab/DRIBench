"""South robot contracts shared by training and deployment."""
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms import functional as TF

from .robot_video_dataset import RobotVideoDataset


def validate_south_dataset(root):
    root = Path(root)
    manifest = json.loads((root / "conversion_manifest.json").read_text())
    expected = {"status": "complete", "robot": "south_robot",
                "state_source": "joint_state", "action_offset": 1,
                "action_representation": "absolute_joint_targets"}
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"{root}: expected {key}={value!r}, got {manifest.get(key)!r}")
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v2.1" or info["fps"] != 30:
        raise ValueError("South configuration requires LeRobot v2.1 at 30 FPS")
    features = info["features"]
    for key in ("action", "observation.state"):
        if features[key]["shape"] != [14]:
            raise ValueError(f"Expected 14D {key}")
    for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
        if f"observation.images.{camera}" not in features:
            raise ValueError(f"Missing camera: {camera}")
    return info


class SouthRobotVideoDataset(RobotVideoDataset):
    def __init__(self, dataset_dirs, **kwargs):
        for root in dataset_dirs:
            validate_south_dataset(root)
        super().__init__(dataset_dirs=dataset_dirs, **kwargs)


def encode_south_observation(observation):
    """Require actual joint feedback, with no fallback to commanded targets."""
    state = np.asarray(observation["joint_state"]["vector"], dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError(f"Expected finite south joint_state vector (14,), got {state.shape}")
    result = dict(observation)
    # The upstream policy consumes joint_action as its proprio input. Only this
    # private view is remapped; the simulator's observation remains untouched.
    result["joint_action"] = {"vector": state}
    return result


def build_south_image(observation):
    """Match training's two resize stages and float image normalization."""
    images = []
    for name, size in (("head_camera", [256, 320]),
                       ("left_camera", [128, 160]),
                       ("right_camera", [128, 160])):
        rgb = np.asarray(observation["observation"][name]["rgb"])
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected uint8 HWC RGB for {name}")
        image = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).float() / 255.0
        image = TF.resize(image, [240, 320], antialias=True)
        images.append(TF.resize(image, size, antialias=True))
    return (torch.cat((images[0], torch.cat(images[1:], dim=-1)), dim=-2) * 2 - 1).unsqueeze(0)
