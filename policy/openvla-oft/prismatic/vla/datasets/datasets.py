"""
datasets.py

Lightweight PyTorch Dataset Definition for wrapping RLDS TFDS Pipeline; just defines transform from RLDS default
format to OpenVLA, IterableDataset shim.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Tuple, Type, TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, IterableDataset
from transformers import PreTrainedTokenizerBase

if TYPE_CHECKING:
    from prismatic.models.backbones.llm.prompting import PromptBuilder
    from prismatic.models.backbones.vision import ImageTransform
from prismatic.util.data_utils import tree_map
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.constants import ACTION_DIM, ACTION_PROPRIO_NORMALIZATION_TYPE, ACTION_TOKEN_BEGIN_IDX, IGNORE_INDEX, NUM_ACTIONS_CHUNK, PROPRIO_DIM, STOP_INDEX

import random

@dataclass
class RLDSBatchTransform:
    action_tokenizer: ActionTokenizer
    base_tokenizer: PreTrainedTokenizerBase
    image_transform: ImageTransform
    prompt_builder_fn: Type[PromptBuilder]
    predict_stop_token: bool = True
    use_wrist_image: bool = False
    use_proprio: bool = False

    def __call__(self, rlds_batch: Dict[str, Any]) -> Dict[str, Any]:
        """Converts a RLDS batch to the format expected by the OpenVLA collator/models."""
        dataset_name, current_action = rlds_batch["dataset_name"], rlds_batch["action"][0]
        img = Image.fromarray(rlds_batch["observation"]["image_primary"][0])
        # lang = rlds_batch["task"]["language_instruction"].decode().lower()
        instr = rlds_batch["task"]["language_instruction"]

        # 如果是 np.ndarray 或 list/tuple，随机选一个
        if isinstance(instr, (np.ndarray, list, tuple)):
            instr = random.choice(instr)

        # 如果是 bytes 类型，则 decode 成字符串
        if isinstance(instr, bytes):
            instr = instr.decode("utf-8")

        # 最后转换为小写（保证是 str）
        assert isinstance(instr, str), f"Unexpected type for language_instruction: {type(instr)}"
        lang = instr.lower()
        actions = rlds_batch["action"]

        # Construct Chat-based Prompt =>> Input is default query + language instruction, output are the action tokens
        prompt_builder = self.prompt_builder_fn("openvla")

        # Get future action chunk
        future_actions = rlds_batch["action"][1:]
        future_actions_string = ''.join(self.action_tokenizer(future_actions))

        # Get action chunk string
        current_action_string = self.action_tokenizer(current_action)
        action_chunk_string = current_action_string + future_actions_string
        # Supervision covers one token per action dimension, not the decoded string's character count.
        action_chunk_len = actions.size

        conversation = [
            {"from": "human", "value": f"What action should the robot take to {lang}?"},
            {"from": "gpt", "value": action_chunk_string},
        ]
        for turn in conversation:
            prompt_builder.add_turn(turn["from"], turn["value"])

        # Tokenize (w/ `base_tokenizer`)
        input_ids = self.base_tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
        labels = list(input_ids)

        # Tensorize =>> Run Image Transform to get `pixel_values` =>> Return
        #   =>> IMPORTANT :: IF WE'RE USING HF LLM.forward(..., labels=labels), SHIFTING HAPPENS _INSIDE_ MODEL!
        input_ids, labels = torch.tensor(input_ids), torch.tensor(labels)
        pixel_values = self.image_transform(img)

        # [CRITICAL] We do not want to take the loss for anything but the predicted action tokens!
        labels[: -(action_chunk_len + 1)] = IGNORE_INDEX
        if not self.predict_stop_token:
            labels[-1] = IGNORE_INDEX

        return_dict = dict(pixel_values=pixel_values, input_ids=input_ids, labels=labels, dataset_name=dataset_name, actions=actions)

        # Add additional inputs
        if self.use_wrist_image:
            all_wrist_pixels = []
            for k in rlds_batch["observation"].keys():
                if "wrist" in k:
                    img_wrist = Image.fromarray(rlds_batch["observation"][k][0])
                    pixel_values_wrist = self.image_transform(img_wrist)
                    all_wrist_pixels.append(pixel_values_wrist)
            return_dict["pixel_values_wrist"] = torch.cat(all_wrist_pixels, dim=0)
        if self.use_proprio and "proprio" in rlds_batch["observation"]:
            proprio = rlds_batch["observation"]["proprio"]
            return_dict["proprio"] = proprio

        return return_dict


class RLDSDataset(IterableDataset):
    def __init__(
        self,
        data_root_dir: Path,
        data_mix: str,
        batch_transform: RLDSBatchTransform,
        resize_resolution: Tuple[int, int],
        shuffle_buffer_size: int = 256_000,
        train: bool = True,
        image_aug: bool = False,
    ) -> None:
        """Lightweight wrapper around RLDS TFDS Pipeline for use with PyTorch/OpenVLA Data Loaders."""
        from prismatic.vla.datasets.rlds.oxe import OXE_NAMED_MIXTURES, get_oxe_dataset_kwargs_and_weights
        self.data_root_dir, self.data_mix, self.batch_transform = data_root_dir, data_mix, batch_transform

        # Configure RLDS Dataset(s)
        if self.data_mix in OXE_NAMED_MIXTURES:
            mixture_spec = OXE_NAMED_MIXTURES[self.data_mix]
        else:
            # Assume that passed "mixture" name is actually a single dataset -- create single-dataset "mix"
            mixture_spec = [(self.data_mix, 1.0)]

        # fmt: off
        if "aloha" in self.data_mix:
            load_camera_views = ("primary", "left_wrist", "right_wrist")
        else:
            load_camera_views = ("primary", "wrist")

        per_dataset_kwargs, weights = get_oxe_dataset_kwargs_and_weights(
            self.data_root_dir,
            mixture_spec,
            load_camera_views=load_camera_views,
            load_depth=False,
            load_proprio=True,
            load_language=True,
            action_proprio_normalization_type=ACTION_PROPRIO_NORMALIZATION_TYPE,
        )
        rlds_config = dict(
            traj_transform_kwargs=dict(
                window_size=1,                                      # If we wanted to feed / predict more than one step
                future_action_window_size=NUM_ACTIONS_CHUNK-1,      # For action chunking
                skip_unlabeled=True,                                # Skip trajectories without language labels
                goal_relabeling_strategy="uniform",                 # Goals are currently unused
            ),
            frame_transform_kwargs=dict(
                resize_size=resize_resolution,
                num_parallel_calls=16,                          # For CPU-intensive ops (decoding, resizing, etc.)
            ),
            dataset_kwargs_list=per_dataset_kwargs,
            shuffle_buffer_size=shuffle_buffer_size,
            sample_weights=weights,
            balance_weights=True,
            traj_transform_threads=len(mixture_spec),
            traj_read_threads=len(mixture_spec),
            train=train,
        )

        # If applicable, enable image augmentations
        if image_aug:
            rlds_config["frame_transform_kwargs"].update({"image_augment_kwargs" : dict(
                random_resized_crop=dict(scale=[0.9, 0.9], ratio=[1.0, 1.0]),
                random_brightness=[0.2],
                random_contrast=[0.8, 1.2],
                random_saturation=[0.8, 1.2],
                random_hue=[0.05],
                augment_order=[
                    "random_resized_crop",
                    "random_brightness",
                    "random_contrast",
                    "random_saturation",
                    "random_hue",
                ],
            )}),
        # fmt: on

        # Initialize RLDS Dataset
        self.dataset, self.dataset_length, self.dataset_statistics = self.make_dataset(rlds_config)

    def make_dataset(self, rlds_config):
        from prismatic.vla.datasets.rlds import make_interleaved_dataset

        return make_interleaved_dataset(**rlds_config)

    def __iter__(self) -> Dict[str, Any]:
        for rlds_batch in self.dataset.as_numpy_iterator():
            yield self.batch_transform(rlds_batch)

    def __len__(self) -> int:
        return self.dataset_length

    # === Explicitly Unused ===
    def __getitem__(self, idx: int) -> None:
        raise NotImplementedError("IterableDataset does not implement map-style __getitem__; see __iter__ instead!")


class EpisodicRLDSDataset(RLDSDataset):
    """Returns full episodes as list of steps instead of individual transitions (useful for visualizations)."""

    def make_dataset(self, rlds_config):
        from prismatic.vla.datasets.rlds import make_single_dataset

        per_dataset_kwargs = rlds_config["dataset_kwargs_list"]
        assert len(per_dataset_kwargs) == 1, "Only support single-dataset `mixes` for episodic datasets."

        return make_single_dataset(
            per_dataset_kwargs[0],
            train=rlds_config["train"],
            traj_transform_kwargs=rlds_config["traj_transform_kwargs"],
            frame_transform_kwargs=rlds_config["frame_transform_kwargs"],
        )

    def __iter__(self) -> Dict[str, Any]:
        for rlds_batch in self.dataset.as_numpy_iterator():
            out = [
                self.batch_transform(tree_map(lambda x: x[i], rlds_batch))  # noqa: B023
                for i in range(rlds_batch["action"].shape[0])
            ]
            yield out


class LeRobotVLADataset(IterableDataset):
    """Read south-robot LeRobot v2.1 directly, reusing the OpenVLA batch encoder.

    Iteration repeats shuffled epochs, as the existing RLDS training loop expects.
    Random access is also available for data inspection. Actions remain absolute
    joint targets, normalized using this dataset's own per-dimension bounds.
    """

    CAMERA_KEYS = (
        ("image_primary", "observation.images.cam_high"),
        ("image_left_wrist", "observation.images.cam_left_wrist"),
        ("image_right_wrist", "observation.images.cam_right_wrist"),
    )

    def __init__(
        self, data_root_dir: Path, data_mix: str, batch_transform: RLDSBatchTransform,
        resize_resolution: Tuple[int, int], *, repo_id: str = "local/dribench_south_all",
        action_horizon: int = NUM_ACTIONS_CHUNK, image_aug: bool = False, seed: int = 42,
    ):
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
        from torchvision import transforms

        super().__init__()
        self.root = Path(data_root_dir).expanduser().resolve()
        if not (self.root / "meta/info.json").is_file():
            raise FileNotFoundError(f"Local LeRobot metadata missing: {self.root / 'meta/info.json'}")
        manifest_path = self.root / "conversion_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("status") != "complete":
            raise ValueError(f"Dataset conversion is not complete: {self.root}")
        expected = {"robot": "south_robot", "state_source": "joint_state",
                    "action_representation": "absolute_joint_targets", "action_offset": 1}
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Unexpected south-robot data semantics: {manifest_path}")
        self.meta = LeRobotDatasetMetadata(repo_id, root=self.root)
        if self.meta.info["codebase_version"] != "v2.1":
            raise ValueError("The LeRobot reader requires dataset version v2.1")
        if len(manifest["episodes"]) != self.meta.info["total_episodes"]:
            raise ValueError("LeRobot metadata and conversion manifest episode counts differ")
        for key in ("action", "observation.state"):
            if tuple(self.meta.features[key]["shape"]) != (14,):
                raise ValueError(f"Expected 14 dimensions for {key}")
        for _, key in self.CAMERA_KEYS:
            if key not in self.meta.features:
                raise ValueError(f"Missing south camera: {key}")
        if action_horizon < 1 or len(resize_resolution) != 2 or min(resize_resolution) < 1:
            raise ValueError("Action horizon and image resolution must be positive")
        if ACTION_PROPRIO_NORMALIZATION_TYPE.value != "bounds":
            raise ValueError("South LeRobot data requires the existing ALOHA BOUNDS configuration")
        self.batch_transform, self.seed = batch_transform, seed
        self.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self.world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        self.dataset_name = data_mix
        self.action_horizon = action_horizon
        self.resize_resolution = tuple(resize_resolution)
        self.dataset = LeRobotDataset(
            repo_id, root=self.root, video_backend="pyav",
            delta_timestamps={"action": [t / self.meta.fps for t in range(action_horizon)]},
        )
        statistics = {}
        for target, source in (("action", "action"), ("proprio", "observation.state")):
            values = {key: np.asarray(self.meta.stats[source][key], dtype=np.float32).reshape(14)
                      for key in ("min", "max", "mean", "std")}
            if not all(np.isfinite(value).all() for value in values.values()):
                raise ValueError(f"Non-finite LeRobot statistics for {source}")
            if np.any(values["max"] < values["min"]):
                raise ValueError(f"Invalid LeRobot bounds for {source}")
            statistics[target] = {**{key: value.tolist() for key, value in values.items()},
                                  "mask": [True] * 14}
        statistics.update(num_trajectories=self.meta.info["total_episodes"], num_transitions=len(self.dataset))
        self.dataset_statistics = {data_mix: statistics}
        self.augmentation = None
        if image_aug:
            self.augmentation = transforms.Compose([
                transforms.RandomResizedCrop(self.resize_resolution, scale=(0.9, 0.9), ratio=(1.0, 1.0)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            ])

    def __len__(self):
        return len(self.dataset)

    def _normalize(self, values, key):
        values = np.asarray(values, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {key} in LeRobot sample")
        stats = self.dataset_statistics[self.dataset_name][key]
        low, high = np.asarray(stats["min"], dtype=np.float32), np.asarray(stats["max"], dtype=np.float32)
        normalized = np.clip(2 * (values - low) / (high - low + 1e-8) - 1, -1, 1)
        return np.where(high == low, 0.0, normalized).astype(np.float32)

    def __getitem__(self, index):
        sample = self.dataset[index]
        observation = {}
        for target, source in self.CAMERA_KEYS:
            # LeRobot returns RGB float tensors in CHW order; the shared encoder expects uint8 HWC.
            image = sample[source].detach().cpu().numpy()
            image = np.moveaxis(image, 0, -1)
            image = Image.fromarray(np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8))
            image = image.resize(self.resize_resolution[::-1], Image.Resampling.BILINEAR)
            if self.augmentation is not None:
                image = self.augmentation(image)
            observation[target] = np.asarray(image)[None]
        observation["proprio"] = self._normalize(sample["observation.state"].numpy(), "proprio")[None]
        actions = self._normalize(sample["action"].numpy(), "action")
        if actions.shape != (self.action_horizon, 14):
            raise ValueError(f"Unexpected action sequence shape: {actions.shape}")
        instruction = self.meta.tasks[int(sample["task_index"])]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("LeRobot sample has an empty instruction")
        return self.batch_transform(dict(
            dataset_name=self.dataset_name, observation=observation, action=actions,
            task={"language_instruction": instruction},
        ))

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        worker_id, workers = (0, 1) if worker is None else (worker.id, worker.num_workers)
        shard, shards = self.rank * workers + worker_id, self.world_size * workers
        if len(self) < shards:
            raise ValueError("Fewer LeRobot frames than data-loading shards")
        epoch = 0
        while True:
            indices = torch.randperm(len(self), generator=torch.Generator().manual_seed(self.seed + epoch)).tolist()
            # Drop the global remainder so every rank/worker has the same number of samples per epoch.
            stop = len(indices) // shards * shards
            for index in indices[shard:stop:shards]:
                yield self[index]
            epoch += 1


class DummyDataset(Dataset):
    def __init__(
        self,
        action_tokenizer: ActionTokenizer,
        base_tokenizer: PreTrainedTokenizerBase,
        image_transform: ImageTransform,
        prompt_builder_fn: Type[PromptBuilder],
    ) -> None:
        self.action_tokenizer = action_tokenizer
        self.base_tokenizer = base_tokenizer
        self.image_transform = image_transform
        self.prompt_builder_fn = prompt_builder_fn

        # Note =>> We expect the dataset to store statistics for action de-normalization. Specifically, we store the
        # per-dimension 1st and 99th action quantile. The values below correspond to "no normalization" for simplicity.
        self.dataset_statistics = {
            "dummy_dataset": {
                "action": {"q01": np.zeros((7,), dtype=np.float32), "q99": np.ones((7,), dtype=np.float32)}
            }
        }

    def __len__(self):
        # TODO =>> Replace with number of elements in your dataset!
        return 10000

    def __getitem__(self, idx):
        # TODO =>> Load image, action and instruction from disk -- we use dummy values
        image = Image.fromarray(np.asarray(np.random.rand(224, 224, 3) * 255.0, dtype=np.uint8))
        action = np.asarray(np.random.rand(7), dtype=np.float32)
        instruction = "do something spectacular"

        # Add instruction to VLA prompt
        prompt_builder = self.prompt_builder_fn("openvla")
        conversation = [
            {"from": "human", "value": f"What action should the robot take to {instruction}?"},
            {"from": "gpt", "value": self.action_tokenizer(action)},
        ]
        for turn in conversation:
            prompt_builder.add_turn(turn["from"], turn["value"])

        # Tokenize (w/ `base_tokenizer`)
        input_ids = self.base_tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
        labels = list(input_ids)

        # Tensorize =>> Run Image Transform to get `pixel_values` =>> Return
        #   =>> IMPORTANT :: IF WE'RE USING HF .forward(..., labels=labels), SHIFTING HAPPENS _INSIDE_ MODEL!
        input_ids, labels = torch.tensor(input_ids), torch.tensor(labels)
        pixel_values = self.image_transform(image)

        # [CRITICAL] We do not want to take the loss for anything but the predicted action tokens!
        labels[: -(len(action) + 1)] = IGNORE_INDEX

        return dict(pixel_values=pixel_values, input_ids=input_ids, labels=labels)
