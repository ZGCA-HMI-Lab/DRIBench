"""Read this RoboTwin checkout's south-only LeRobot v2.1 data, without LeRobot.

The converter already pairs state[t] with target[t+1]. Never shift action again.
Native joint order: L6, L gripper, R6, R gripper. All targets are absolute.
"""
from __future__ import annotations

import bisect
import functools
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from openwam.dataloader.bases.dataset import BaseDataset
from openwam.dataloader.transforms.multiview import assemble_multiview_layout, format_prompt_for_inference
from openwam.dataloader.utils.normalization import apply_normalization
from openwam.dataloader.utils.video_io import decode_video_frames

CAMERAS = [f"observation.images.{name}" for name in ("cam_high", "cam_left_wrist", "cam_right_wrist")]
SLOT_SIZES = [(256, 320), (128, 160), (128, 160)]


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def validate_dataset(root):
    root = Path(root)
    manifest = json.loads((root / "conversion_manifest.json").read_text())
    expected = dict(status="complete", robot="south_robot", state_source="joint_state", action_offset=1,
                    action_representation="absolute_joint_targets", storage_mode="video")
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"{root}: requires {key}={value!r}, got {manifest.get(key)!r}; wait for conversion completion")
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v2.1" or info["fps"] != 30:
        raise ValueError("South reader requires LeRobot v2.1, 30 FPS")
    for name in ("action", "observation.state"):
        if info["features"][name]["shape"] != [14]:
            raise ValueError(f"Expected 14D {name}")
    for name in CAMERAS:
        if info["features"][name]["dtype"] != "video":
            raise ValueError(f"Missing video camera {name}")
    episodes = jsonl(root / "meta/episodes.jsonl")
    if len(episodes) != info["total_episodes"] or sum(e["length"] for e in episodes) != info["total_frames"]:
        raise ValueError("Episode metadata is incomplete")
    if [e["episode_index"] for e in episodes] != list(range(len(episodes))):
        raise ValueError("Expected consecutive episode indices")
    return info, manifest, episodes


def split_episodes(episodes, manifest, val_fraction, seed):
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    sources = {e["episode_index"]: e for e in manifest["episodes"]}
    groups = {}
    for episode in episodes:
        source = sources[episode["episode_index"]]
        groups.setdefault((source["task"], source["setting"]), []).append(episode["episode_index"])
    val = set()
    for group, ids in sorted(groups.items()):
        # Stable across Python versions/processes; no frame overlap between splits.
        ids = sorted(ids, key=lambda i: hashlib.sha256(f"{seed}:{group}:{i}".encode()).digest())
        count = max(1, round(len(ids) * val_fraction)) if len(ids) > 1 else 0
        val.update(ids[:min(count, len(ids) - 1)])
    return {"train": [e for e in episodes if e["episode_index"] not in val],
            "val": [e for e in episodes if e["episode_index"] in val]}


@functools.lru_cache(maxsize=4)
def read_episode(path):
    # One small episode per random sample: avoid constructing Arrow's dataset
    # scanner and nested thread pools inside every PyTorch worker.
    table = pq.ParquetFile(path).read(columns=["action", "observation.state", "task_index"], use_threads=False)
    result = {key: np.asarray(table[key].to_pylist(), dtype=np.float32 if key != "task_index" else np.int64)
              for key in table.column_names}
    for key in ("action", "observation.state"):
        if result[key].ndim != 2 or result[key].shape[1] != 14 or not np.isfinite(result[key]).all():
            raise ValueError(f"Invalid {key} in {path}")
    return result


class SouthDataset(BaseDataset):
    action_dim = state_dim = 14

    @classmethod
    def from_config(cls, config, split="train"):
        return cls(**{k: v for k, v in dict(config).items() if k != "type"}, split=split)

    def __init__(self, dataset_dir, normalization_stats_path, num_frames=33, video_stride=4,
                 window_stride=1, val_fraction=0.1, seed=42, height=384, width=320,
                 multiview=True, camera_layout=None, target_camera=None, action_mode="joint",
                 unify_action=False, normalize_mode="min-max", split="train", load_stats=True,
                 decoder_threads=1, text_embedding_cache_dir=None, unify_action_map=None):
        self.root = Path(dataset_dir).resolve()
        if not isinstance(decoder_threads, int) or decoder_threads < 0:
            raise ValueError("decoder_threads must be nonnegative (0 = auto)")
        self.decoder_threads = decoder_threads
        self.info, self.manifest, all_episodes = validate_dataset(self.root)
        if (num_frames, video_stride, height, width) != (33, 4, 384, 320):
            raise ValueError("South baseline requires 33 frames, stride 4, 384x320 canvas")
        if action_mode != "joint" or not multiview or normalize_mode != "min-max":
            raise ValueError("South baseline requires joints, multiview, min-max normalization")
        self.dst_index = None
        if unify_action:
            from openwam.dataloader.utils.unify_action import parse_unify_spec
            self.dst_index = parse_unify_spec(unify_action_map if unify_action_map is not None else ["0-13"])
            if self.dst_index.tolist() != list(range(14)):
                raise ValueError("South masked Alpha requires joint slots 0-13 in order")
            self.action_dim = self.state_dim = 80
        elif unify_action_map is not None:
            raise ValueError("unify_action_map requires unify_action=true")
        if camera_layout is not None and list(camera_layout) != CAMERAS:
            raise ValueError(f"camera_layout must be {CAMERAS}")
        if window_stride < 1 or int(window_stride) != window_stride:
            raise ValueError("window_stride must be a positive integer")
        if split not in ("train", "val"):
            raise ValueError("split must be train or val")
        self.seed, self.val_fraction = seed, val_fraction
        self.splits = split_episodes(all_episodes, self.manifest, val_fraction, seed)
        self.episodes = self.splits[split]
        if not self.episodes:
            raise ValueError(f"Empty {split} split")
        self.num_frames, self.video_stride, self.window_stride = num_frames, video_stride, int(window_stride)
        self.normalize_mode = normalize_mode
        self.normalization_stats_path = str(Path(normalization_stats_path).resolve())
        self.tasks = {e["task_index"]: e["task"] for e in jsonl(self.root / "meta/tasks.jsonl")}
        self.text_cache = None
        if text_embedding_cache_dir:
            from openwam.dataloader.utils.text_cache import TextCache
            self.text_cache = TextCache(text_embedding_cache_dir,
                [format_prompt_for_inference(task) for task in self.tasks.values()])
        self.ends = np.cumsum([(e["length"] + self.window_stride - 1) // self.window_stride for e in self.episodes])
        self.provenance = {
            "dataset_root": str(self.root), "info_sha256": hashlib.sha256((self.root / "meta/info.json").read_bytes()).hexdigest(),
            "episodes_sha256": hashlib.sha256((self.root / "meta/episodes.jsonl").read_bytes()).hexdigest(),
            "seed": seed, "val_fraction": val_fraction,
            "train_episode_ids": [e["episode_index"] for e in self.splits["train"]],
        }
        self.stats = None
        if load_stats:
            payload = np.load(self.normalization_stats_path, allow_pickle=True).item()
            if payload.get("south_provenance") != self.provenance:
                raise ValueError("Stats belong to different data/split; recompute south stats")
            for key in ("joint", "joint_state"):
                for field in ("mean", "std", "min", "max"):
                    values = np.asarray(payload[key][field])
                    if values.shape != (14,) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid stats {key}.{field}")
            self.stats = payload

    def paths(self, episode):
        fields = dict(episode_index=episode["episode_index"], episode_chunk=episode["episode_index"] // self.info["chunks_size"])
        parquet = self.root / self.info["data_path"].format(**fields)
        videos = [self.root / self.info["video_path"].format(**fields, video_key=name) for name in CAMERAS]
        return parquet, videos

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        ep_idx = bisect.bisect_right(self.ends, index)
        episode = self.episodes[ep_idx]
        start = (index - (int(self.ends[ep_idx - 1]) if ep_idx else 0)) * self.window_stride
        parquet, videos = self.paths(episode)
        data = read_episode(str(parquet))
        length = episode["length"]
        if len(data["action"]) != length:
            raise ValueError(f"Episode length mismatch: {parquet}")
        action_idx = start + np.arange(self.num_frames - 1)
        video_idx = start + np.arange(0, self.num_frames, self.video_stride)
        # Dataset action is already next-target aligned. Read current row.
        action = data["action"][np.minimum(action_idx, length - 1)]
        proprio = data["observation.state"][start:start + 1]
        if self.stats is not None:
            action = apply_normalization(action, self.stats["joint"], self.normalize_mode)
            proprio = apply_normalization(proprio, self.stats["joint_state"], self.normalize_mode)
        dim_mask = np.ones(14, dtype=bool)
        if self.dst_index is not None:
            from openwam.dataloader.utils.unify_action import map_to_unify
            action, dim_mask = map_to_unify(action, self.dst_index)
            proprio, _ = map_to_unify(proprio, self.dst_index)
        frames = [decode_video_frames(str(path), np.minimum(video_idx, length - 1).tolist(), h, w,
                                      decoder_threads=self.decoder_threads)
                  for path, (h, w) in zip(videos, SLOT_SIZES)]
        video = [assemble_multiview_layout(dict(zip(CAMERAS, views)), CAMERAS, 384, 320) for views in zip(*frames)]
        result = dict(video=video, first_frame_image=[video[0]], vace_video=None,
                    action=torch.from_numpy(action.astype(np.float32)),
                    action_mask=torch.from_numpy((action_idx < length)[:, None] & dim_mask[None, :]),
                    proprio=torch.from_numpy(proprio.astype(np.float32)), proprio_mask=torch.from_numpy(dim_mask[None, :].copy()),
                    video_mask=torch.from_numpy(video_idx < length),
                    prompt=format_prompt_for_inference(self.tasks[int(data["task_index"][start])]))
        if self.text_cache is not None:
            context, length = self.text_cache.get(result["prompt"])
            result["text_context"] = context
            result["text_seq_len"] = length
        return result

    def compute_stats(self):
        """Stream exact statistics over train episodes once; never use validation."""
        from tqdm import tqdm
        accum = {k: dict(n=0, sum=np.zeros(14), square=np.zeros(14), min=np.full(14, np.inf), max=np.full(14, -np.inf))
                 for k in ("joint", "joint_state")}
        for episode in tqdm(self.splits["train"], desc="South training statistics"):
            data = read_episode(str(self.paths(episode)[0]))
            for key, column in (("joint", "action"), ("joint_state", "observation.state")):
                values = data[column].astype(np.float64)
                a = accum[key]
                a["n"] += len(values)
                a["sum"] += values.sum(0)
                a["square"] += np.square(values).sum(0)
                a["min"] = np.minimum(a["min"], values.min(0))
                a["max"] = np.maximum(a["max"], values.max(0))
        payload = {"south_provenance": self.provenance}
        for key, a in accum.items():
            mean = a["sum"] / a["n"]
            payload[key] = {"mean": mean.astype(np.float32), "std": np.sqrt(np.maximum(a["square"] / a["n"] - mean**2, 0)).astype(np.float32),
                            "min": a["min"].astype(np.float32), "max": a["max"].astype(np.float32)}
        path = Path(self.normalization_stats_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"Stats already exist; choose a new stats path: {path}")
        with path.open("xb") as handle:
            np.save(handle, payload)
        return path
