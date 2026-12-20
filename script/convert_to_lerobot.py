"""Convert DRIBench south robot HDF5 directly to LeRobot v2.1, without a policy dependency."""

import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import time

import cv2
import h5py
import numpy as np
from tqdm import tqdm


CAMERAS = {
    "cam_high": "south_head_camera",
    "cam_left_wrist": "south_fl_wrist_camera",
    "cam_right_wrist": "south_fr_wrist_camera",
}
JOINT_NAMES = [
    *[f"left_joint_{i}" for i in range(6)], "left_gripper",
    *[f"right_joint_{i}" for i in range(6)], "right_gripper",
]


def write_manifest(path, manifest):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(manifest, indent=2))
    temporary.replace(path)


def load_resume_manifest(root, episodes, args):
    """Only resume a locally committed, consistent prefix of this conversion."""
    manifest = json.loads((root / 'conversion_manifest.json').read_text())
    info = json.loads((root / 'meta/info.json').read_text())
    completed = len(manifest['episodes'])
    for key, value in {'fps': args.fps, 'state_source': args.state_source,
                       'action_offset': args.action_offset, 'storage_mode': args.mode,
                       'camera_mapping': CAMERAS}.items():
        if manifest.get(key) != value:
            raise ValueError(f'Resume configuration mismatch: {key}')
    if completed > len(episodes):
        raise ValueError('Resume input selection is shorter than saved conversion')
    for index, saved in enumerate(manifest['episodes']):
        path, task, setting, instructions = episodes[index]
        if (saved['episode_index'] != index or Path(saved['source']).resolve() != path.resolve()
                or saved['instructions'] != instructions or saved['task'] != task
                or saved['setting'] != setting):
            raise ValueError(f'Resume input order/instructions changed at episode {index}')
    records = {}
    for name in ('episodes', 'episodes_stats'):
        records[name] = [json.loads(line) for line in
                         (root / f'meta/{name}.jsonl').read_text().splitlines() if line.strip()]
        if [row['episode_index'] for row in records[name]] != list(range(completed)):
            raise ValueError(f'Incomplete {name} metadata; recovery required before resume')
    if (info['total_episodes'] != completed
            or info['total_frames'] != sum(row['length'] for row in records['episodes'])):
        raise ValueError('Metadata counters disagree with manifest; recovery required before resume')
    for index in range(completed):
        fields = dict(episode_index=index, episode_chunk=index // info['chunks_size'])
        paths = [root / info['data_path'].format(**fields)]
        paths += [root / info['video_path'].format(**fields, video_key=key)
                  for key, feature in info['features'].items() if feature['dtype'] == 'video']
        if not all(path.is_file() and path.stat().st_size for path in paths):
            raise ValueError(f'Missing committed files for episode {index}')
    return manifest


def clear_uncommitted_files(root, completed):
    # Only discard artifacts beyond the committed prefix, never saved episodes.
    for folder, extension in (('data', 'parquet'), ('videos', 'mp4')):
        for path in (root / folder).rglob(f'episode_*.{extension}'):
            if int(path.stem.split('_')[-1]) >= completed:
                path.unlink()
    if (root / 'images').is_dir():
        shutil.rmtree(root / 'images')


def read_joints(file, group):
    joints = file[f"{group}/south_robot"]
    values = [joints[name][:] for name in ("fl_arm", "fl_gripper", "fr_arm", "fr_gripper")]
    values[1] = values[1].reshape(-1, 1)
    values[3] = values[3].reshape(-1, 1)
    result = np.concatenate(values, axis=1).astype(np.float32)
    if result.ndim != 2 or result.shape[1] != 14 or not np.isfinite(result).all():
        raise ValueError(f"Invalid south joint data: {file.filename}, {group}")
    return result


def read_image(value, size=None):
    if isinstance(value, np.ndarray) and value.ndim == 3:
        image = value
    else:
        encoded = np.frombuffer(value, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Invalid camera image")
    # DRIBench's pkl2hdf5 passes RGB arrays directly to cv2.imencode.
    # imdecode restores those same channel values; do not swap R/B again.
    if size:
        image = cv2.resize(image, tuple(size))
    return np.ascontiguousarray(image)


def discover(args):
    episodes = []
    for folder in sorted(args.data_root.glob("*/*/data")):
        task, setting = folder.parent.parent.name, folder.parent.name
        if args.task and task != args.task:
            continue
        if args.setting and setting != args.setting:
            continue
        files = []
        for path in folder.glob("episode*.hdf5"):
            match = re.fullmatch(r"episode(\d+)\.hdf5", path.name)
            if match:
                files.append((int(match.group(1)), path))
        for episode_id, path in sorted(files)[:args.max_episodes]:
            instruction_path = folder.parent / "instructions" / f"episode{episode_id}.json"
            instructions = json.loads(instruction_path.read_text())[args.instruction_split]
            if not isinstance(instructions, list) or not instructions or not all(
                isinstance(text, str) and text.strip() for text in instructions
            ):
                raise ValueError(f"Invalid instructions: {instruction_path}")
            episodes.append((path, task, setting, instructions))
    if not episodes:
        raise ValueError("No matching episodes")
    return episodes


def inspect_episode(path, args):
    with h5py.File(path) as file:
        states = read_joints(file, args.state_source)
        actions = read_joints(file, "joint_action")
        if len(states) != len(actions) or len(states) <= args.action_offset:
            raise ValueError(f"Invalid state/action lengths: {path}")
        shapes = {}
        for name, camera in CAMERAS.items():
            images = file[f"observation/{camera}/rgb"]
            if len(images) != len(states):
                raise ValueError(f"Camera/joint length mismatch: {path}, {camera}")
            height, width, _ = read_image(images[0], args.image_size).shape
            shapes[name] = (3, height, width)
        return len(states) - args.action_offset, shapes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--repo-id", default="local/dribench_south_all")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data_lerobot/dribench_south_all", help="Destination for converted episodes")
    parser.add_argument("--task")
    parser.add_argument("--setting")
    parser.add_argument("--max-episodes", type=int, help="Limit per task/setting")
    parser.add_argument("--fps", type=int, default=30, help="Declared frame rate (default: 30, matching collection video export)")
    parser.add_argument("--timing-note", default="Uniform timestamps generated from declared fps; not original simulation timestamps")
    parser.add_argument("--state-source", choices=("joint_state", "joint_action"), default="joint_state")
    parser.add_argument("--action-offset", type=int, choices=(0, 1), default=1)
    parser.add_argument("--instruction-split", choices=("seen", "unseen"), default="seen")
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--mode", choices=("image", "video"), default="video")
    parser.add_argument("--progress-file", type=Path, help="Write live conversion counts as JSON")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue an existing conversion")
    args = parser.parse_args()
    if args.max_episodes is not None and args.max_episodes < 1:
        parser.error("--max-episodes must be positive")
    if args.image_size and min(args.image_size) < 1:
        parser.error("--image-size values must be positive")
    if not args.dry_run and (args.fps is None or args.fps < 1):
        parser.error("--fps must be specified as a positive integer")
    if args.resume and (args.output_dir is None or not args.output_dir.is_dir()):
        parser.error('--resume requires an existing --output-dir')
    if not args.resume and not args.dry_run and args.output_dir is not None and args.output_dir.exists():
        parser.error(f"Output already exists: {args.output_dir}; choose a new directory")
    episodes = discover(args)
    resumed_manifest = load_resume_manifest(args.output_dir, episodes, args) if args.resume else None
    print(f"Found {len(episodes)} episodes across {len({(task, setting) for _, task, setting, _ in episodes})} task/setting groups", flush=True)
    shapes = None
    total_frames = 0
    # Preflight all selected inputs before creating an output dataset.
    for path, _, _, _ in tqdm(episodes, desc="Checking inputs", unit="episode", dynamic_ncols=True):
        frames, episode_shapes = inspect_episode(path, args)
        if shapes is not None and shapes != episode_shapes:
            raise ValueError(f"Inconsistent camera resolution: {path}; use --image-size")
        shapes = episode_shapes
        total_frames += frames
    print(f"South only: {len(episodes)} episodes, {total_frames} frames; cameras={shapes}")
    print(f"state={args.state_source}[t], action=joint_action[t+{args.action_offset}]")
    if args.dry_run:
        return

    # Lazy import lets the simulation environment inspect inputs without LeRobot.
    from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset, LeRobotDatasetMetadata
    from datasets import disable_progress_bars

    disable_progress_bars()

    class VideoDataset(LeRobotDataset):
        """Use the H.264 settings validated against the collection videos."""

        def encode_episode_videos(self, episode_index):
            import av
            from PIL import Image

            av.logging.set_level(av.logging.ERROR)
            paths = {}
            for key in self.meta.video_keys:
                destination = self.root / self.meta.get_video_file_path(episode_index, key)
                paths[key] = str(destination)
                if destination.is_file():
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                folder = self._get_image_file_path(episode_index, key, 0).parent
                with av.open(str(destination), "w") as container:
                    stream = container.add_stream("libx264", rate=self.fps)
                    stream.pix_fmt = "yuv420p"
                    stream.options = {"crf": "18", "preset": "fast", "g": "2"}
                    stream.thread_count = 2
                    for index, path in enumerate(sorted(folder.glob("*.png"))):
                        with Image.open(path) as image:
                            if index == 0:
                                stream.width, stream.height = image.size
                            frame = av.VideoFrame.from_image(image.convert("RGB"))
                        for packet in stream.encode(frame):
                            container.mux(packet)
                    for packet in stream.encode():
                        container.mux(packet)
            return paths

    if CODEBASE_VERSION != "v2.1":
        raise RuntimeError(f"Expected LeRobot v2.1 writer, got {CODEBASE_VERSION}")
    features = {
        key: {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES}
        for key in ("observation.state", "action")
    }
    features.update({
        f"observation.images.{name}": {
            "dtype": args.mode, "shape": shape, "names": ["channels", "height", "width"],
        }
        for name, shape in shapes.items()
    })
    if not args.resume and args.output_dir is not None and args.output_dir.exists():
        raise FileExistsError(f"Output already exists: {args.output_dir}")
    if args.resume:
        # Initialize the writer directly from local metadata; no Hub access or
        # loading hundreds of thousands of old rows into the recording buffer.
        dataset = VideoDataset.__new__(VideoDataset)
        dataset.meta = LeRobotDatasetMetadata.__new__(LeRobotDatasetMetadata)
        dataset.meta.root = args.output_dir
        dataset.meta.repo_id = args.repo_id
        dataset.meta.revision = CODEBASE_VERSION
        dataset.meta.load_metadata()
        for key, feature in features.items():
            saved = dataset.meta.features[key]
            if saved['dtype'] != feature['dtype'] or tuple(saved['shape']) != tuple(feature['shape']):
                raise ValueError(f'Resume feature mismatch: {key}')
        dataset.root = args.output_dir
        dataset.repo_id = args.repo_id
        dataset.revision = None
        dataset.tolerance_s = 1e-4
        dataset.image_writer = None
        dataset.episodes = None
        dataset.image_transforms = dataset.delta_timestamps = dataset.delta_indices = None
        dataset.episode_data_index = None
        dataset.video_backend = 'pyav'
        dataset.hf_dataset = dataset.create_hf_dataset()
        dataset.episode_buffer = dataset.create_episode_buffer()
        clear_uncommitted_files(dataset.root, len(resumed_manifest['episodes']))
        dataset.start_image_writer(num_threads=4)
    else:
        dataset = VideoDataset.create(
            repo_id=args.repo_id, root=args.output_dir, fps=args.fps,
            robot_type="dribench_south", features=features,
            use_videos=args.mode == "video", image_writer_threads=4, video_backend="pyav",
        )
    manifest = {
        "status": "in_progress", "robot": "south_robot", "state_source": args.state_source,
        "action_offset": args.action_offset, "action_representation": "absolute_joint_targets",
        "storage_mode": args.mode,
        "fps": args.fps, "timing_note": args.timing_note,
        "runtime": {"environment": Path(sys.prefix).name, "python": sys.executable},
        "camera_mapping": CAMERAS, "episodes": [],
    }
    manifest_path = dataset.root / "conversion_manifest.json"
    if resumed_manifest is not None:
        manifest = resumed_manifest
        manifest['status'] = 'in_progress'
    write_manifest(manifest_path, manifest)
    started = time.monotonic()
    completed = len(manifest['episodes'])
    initially_completed = completed
    print(f'Completed: {completed}/{len(episodes)}; remaining: {len(episodes) - completed}', flush=True)
    current_source = None

    def write_progress(status, error=None):
        if args.progress_file is None:
            return
        args.progress_file.parent.mkdir(parents=True, exist_ok=True)
        elapsed = time.monotonic() - started
        report = {
            "status": status, "total_episodes": len(episodes), "completed_episodes": completed,
            "remaining_episodes": len(episodes) - completed,
            "percent": round(100 * completed / len(episodes), 2),
            "elapsed_seconds": round(elapsed, 1),
            "eta_seconds": round(elapsed / (completed - initially_completed) * (len(episodes) - completed), 1) if completed > initially_completed else None,
            "current_source": current_source, "output_dir": str(dataset.root),
            "fps": args.fps, "robot": "south_robot", "error": error,
        }
        temporary = args.progress_file.with_suffix(args.progress_file.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2))
        temporary.replace(args.progress_file)

    write_progress("running")
    progress = tqdm(total=len(episodes), initial=completed, desc="Converted", unit="episode", position=0, dynamic_ncols=True)
    try:
        for index, (path, task, setting, instructions) in enumerate(episodes):
            if index < initially_completed:
                continue
            current_source = str(path)
            progress.set_postfix_str(f"{task}/{setting}/{path.name}")
            write_progress("running")
            with h5py.File(path) as file:
                states = read_joints(file, args.state_source)
                actions = read_joints(file, "joint_action")
                frame_count = len(states) - args.action_offset
                for t in tqdm(range(frame_count), desc="Current episode frames", unit="frame", position=1, leave=False, dynamic_ncols=True):
                    frame = {
                        "observation.state": states[t], "action": actions[t + args.action_offset],
                        "task": instructions[0],
                    }
                    for name, camera in CAMERAS.items():
                        frame[f"observation.images.{name}"] = read_image(
                            file[f"observation/{camera}/rgb"][t], args.image_size
                        )
                    dataset.add_frame(frame)
                progress.set_postfix_str(f"{task}/{setting}/{path.name} | encoding/saving")
                dataset.save_episode()
            manifest["episodes"].append({
                "episode_index": index, "source": str(path.resolve()),
                "task": task, "setting": setting, "instructions": instructions,
            })
            write_manifest(manifest_path, manifest)
            completed += 1
            progress.update(1)
            write_progress("running")
        manifest["status"] = "complete"
        write_manifest(manifest_path, manifest)
        progress.set_postfix_str("complete")
        write_progress("complete")
    except BaseException as error:
        write_progress("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", repr(error))
        raise
    finally:
        progress.close()
        dataset.stop_image_writer()
    print(f"Saved to {dataset.root}")


if __name__ == "__main__":
    main()
