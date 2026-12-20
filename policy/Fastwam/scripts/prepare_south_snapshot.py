"""Copy a completed prefix of episodes for isolated integration checks."""
import argparse
import json
import shutil
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--episodes", type=int, default=8)
    args = parser.parse_args()
    source, destination = args.source.resolve(), args.destination.resolve()
    if args.episodes < 2 or destination.exists():
        parser.error("Use >=2 episodes and a new destination directory")
    info = json.loads((source / "meta/info.json").read_text())
    episodes = read_jsonl(source / "meta/episodes.jsonl")[:args.episodes]
    if len(episodes) != args.episodes or [e["episode_index"] for e in episodes] != list(range(args.episodes)):
        parser.error("Source does not contain the requested completed episode prefix")
    stats = read_jsonl(source / "meta/episodes_stats.jsonl")
    stats = [s for s in stats if s["episode_index"] < args.episodes]
    if len(stats) != args.episodes:
        parser.error("Missing episode statistics")
    task_names = {task for episode in episodes for task in episode["tasks"]}
    tasks = [t for t in read_jsonl(source / "meta/tasks.jsonl") if t["task"] in task_names]
    cameras = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    files = []
    for episode in episodes:
        index = episode["episode_index"]
        fields = dict(episode_index=index, episode_chunk=index // info["chunks_size"])
        files.append(info["data_path"].format(**fields))
        files.extend(info["video_path"].format(**fields, video_key=camera) for camera in cameras)
    for relative in files:
        if not (source / relative).is_file():
            raise FileNotFoundError(source / relative)
    (destination / "meta").mkdir(parents=True)
    for relative in files:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
    for name, rows in (("episodes", episodes), ("episodes_stats", stats), ("tasks", tasks)):
        (destination / f"meta/{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    info.update(total_episodes=args.episodes, total_frames=sum(e["length"] for e in episodes),
                total_tasks=len(tasks), total_videos=len(cameras)*args.episodes,
                total_chunks=(args.episodes - 1)//info["chunks_size"]+1,
                splits={"train": f"0:{args.episodes}"})
    (destination / "meta/info.json").write_text(json.dumps(info, indent=2))
    manifest = json.loads((source / "conversion_manifest.json").read_text())
    manifest.update(status="complete", snapshot_source=str(source), snapshot_episodes=args.episodes,
                    snapshot_note="Independent completed prefix; source conversion may still be running")
    (destination / "conversion_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Snapshot ready: {destination} ({args.episodes} episodes)")


if __name__ == "__main__":
    main()
