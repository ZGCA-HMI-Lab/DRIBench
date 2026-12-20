<div align="center">

# DRIBench: A Benchmark for Distributed Robot Interaction in Manipulation

[📄 **Paper**](https://zgca-hmi-lab.github.io/DRIBench/assets/main.pdf) &nbsp; · &nbsp; [💻 **Code**](https://github.com/ZGCA-HMI-Lab/DRIBench) &nbsp; · &nbsp; [🤗 **Hugging Face**](https://huggingface.co/datasets/CapyPig/DRIData)

[![Figure 1. Two dual-arm robots share a table across independent, sequential and collaborative tasks.](.github/figures/Teaser.png)](.github/figures/Teaser.png)

</div>

## Overview

When should a robot act, wait, or hold an object steady for its partner? DRIBench evaluates these decisions across **30 tasks** in a shared tabletop environment. A policy controls the south robot while the simulator controls the north robot. Each robot has two arms.

In [Open Laptop](envs/task/open_laptop.py), the south robot waits for the north robot to flip a switch before opening the lid. In [Scan Box](envs/task/scan_box.py), it picks up a tea box, holds it where its partner can scan it, then places it on a plate. Both tasks require visual control, but the partner's role changes when the policy should move.

To train on demonstrations, start with [DRIData](#dataset-and-data-collection). To evaluate a policy, [install the simulator](#installation) and download the assets. The repository includes five policy integrations. Supply your own model weights.

## Benchmark

### Task categories

| Category | What the south robot must do | Example |
| --- | --- | --- |
| [Independent](envs/task/independent_task.txt) | Complete its own goal while the other robot works nearby. | Press the bell without interfering with the other robot. |
| [Sequential](envs/task/sequential_task.txt) | Wait for a partner action before starting its part. | After the bell rings, transfer a block between hands and place it on a plate. |
| [Collaborative](envs/task/collaborative_task.txt) | Coordinate with the other robot around a shared object. | Take a bottle directly from the other robot and stand it upright on a pad. |

[![Figure 3. Lift Pot, Table Setting and Hanging Mug shown in seven frames each.](.github/figures/Representative_task.png)](.github/figures/Representative_task.png)

*Read each row from left to right. In Lift Pot the robots work independently. In Table Setting the policy waits for its partner. In Hanging Mug they coordinate around the same object.*

### Difficulty settings

[![Figure 4. All 30 tasks in Easy and Hard scenes, grouped by interaction category.](.github/figures/All_task.png)](.github/figures/All_task.png)

Each column within a category shows the same task on **Easy** (top) and **Hard** (bottom). [Open the full-resolution image](.github/figures/All_task.png) · [Task IDs](envs/task/task_list.txt) · [Language instructions](description/task_instruction/)

| Setting | Background | Lighting | Camera poses and table height |
| --- | --- | --- | --- |
| [`demo_easy`](task_config/demo_easy.yml) | Fixed | Fixed | Fixed |
| [`demo_hard`](task_config/demo_hard.yml) | Randomized | Randomized | Fixed |

Both settings use the same collision geometry. Randomizing appearance consumes extra random draws, so the same seed can produce different initial object poses across settings.

### Observation and action space

The default south-side dataset uses three RGB streams and a natural-language instruction. Image dimensions below are width × height.

| Input or target | Raw field | Shape |
| --- | --- | --- |
| Head RGB | `observation/south_head_camera/rgb` | 640 × 480 |
| Left wrist RGB | `observation/south_fl_wrist_camera/rgb` | 320 × 240 |
| Right wrist RGB | `observation/south_fr_wrist_camera/rgb` | 320 × 240 |
| Measured joint state | `joint_state/south_robot` | 14 values |
| Absolute joint targets | `joint_action/south_robot` | 14 values |

Both joint vectors use the order **left arm (6), left gripper (1), right arm (6), right gripper (1)**. The default converter pairs the observation at frame `t` with the joint target at `t + 1`.

## Installation

Run commands from the repository root on Linux. Use a dedicated Conda environment with a CUDA toolkit compatible with PyTorch, Vulkan rendering, Git, a C++ compiler, unzip, FFmpeg and tmux for multi-GPU evaluation. The installer patches the installed SAPIEN and mplib packages and builds cuRobo v0.7.8.

```bash
conda create -n dribench python=3.10 -y
conda activate dribench
bash script/install.sh
bash script/download_assets.sh
```

The downloader verifies the three ZIP archives against [SHA256SUMS](assets/SHA256SUMS), extracts missing files and resolves the robot paths. Allow space for both archives and extracted assets. After moving this checkout, run `python script/update_embodiment_config_path.py` from the new root. If the repositories are private, authenticate with a Hugging Face account that has access.

## Dataset and data collection

### Download demonstrations

[DRIData](https://huggingface.co/datasets/CapyPig/DRIData) contains **3,000 demonstrations** across 30 tasks, two settings and 50 episodes per task and setting. Download only the subset you need. For example, to inspect one task after installing the dependencies:

```bash
python - <<'PYTHON'
from huggingface_hub import snapshot_download
snapshot_download("CapyPig/DRIData", repo_type="dataset", local_dir="data",
                  allow_patterns=["handover_bottle/demo_easy/*"])
PYTHON
```

Remove `allow_patterns` for the full dataset. The converter matches each HDF5 file to its instruction file by episode number.

```text
data/<task>/<setting>/
├── data/episode0.hdf5
└── instructions/episode0.json
```

### Collect expert demonstrations

The [batch launcher](script/collect_data_batch.py) selects the replay mode for each task category. These examples use a separate output directory to keep generated episodes apart from downloaded data.

```bash
# Preview all 60 task and setting combinations without a GPU.
python script/collect_data_batch.py --config demo_easy demo_hard --dry-run

# Collect one episode on GPU 0.
python script/collect_data_batch.py --tasks handover_bottle --config demo_easy \
  --gpus 0 --workers-per-gpu 1 --episodes 1 --save-path ./data_local

# Collect 50 episodes per task and setting on two GPUs.
python script/collect_data_batch.py --config demo_easy demo_hard \
  --gpus 0 1 --workers-per-gpu 1 --episodes 50 --save-path ./data_full
```

### Convert to LeRobot v2.1

```bash
python -m pip install -r script/requirements-lerobot.txt
GIT_LFS_SKIP_SMUDGE=1 python -m pip install --no-deps \
  'lerobot @ git+https://github.com/huggingface/lerobot.git@a445d9c9da6bea99a8972daa4fe1fdd053d711d2'
python script/convert_to_lerobot.py --task handover_bottle --setting demo_easy --dry-run
python script/convert_to_lerobot.py
```

The final command converts every episode under `data/` to `data_lerobot/dribench_south_all/`. The default export uses seen instructions and three video streams at a declared 30 FPS. The full reference conversion contains **920,872 aligned frames**. Use `--data-root ./data_local` for newly collected episodes and `--output-dir` to give a subset its own destination.

## Baselines

Pass the exact policy ID to `--policy`. Each deployment file specifies the model environment, inference settings and paths to external weights. Use separate environments for simulation and model inference.

| Method | Policy ID and source | Evaluation configuration |
| --- | --- | --- |
| OpenVLA-OFT | [`openvla-oft`](policy/openvla-oft/) | [Merged checkpoint](policy/openvla-oft/deploy_policy.yml) |
| π0.5 | [`pi05`](policy/pi05/) | [OpenPI checkpoint](policy/pi05/deploy_policy.yml) |
| FastWAM | [`Fastwam`](policy/Fastwam/) | [Weights and dataset statistics](policy/Fastwam/deploy_policy.yml) |
| OpenWAM | [`OpenWAM`](policy/OpenWAM/) | [Training run directory](policy/OpenWAM/deploy_policy.yml) |
| Fast-RUA | [`FastRUA`](policy/FastRUA/) | [Agent and perception services](policy/FastRUA/deploy_policy.yml) |

<details>
<summary>OpenVLA-OFT · fine-tune and merge</summary>

```bash
bash policy/openvla-oft/setup_south.sh
conda activate dribench_oft
bash policy/openvla-oft/finetune_south.sh --dry-run
```

Remove `--dry-run` to train with LoRA. Use [merge_south.sh](policy/openvla-oft/merge_south.sh) to merge the adapter with the base model and set `checkpoint_path` to the merged directory. [Full fine-tuning](policy/openvla-oft/finetune_full_south.sh) is also available. Keep `unnorm_key` consistent with the checkpoint.

</details>

<details>
<summary>π0.5 · compute statistics and train</summary>

Use Python 3.11 and uv in the OpenPI workspace.

```bash
cd policy/pi05
uv sync --no-dev
uv run scripts/compute_norm_stats.py --config-name pi05_aloha_full_base
uv run scripts/train.py pi05_aloha_full_base --exp-name=south
```

Match `train_config_name`, `model_name` and `checkpoint_id` to the directory under `policy/pi05/checkpoints/`. For a uv environment, pass `--model-env "$PWD/policy/pi05/.venv"` from the repository root during evaluation.

</details>

<details>
<summary>FastWAM · prepare data and train</summary>

Install [FastWAM dependencies](policy/Fastwam/pyproject.toml) in a dedicated environment. Set `FASTWAM_MODEL_ROOT` to your base model directory and `FASTWAM_ACTION_DIT` to the action backbone. See [south_env.sh](policy/Fastwam/south_env.sh) for defaults.

```bash
python -m pip install -e policy/Fastwam
bash policy/Fastwam/finetune.sh check 0
bash policy/Fastwam/finetune.sh stats 0
bash policy/Fastwam/finetune.sh text 0
bash policy/Fastwam/finetune.sh train 0
```

Set `checkpoint_path` and `dataset_stats_path` to the weights and statistics from the same run.

</details>

<details>
<summary>OpenWAM · prepare data and train</summary>

In the model environment, set `OPENWAM_VIDEO_MODEL` to the base video model directory. Use absolute paths for the dataset and statistics.

```bash
export OPENWAM_DATASET="$PWD/data_lerobot/dribench_south_all"
export OPENWAM_STATS="$PWD/data_lerobot/south_stats.npy"
cd policy/OpenWAM
python -m pip install -e .
python scripts/south_data.py stats
python scripts/train.py --config-name train_south
```

Set `checkpoint_path` to the run containing the weights, `config.yaml`, `normalization_stats.npy` and tokenizer. The loader retains the key `robotwin_south` for checkpoint compatibility.

</details>

<details>
<summary>Fast-RUA · run the agent</summary>

This integration includes the [local model service](policy/FastRUA/local_model.py), [agent harness](policy/FastRUA/harness/) and [south-side adapter](policy/FastRUA/deploy_policy.py). Review the [harness dependencies](policy/FastRUA/harness/requirements.txt). Set `RUA_WEIGHTS` to the local language model directory and place `grounding-dino-tiny/` and `sam2.1-hiera-small/` under `policy/FastRUA/pretrained_model/`. Select the service environment with `--model-env`. The launcher starts both services. Record the model variant and turn budget when reporting results.

</details>

## Evaluation

### Protocol

[![Figure 2. Camera placement, expert construction and the two-robot evaluation loop.](.github/figures/Environment_evaluation_framework.png)](.github/figures/Environment_evaluation_framework.png)

*From left to right, the panels show the camera setup, how experts are built and validated, and how the scheduler coordinates both robots during evaluation. The 80% threshold applies to expert validation.*

1. **Select a scene.** The evaluator screens candidate seeds with the expert. It skips initially solved scenes and unsuccessful expert attempts, then resets the scene with the accepted seed for the policy.
2. **Control the south robot.** The north robot normally replays the expert trajectory. In `scan_box`, `stamp_box` and `hanging_mug`, it responds to the south robot's presentation of the object. See [north controllers](script/eval_policy.py).
3. **Score the episode.** Each task defines its success condition and has a [step budget](task_config/_eval_step_limit.yml). A policy error after seed acceptance counts against success. Report errors and incomplete runs alongside the score.

### Single GPU

Return to the repository root and activate the simulator environment. Preview the plan before launching a model. This checks scheduling only.

```bash
conda activate dribench
python script/eval_single_gpu.py --policy pi05 --tasks handover_bottle \
  --setting demo_easy --gpu 0 --episodes 1 --seed 0 --dry-run
```

Remove `--dry-run` after configuring the checkpoint and environment. Use `--set key=value` for deployment overrides.

### Multiple GPUs

```bash
python script/eval_multi_gpu.py --policy OpenWAM --tasks all \
  --setting all --gpus 0,1 --episodes 50 --seed 0 --dry-run
```

Remove `--dry-run` to launch one tmux session per GPU. Here, 50 episodes per task and setting gives 3,000 requested evaluations. Use `--setting demo_easy` or `--setting demo_hard` for a single condition. Choose the episode count to match your evaluation protocol.

### Evaluate your own policy

Copy [Your_Policy](policy/Your_Policy/) to `policy/MyPolicy/`. Set `policy_name: MyPolicy` in `deploy_policy.yml`, choose a checkpoint identifier and provide `eval_runtime.model_env` or pass `--model-env`.

- Export `get_model` and `reset_model` from the policy package. Load weights once and clear episode state on reset.
- Implement `eval(TASK_ENV, model, observation)` in `deploy_policy_double_env.py`. Encode observations, call the model service and apply predicted actions until success or the step limit.
- Use the [π0.5 client](policy/pi05/deploy_policy_double_env.py) and [model adapter](policy/pi05/deploy_policy.py) as a paired example. Start with one task and one episode.

## Main Results

[![Figure 5. Success and failure sequences for Click Bell, Put Phone and Scan Box.](.github/figures/Failure_cases.png)](.github/figures/Failure_cases.png)

*Each panel compares one successful rollout with two failures. Red boxes highlight where the executions diverge. The policies shown were trained on 1,500 Easy demonstrations.*

The evaluator reports **success rate = successful episodes / recorded policy episodes**. Compare methods separately on Easy and Hard using the same episode budget, instruction split and seed policy. For a category score, sum successes across its ten tasks and divide by their total recorded episodes.

| Output under `eval_result/` | Contents |
| --- | --- |
| `summary.json` | Overall success rate, requested and completed episodes, and run status |
| `summary.csv` | Per-task counts and rates for each setting |
| `episodes.csv` | Seeds, outcomes, failure reasons and interaction metrics |

The reports also track interference on independent tasks, early and late starts on sequential tasks, and interaction failures on collaborative tasks. Check measurement coverage when interpreting these metrics. See [Tables 3 and 4 in the paper](https://zgca-hmi-lab.github.io/DRIBench/assets/main.pdf) for Easy2Hard success rates and behavioral diagnostics.

<details>
<summary>Compute category scores from a complete two-setting run</summary>

Replace the path below with the top-level summary from your run. The script checks that all 60 task and setting pairs have the same episode count before printing percentages.

```bash
python - path/to/summary.json <<'PYTHON'
import json, sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
groups = {g: Path(f"envs/task/{g}_task.txt").read_text().split()
          for g in ("independent", "sequential", "collaborative")}
rows = {(r["setting"], r["task"]): r for r in report["results"]}
tasks = sum(groups.values(), [])
settings = ("demo_easy", "demo_hard")
expected = {(s, t) for s in settings for t in tasks}
if (report["status"] != "complete" or set(rows) != expected
        or len(report["results"]) != len(expected)
        or report["episodes_completed"] != report["episodes_total"]
        or len({r["episodes_completed"] for r in rows.values()}) != 1):
    raise SystemExit("Expected a complete, balanced two-setting run.")

print("Setting", *groups, "overall", "errors")
for setting in settings:
    def rate(names):
        selected = [rows[setting, task] for task in names]
        wins = sum(r["episodes_success"] for r in selected)
        total = sum(r["episodes_completed"] for r in selected)
        return f"{wins / total:.1%}"
    errors = sum(rows[setting, task]["episodes_errors"] for task in tasks)
    print(setting, *map(rate, groups.values()), rate(tasks), errors)
PYTHON
```

</details>

## Citation

When referencing DRIBench, include the repository URL and the commit or release tag used in your experiments. For experiments using the demonstrations, also cite [DRIData](https://huggingface.co/datasets/CapyPig/DRIData).

## Acknowledgements

DRIBench builds on [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) and uses SAPIEN, cuRobo and LeRobot. We thank the maintainers of OpenVLA-OFT, OpenPI, FastWAM, OpenWAM and Fast-RUA for their implementations.

## License

DRIBench is built on [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin).
The DRIBench simulator is distributed under the [MIT License](LICENSE) and retains RoboTwin's original copyright notice.

The integrated baselines are distributed under their respective licenses.

- [OpenVLA-OFT](policy/openvla-oft/LICENSE)
- [OpenPI](policy/pi05/LICENSE)
- [FastWAM](policy/Fastwam/LICENSE)
- [OpenWAM](policy/OpenWAM/LICENSE)
- [Fast-RUA](policy/FastRUA/LICENSE) — see also the [Fast-RUA notices](policy/FastRUA/NOTICE) and [harness notices](policy/FastRUA/harness/NOTICE).

Datasets, simulation assets and external model weights are subject to their respective licenses and terms of use.
