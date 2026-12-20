"""Verify deployment against an actual decoded training sample, without a GPU."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from fastwam.datasets.lerobot.south_dataset import build_south_image
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fastwam.utils import misc
from policy.fastwam.deploy_policy import SouthPolicy, encode_obs, eval as deploy_eval, reset_model


def main():
    import sys
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "configs")):
        cfg = compose(config_name="train", overrides=["task=robotwin_south", *sys.argv[1:]])
    misc.register_work_dir(cfg.output_dir)
    ds = instantiate(cfg.data.train, use_text_embed_cache=False)
    sample = ds[0]
    raw = ds.lerobot_dataset.multi_dataset[0]
    obs = {"joint_state": {"vector": raw["observation.state"][0].numpy()},
           "joint_action": {"vector": np.full(14, 12345.0)}, "observation": {}}
    for name, key in (("head_camera", "cam_high"), ("left_camera", "cam_left_wrist"),
                      ("right_camera", "cam_right_wrist")):
        rgb = (raw[f"observation.images.{key}"][0] * 255).to(torch.uint8).permute(1, 2, 0).numpy()
        obs["observation"][name] = {"rgb": rgb}
    torch.testing.assert_close(build_south_image(obs)[0], sample["video"][:, 0], rtol=0, atol=1e-6)
    assert np.all(encode_obs(obs)["joint_action"]["vector"] != 12345.0)
    assert np.all(obs["joint_action"]["vector"] == 12345.0), "Mutated simulator observation"
    try:
        encode_obs({"joint_action": obs["joint_action"]})
    except KeyError:
        pass
    else:
        raise AssertionError("Missing actual feedback must not silently fall back")

    model = SouthPolicy.__new__(SouthPolicy)
    model.processor = instantiate(cfg.data.train.processor).eval()
    stats = load_dataset_stats_from_json(str(Path(cfg.output_dir) / "dataset_stats.json"))
    model.processor.set_normalizer_from_stats(stats)
    captured = {}

    def infer_action(**kwargs):
        captured.update(kwargs)
        return {"action": torch.zeros(32, 14)}

    model.model = SimpleNamespace(device="cpu", torch_dtype=torch.float32, infer_action=infer_action)
    for key, value in dict(action_horizon=32, replan_steps=8, num_inference_steps=10,
                           negative_prompt="", text_cfg_scale=1., sigma_shift=None, seed=0,
                           rand_device="cpu", tiled=False, timing_enabled=False,
                           _num_video_frames=9, step_count=0, episode_count=0).items():
        setattr(model, key, value)
    model.pending_actions = deque()
    model._timing_rollout = {}
    model.reset_timing_rollout()
    executed = []
    env = SimpleNamespace(get_instruction=lambda: "test instruction",
                          take_action=lambda action, action_type: executed.append(action))
    model.step(env, obs)
    torch.testing.assert_close(captured["proprio"][0], sample["proprio"][0])
    for _ in range(7):
        model.step(env, None)
    assert len(executed) == 8 and model.should_request_observation()
    assert np.isfinite(np.asarray(executed)).all() and np.asarray(executed).shape == (8, 14)
    model.step(env, obs)
    reset_model(model)
    assert not model.pending_actions and model.step_count == 0
    executed.clear()
    deploy_eval(env, model, obs)
    assert len(executed) == 8 and not model.pending_actions
    reset_model(model)
    executed.clear()
    env.step_lim = 3
    env.take_action_cnt = 0

    def limited_action(action, action_type):
        executed.append(action)
        env.take_action_cnt += 1

    env.take_action = limited_action
    deploy_eval(env, model, obs)
    assert len(executed) == 3 and len(model.pending_actions) == 5
    reset_model(model)
    executed.clear()
    env.take_action_cnt = 0
    env.eval_success = False
    # A real evaluator exits immediately on success. Simulate success becoming
    # true after the first action to check that buffered actions stop there.
    def successful_action(action, action_type):
        limited_action(action, action_type)
        env.eval_success = True

    env.take_action = successful_action
    deploy_eval(env, model, obs)
    assert len(executed) == 1
    reset_model(model)
    executed.clear()
    env.eval_success = False
    env.take_action_cnt = 0
    env.take_action = limited_action
    model.execute_chunk = False
    deploy_eval(env, model, obs)
    assert len(executed) == 1 and len(model.pending_actions) == 7
    reset_model(model)
    print("PASS: training/deployment images and actual state agree; absolute 14D action chunk and reset work")


if __name__ == "__main__":
    main()
