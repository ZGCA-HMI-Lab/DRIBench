"""Thin south DRIBench client; OpenWAM inference runs in its own environment."""
import numpy as np

from benchmarks.utils.client import encode_numpy_b64, resize_for_lshape_slot
from benchmarks.utils.transport import WSPolicyClient
from benchmarks.robotwin.prompt_template import format_prompt_for_inference


class SouthPolicy:
    def __init__(self, url, timeout=300):
        self.client = WSPolicyClient(url, timeout=float(timeout))
        pong = self.client.ping()
        if (pong.get("type") != "pong" or pong.get("representation") != "joint"
                or pong.get("dataset_type") != "robotwin_south" or pong.get("action_dim") != 14
                or pong.get("state_source") != "joint_state"
                or pong.get("action_representation") != "absolute_joint_targets"):
            self.client.close()
            raise ValueError(f"Expected joint-action OpenWAM server, got {pong}")

    def step(self, env, observation):
        response = self.client.predict_once(encode_obs(observation, env.get_instruction()))
        action = np.asarray(response.get("action"), dtype=np.float32)
        if response.get("type") != "action" or action.shape != (14,) or not np.isfinite(action).all():
            raise ValueError(f"Expected one finite physical 14D joint action, got {response}")
        env.take_action(action, action_type="qpos")

    def reset(self):
        response = self.client.reset()
        if response.get("type") != "reset_ack":
            raise RuntimeError(f"OpenWAM reset failed: {response}")


def encode_obs(observation, instruction=""):
    state = np.asarray(observation["joint_state"]["vector"], dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Expected actual south joint_state.vector, finite shape (14,)")
    images = {}
    for source, target in (("head_camera", "head_camera"), ("left_camera", "left_wrist_camera"),
                           ("right_camera", "right_wrist_camera")):
        rgb = np.asarray(observation["observation"][source]["rgb"])
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected uint8 HWC RGB: {source}")
        images[target] = encode_numpy_b64(resize_for_lshape_slot(rgb, target))
    return {"images": images, "state": state.tolist(), "prompt": format_prompt_for_inference(instruction)}


def get_model(usr_args):
    return SouthPolicy(usr_args["server_url"], usr_args.get("timeout", 300))


def eval(TASK_ENV, model, observation):
    model.step(TASK_ENV, observation)


def reset_model(model):
    model.reset()
