"""NumPy-only simulator adapter for the shared FastWAM model service."""
import numpy as np


def encode_obs(observation):
    cameras = observation["observation"]
    images = {}
    for source, alias in (("south_head_camera", "head_camera"),
                          ("south_fl_wrist_camera", "left_camera"),
                          ("south_fr_wrist_camera", "right_camera")):
        image = np.asarray(cameras[source if source in cameras else alias]["rgb"])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected uint8 HWC RGB for {source}")
        images[alias] = {"rgb": image}
    states = observation["joint_state"]
    if "south_robot" in states:
        south = states["south_robot"]
        state = np.concatenate([np.asarray(south[key]).reshape(-1) for key in
                                ("fl_arm", "fl_gripper", "fr_arm", "fr_gripper")])
    else:
        state = np.asarray(states["vector"])
    state = state.astype(np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError(f"Invalid south joint_state: {state.shape}")
    return {"observation": images, "joint_state": {"vector": state}}


def eval(TASK_ENV, model, observation):
    before = TASK_ENV.take_action_cnt
    packet = encode_obs(observation)
    packet["prompt"] = TASK_ENV.get_instruction()
    actions = model.call(func_name="predict", obs=packet)
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 14 or not np.isfinite(actions).all():
        raise ValueError(f"Invalid FastWAM actions: {actions.shape}")
    for action in actions:
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
        TASK_ENV.take_action(action, action_type="qpos")
    if before == 0 or before // 100 != TASK_ENV.take_action_cnt // 100:
        print(f"FastWAM south actions: {TASK_ENV.take_action_cnt}/{TASK_ENV.step_lim}", flush=True)
