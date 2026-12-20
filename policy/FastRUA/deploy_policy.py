"""Run one Fast-RUA Episode inside the evaluator's SouthPolicyEnv."""
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rua_harness.benches.robotwin.host import TwinHost, snapshot
from rua_harness.benches.robotwin.rig import ROBOTWIN
from rua_harness.benches.robotwin.server import Server
from rua_harness.benches.robotwin.session import RoboTwinSession
from rua_harness.benches.robotwin.sim import TwinSim
from rua_harness.benches.session import BenchSession, SimError
from rua_harness.motion.chain import arm_chain
from rua_harness.motion.ik import speed_named
from rua_harness.robot.host import RobotHost
from rua_harness.runtime.episode import Episode, Settings


class SouthSim(TwinSim):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def open(self, task, seed):
        policy = self.policy
        cameras = policy.cameras
        cams = dict(zip(cameras.static_camera_name, cameras.static_camera_list))
        cams.update(cameras.wrist_cameras)
        # TwinSim binds the flange and finger joints from the live articulation.
        self.env = SimpleNamespace(
            robot=policy.south_robot,
            cameras=SimpleNamespace(static_camera_name=["head_camera"],
                                    static_camera_list=[cams["south_head_camera"]],
                                    left_camera=cams["south_fl_wrist_camera"],
                                    right_camera=cams["south_fr_wrist_camera"]),
            _update_render=lambda: policy._update_render(force=True),
            take_action=policy.take_action,
        )
        self._bind()
        return dict(task=task, seed=seed, instruction=policy.get_instruction(),
                    instruction_from="DRIBench", step_limit=policy.step_lim, cameras=list(self.cams))

    def act(self, action):
        # The outer loop writes the initial frame. A cell can issue many actions.
        if self.step and self.policy.eval_video_path is not None and not self.over:
            frame = self.policy.get_obs()["observation"]["head_camera"]["rgb"]
            self.policy.eval_video_ffmpeg.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
        super().act(action)

    @property
    def step(self):
        return self.policy.take_action_cnt

    @property
    def success(self):
        return bool(self.policy.eval_success)

    @property
    def over(self):
        return self.success or self.step >= self.policy.step_lim

    def status(self):
        return dict(step=self.step, horizon=self.policy.step_lim, success=self.success, over=self.over)


class LocalServer(Server):
    def __init__(self, policy):
        self.sim = SouthSim(policy)

    def call(self, op, **kwargs):
        try:
            reply = self.handle(op, kwargs)
        except Exception as exc:
            # End the session on simulator errors, even inside a Python tool call.
            raise SimError(str(exc), self.status()) from exc
        return dict(reply, status=self.status())

    def close(self):
        # DRIBench owns the scene and tears it down after scoring.
        self.sim.env = None


class SouthHost(TwinHost):
    """Keep TwinHost tools, calibrate its arm chains against live South proprioception."""

    def __init__(self, session, opened, settings, scene, attach):
        self.session = session
        self.facts = opened["facts"]
        self.seq = 0
        self.depth = settings.depth
        self._views = (None, {})
        first = snapshot(opened["start"], seq=0, step=session.step, facts=self.facts)
        bases = {}
        for arm, reading in first.arms.items():
            chain = arm_chain(arm, ROBOTWIN)
            base = reading.flange @ np.linalg.inv(chain.flange(reading.joints)) @ chain.base
            bases[arm] = (tuple(base[:3, 3]), np.arctan2(base[1, 0], base[0, 0]))
        policy = session.policy
        self.table_z = 0.74 + policy.SCENE_HEIGHT_BIAS
        self.table_measured = False
        self.table_by = None
        rig = replace(ROBOTWIN, bases=bases, table_z=self.table_z,
                      table_x=(-policy.TABLE_LENGTH / 2, policy.TABLE_LENGTH / 2),
                      table_y=(-policy.TABLE_WIDTH / 2, policy.TABLE_WIDTH / 2),
                      step_s=policy.action_steps * float(policy.scene.get_timestep()))
        RobotHost.__init__(self, None, first, scene=scene, log=session.rec.event, attach=attach,
                           on_step=session._log_state, speed=speed_named(settings.motion), rig=rig)
        self.start_grippers = {arm: a.gripper for arm, a in first.arms.items()}
        self.log(dict(kind="south_rig", bases=bases, step_s=rig.step_s, table_z=self.table_z))


class SouthSession(RoboTwinSession):
    def __init__(self, policy):
        # DRIBench has its own task registry and valid seeds.
        self.task, self.seed = policy.task_name, policy.episode_seed
        BenchSession.__init__(self, dict(task_name=self.task, eval_seed=self.seed), python=sys.executable)
        self.host = None
        self.facts = {}
        self.first = {}
        self.policy = policy
        self.sim_exception = None

    def open(self, settings, rec, attach):
        self.rec = rec
        self.depth = settings.depth
        self.server = LocalServer(self.policy)
        opened = self.call("open", task=self.task, seed=self.seed)
        self.facts = opened["facts"]
        self._log_state(0, opened["start"], None)
        scene = self._scene(settings)
        if settings.sam3_url and scene is None:
            raise RuntimeError(f"Fast-RUA perception failed: {self.errors}")
        self.host = SouthHost(self, opened, settings, scene, attach)
        self.perception = scene is not None
        self.first = self.host.pictures()

    def call(self, op, **kwargs):
        try:
            return super().call(op, **kwargs)
        except SimError as exc:
            self.sim_exception = exc.__cause__ or exc
            raise

    def card(self, settings):
        text, metadata = super().card(settings)
        rig = self.host.rig
        sizes = {name: image.shape[1::-1] for name, image in self.first.items()}
        bases = {name: tuple(round(float(x), 3) for x in xyz) for name, (xyz, _) in rig.bases.items()}
        text += (f"DRIBench calibration overrides the standard RoboTwin geometry. Arm bases {bases}. "
                 f"Table x range {rig.table_x}, y range {rig.table_y}. Image sizes (width, height) {sizes}. "
                 f"Each step takes {rig.step_s:.3f} simulated seconds. You control only South. "
                 "North moves during actions. Use robot.wait(n) to let it advance.\n")
        return text, metadata


def get_model(args):
    settings = Settings.from_config(args["harness"])
    if not settings.script:
        settings.api_key()
    return settings, args.get("trace_dir")


def reset_model(model):
    # Episode constructs a fresh conversation and kernel on each eval call.
    pass


def eval(policy, model, observation):
    settings, out = model
    episode = Episode(SouthSession(policy), settings, Path(out) if out else policy.eval_save_dir / "traces")
    print("Fast-RUA trace", episode.rec.dir, flush=True)
    episode.run()
    policy.agent_metrics = dict(agent_trace=str(episode.rec.dir.resolve()), agent_turns=episode.turns,
                                agent_seconds=round(time.monotonic() - episode.t0, 2))
    if episode.session.sim_exception is not None:
        # Preserve TimeoutError for DRIBench's reactive North attribution.
        raise episode.session.sim_exception
    errors = episode.errors + episode.session.errors
    if episode.end in ("error", "gateway_error") or errors:
        raise RuntimeError(f"Fast-RUA {episode.rec.dir}: {errors}")
    policy.request_policy_stop(episode.end)
