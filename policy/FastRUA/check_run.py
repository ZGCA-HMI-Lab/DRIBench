"""Check that DRIBench and Fast-RUA agree on every accepted episode in one run."""
import argparse
import json
from pathlib import Path


def north_timeout(row, result):
    """A reactive North wait expires inside an action, before the next state is logged."""
    reason = f"North timed out during {row.get('north_phase')}"
    return (row.get("north_control_mode") == "reactive" and row["status"] == "failed"
            and reason in (row.get("error") or "") and result["end"] == "episode_over"
            and result["verdict"].get("failure") == reason
            and result["errors"] == [f"simulator: {reason}"])


def check(run, smoke=False):
    accepted = 0
    for line in (run / "episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["status"] not in ("success", "failed"):
            continue
        seed = row["seed"]
        if row.get("agent_trace"):
            trace = Path(row["agent_trace"])
        else:
            trace, = (run / "traces").glob(f"*_s{seed}-*")
        result = json.loads((trace / "result.json").read_text())
        states = [json.loads(s) for s in (trace / "states.jsonl").read_text().splitlines()]
        steps = row["policy_steps"]
        timeout = north_timeout(row, result)
        if row["error"] and not timeout:
            raise RuntimeError(row["error"])
        if (result["errors"] and not timeout) or result["end"] in ("gateway_error", "error"):
            raise RuntimeError(f"{trace}: {result['errors']}")
        if (result["seed"] != seed or result["instruction"] != row["instruction"]
                or result["success"] != (row["status"] == "success")
                or result["step"] != steps or len(states) != steps + 1 - int(timeout)
                or any(s["step"] != i or (i and len(s["action"]) != 14) for i, s in enumerate(states))):
            raise ValueError(f"DRIBench and Fast-RUA disagree for seed {seed}")
        if not 0 <= steps * row["policy_action_steps"] - row["physics_steps"] < row["policy_action_steps"]:
            raise ValueError(f"Unexpected physics step count for seed {seed}")
        if smoke:
            required = {"look", "find", "wait", "goto", "gripper"}
            cells = [json.loads(s) for s in (trace / "cells.jsonl").read_text().splitlines()]
            if (steps <= 2 or not required.issubset(result["robot_calls"])
                    or any(cell["error"] for cell in cells)):
                raise ValueError(f"Incomplete smoke test, see {trace}/cells.jsonl")
        print(seed, row["status"], "north_wait_timeout" if timeout else result["end"], steps, "actions,", row["physics_steps"], "physics steps")
        accepted += 1
    if not accepted:
        raise ValueError("No evaluated episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    check(args.run, args.smoke)
