"""Collect state/action norm stats from LIBERO with RBY1 by running random actions."""

import json
import logging
import math
import pathlib
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def collect():
    np.random.seed(42)
    task_suite = benchmark.get_benchmark_dict()["libero_goal"]()

    all_states = []
    all_actions = []

    for task_id in range(min(5, task_suite.n_tasks)):
        task = task_suite.get_task(task_id)
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=128, camera_widths=128,
            camera_names=["agentview"],
            robots=["RBY1RightArm"],
        )
        env.seed(42)

        for ep in range(3):
            env.reset()
            obs = env.env._get_observations()
            # warmup
            for _ in range(30):
                obs, _, done, _ = env.step([0]*6 + [-1])
                if done:
                    break

            for step in range(200):
                eef_pos = obs["robot0_eef_pos"]
                aa = quat2axisangle(obs["robot0_eef_quat"].copy())
                grip = obs["robot0_gripper_qpos"]
                state = np.concatenate([eef_pos, aa, grip])
                all_states.append(state)

                # Random action: small delta EEF + random gripper
                action = np.random.uniform(-0.3, 0.3, size=7)
                action[6] = np.random.choice([-1, 1])
                all_actions.append(action.copy())

                obs, _, done, _ = env.step(action.tolist())
                if done:
                    break

        env.close()
        logging.info(f"Task {task_id} done, collected {len(all_states)} samples so far")

    states = np.array(all_states)
    actions = np.array(all_actions)

    norm_stats = {
        "norm_stats": {
            "state": {
                "mean": states.mean(0).tolist(),
                "std": states.std(0).tolist(),
                "q01": np.quantile(states, 0.01, axis=0).tolist(),
                "q99": np.quantile(states, 0.99, axis=0).tolist(),
            },
            "actions": {
                "mean": actions.mean(0).tolist(),
                "std": actions.std(0).tolist(),
                "q01": np.quantile(actions, 0.01, axis=0).tolist(),
                "q99": np.quantile(actions, 0.99, axis=0).tolist(),
            },
        }
    }

    out = "datasets/libero_rby1_norm_stats.json"
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(norm_stats, f, indent=2)
    logging.info(f"Saved to {out}")

    # Pretty print
    for key in ["state", "actions"]:
        ns = norm_stats["norm_stats"][key]
        print(f"\n{key}:")
        print(f"  q01:  {np.round(ns['q01'], 5)}")
        print(f"  q99:  {np.round(ns['q99'], 5)}")
        print(f"  range:{np.round(np.array(ns['q99'])-np.array(ns['q01']), 5)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    collect()
