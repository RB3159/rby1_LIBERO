#!/usr/bin/env python3
"""
Evaluate pi0.5 models on LIBERO benchmark with RBY1 robot.

Compares:
  - pi05_libero vs pi05_base
  - flip on ([::-1, ::-1]) vs flip off

Usage (client side — run with libero_venv):
    MUJOCO_GL=egl /home/user/molmo_ws/libero_venv/bin/python3 run_eval.py \
        --model_name pi05_base \
        --flip \
        --num_trials 10 \
        --host localhost --port 8000

Server side (run with venv):
    PYTHONPATH=/home/user/molmo_ws/openpi/src \
    /home/user/molmo_ws/venv/bin/python3 \
        /home/user/molmo_ws/rby1_LIBERO/experiments/openpi/scripts/serve_openpi_rby1.py \
        --config pi05_libero \
        --checkpoint_dir gs://openpi-assets/checkpoints/pi05_base \
        --port 8000
"""

import argparse
import collections
import json
import logging
import math
import os
import pathlib
import sys
import time

# Paths for LIBERO
sys.path.insert(0, "/home/user/molmo_ws/rby1_LIBERO/robosuite")
sys.path.insert(0, "/home/user/molmo_ws/molmoact/experiments/LIBERO")
os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio
import numpy as np
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _wsclient
import tqdm

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DUMMY_ACTION = [0.0] * 6 + [-1.0]  # no movement, gripper open
ENV_RESOLUTION = 256

MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def quat2axisangle(quat):
    """Quaternion → axis-angle (3D)."""
    w = float(np.clip(quat[3], -1.0, 1.0))
    den = np.sqrt(1.0 - w * w)
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(w)) / den


def get_image(obs, key, flip: bool):
    """Get camera image from obs dict, optionally flip 180°."""
    img = obs[key]
    if flip:
        img = np.ascontiguousarray(img[::-1, ::-1])
    return img


def resize_uint8(img, size):
    """Resize + pad to square, convert to uint8."""
    return image_tools.convert_to_uint8(
        image_tools.resize_with_pad(img, size, size)
    )


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------
def run_eval(args):
    np.random.seed(args.seed)
    logging.basicConfig(level=logging.INFO, force=True)

    flip_tag = "flip180" if args.flip else ("hflip" if args.hflip else "noflip")
    tag = f"{args.model_name}_{flip_tag}"
    out_dir = pathlib.Path(args.output_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # LIBERO benchmark
    suite = benchmark.get_benchmark_dict()[args.task_suite]()
    max_steps = MAX_STEPS[args.task_suite]
    task_ids = list(args.task_ids) if args.task_ids else list(range(suite.n_tasks))

    logging.info(f"=== Evaluation: {tag} ===")
    logging.info(f"  Task suite : {args.task_suite}")
    logging.info(f"  Task IDs   : {task_ids}")
    logging.info(f"  Trials/task: {args.num_trials}")
    logging.info(f"  Flip       : {'180°' if args.flip else ('H-flip' if args.hflip else 'none')}")
    logging.info(f"  Replan     : every {args.replan_steps} steps")
    logging.info(f"  Output     : {out_dir}")

    # WebSocket client
    client = _wsclient.WebsocketClientPolicy(args.host, args.port)

    results = {}
    total_episodes = 0
    total_successes = 0

    for task_id in task_ids:
        task = suite.get_task(task_id)
        bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        task_desc = task.language
        logging.info(f"\n--- Task {task_id}: {task_desc} ---")

        env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=ENV_RESOLUTION,
            camera_widths=ENV_RESOLUTION,
            camera_names=["agentview", "robot0_eye_in_head", "robot0_eye_in_right_hand"],
            robots=["RBY1RightArm"],
        )
        env.seed(args.seed)

        task_successes = 0
        for trial in tqdm.tqdm(range(args.num_trials), desc=f"Task {task_id}"):
            env.reset()
            obs = env.env._get_observations()

            # Warmup
            for _ in range(args.warmup_steps):
                obs, _, done, _ = env.step(DUMMY_ACTION)
                if done:
                    break

            action_plan = collections.deque()
            replay_frames = []
            init_eef = None
            success = False

            for t in range(args.wait_steps + max_steps):
                try:
                    if t < args.wait_steps:
                        obs, _, done, _ = env.step(DUMMY_ACTION)
                        continue

                    # Images — raw from MuJoCo is "flipped" due to camera quat
                    agent_raw = obs["agentview_image"]
                    wrist_key = "robot0_eye_in_right_hand_image"
                    if wrist_key not in obs:
                        wrist_key = "robot0_eye_in_hand_image" if "robot0_eye_in_hand_image" in obs else "agentview_image"
                    wrist_raw = obs[wrist_key]
                    head_raw = obs.get("robot0_eye_in_head_image", agent_raw)

                    # Model input: apply transform if requested
                    if args.flip:
                        agent_model = np.ascontiguousarray(agent_raw[::-1, ::-1])  # 180° rotation
                        wrist_model = np.ascontiguousarray(wrist_raw[::-1, ::-1])
                    elif args.hflip:
                        agent_model = np.ascontiguousarray(agent_raw[:, ::-1])  # left-right flip
                        wrist_model = np.ascontiguousarray(wrist_raw[:, ::-1])
                    else:
                        agent_model = agent_raw
                        wrist_model = wrist_raw

                    agent_rsz = resize_uint8(agent_model, args.resize)
                    wrist_rsz = resize_uint8(wrist_model, args.resize)

                    # Visualization: always upright (flip raw to correct for camera quat)
                    agent_vis = resize_uint8(np.ascontiguousarray(agent_raw[::-1, ::-1]), args.resize)
                    head_vis = resize_uint8(np.ascontiguousarray(head_raw[::-1, ::-1]), args.resize)
                    wrist_vis = resize_uint8(np.ascontiguousarray(wrist_raw[::-1, ::-1]), args.resize)

                    # Video composite: agent | head | wrist (always upright)
                    composite = np.concatenate([agent_vis, head_vis, wrist_vis], axis=1)
                    eef = obs["robot0_eef_pos"]
                    if init_eef is None:
                        init_eef = eef.copy()
                    disp = np.linalg.norm(eef - init_eef)
                    cv2.putText(composite, f"eef:[{eef[0]:.3f},{eef[1]:.3f},{eef[2]:.3f}] d={disp:.3f}",
                                (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
                    cv2.putText(composite, f"t={t} {tag} img:agent+wrist",
                                (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
                    replay_frames.append(composite)

                    # Query policy (model input uses possibly-flipped images)
                    if not action_plan:
                        raw_state = np.concatenate([
                            obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"],
                        ])
                        element = {
                            "observation/image": agent_rsz,
                            "observation/wrist_image": wrist_rsz,
                            "observation/state": raw_state.astype(np.float32),
                            "prompt": str(task_desc),
                        }
                        chunk = client.infer(element)["actions"]
                        assert len(chunk) >= args.replan_steps
                        action_plan.extend(chunk[:args.replan_steps])

                        if t <= args.wait_steps + args.replan_steps:
                            logging.info(f"  state: {raw_state.round(3)}")
                            logging.info(f"  action[0]: {chunk[0].round(4)}")
                            logging.info(f"  action mag: pos={np.linalg.norm(chunk[0][:3]):.4f} ori={np.linalg.norm(chunk[0][3:6]):.4f} grip={chunk[0][6]:.2f}")

                    action = action_plan.popleft()
                    obs, reward, done, info = env.step(action.tolist())
                    if done:
                        success = True
                        break
                except Exception as e:
                    logging.error(f"Exception at t={t}: {e}")
                    break

            total_episodes += 1
            if success:
                task_successes += 1
                total_successes += 1

            suffix = "success" if success else "failure"
            vid_name = f"task{task_id}_trial{trial}_{suffix}.mp4"
            vid_path = out_dir / vid_name
            if replay_frames:
                imageio.mimwrite(str(vid_path), replay_frames, fps=10)
            logging.info(f"  Trial {trial}: {suffix} ({len(replay_frames)} frames) → {vid_path.name}")
            logging.info(f"  Running: {total_successes}/{total_episodes} = {total_successes/total_episodes*100:.1f}%")

        task_rate = task_successes / args.num_trials
        results[f"task{task_id}"] = {
            "description": task_desc,
            "successes": task_successes,
            "trials": args.num_trials,
            "rate": task_rate,
        }
        logging.info(f"  Task {task_id} rate: {task_rate:.1%}")
        env.close()

    # Summary
    overall_rate = total_successes / total_episodes if total_episodes else 0.0
    results["overall"] = {
        "successes": total_successes,
        "episodes": total_episodes,
        "rate": overall_rate,
    }
    results["config"] = {
        "model_name": args.model_name,
        "flip": args.flip,
        "hflip": args.hflip,
        "num_trials": args.num_trials,
        "task_suite": args.task_suite,
        "task_ids": task_ids,
        "replan_steps": args.replan_steps,
        "warmup_steps": args.warmup_steps,
        "wait_steps": args.wait_steps,
        "resize": args.resize,
        "seed": args.seed,
    }

    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logging.info(f"\n{'='*60}")
    logging.info(f"RESULT: {tag}")
    logging.info(f"  Overall: {total_successes}/{total_episodes} = {overall_rate:.1%}")
    logging.info(f"  Saved: {results_path}")
    logging.info(f"{'='*60}")

    return results


def main():
    parser = argparse.ArgumentParser(description="RBY1 LIBERO Evaluation")
    parser.add_argument("--model_name", type=str, required=True,
                        help="Model tag for output naming (e.g., pi05_base, pi05_libero)")
    parser.add_argument("--flip", action="store_true", default=False,
                        help="Apply 180° flip ([::-1,::-1]) to model input images")
    parser.add_argument("--no_flip", dest="flip", action="store_false")
    parser.add_argument("--hflip", action="store_true", default=False,
                        help="Apply horizontal (left-right) flip to model input images")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--task_suite", type=str, default="libero_goal")
    parser.add_argument("--task_ids", type=int, nargs="*", default=[0],
                        help="Task IDs to evaluate (default: [0] = 'open middle drawer')")
    parser.add_argument("--num_trials", type=int, default=10)
    parser.add_argument("--replan_steps", type=int, default=5)
    parser.add_argument("--warmup_steps", type=int, default=30)
    parser.add_argument("--wait_steps", type=int, default=10)
    parser.add_argument("--resize", type=int, default=224)
    parser.add_argument("--output_dir", type=str,
                        default="/home/user/molmo_ws/rby1_LIBERO/experiments/openpi/eval/eval_results")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
