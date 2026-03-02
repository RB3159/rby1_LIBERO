#!/usr/bin/env python3
"""
RBY1 + OpenPI (pi0) Evaluation on LIBERO Benchmark

This script replaces MolmoAct inference with OpenPI's pi0 model server
for evaluating the RBY1 robot on LIBERO tasks.

Architecture:
  1. OpenPI server runs separately: serves pi0/pi0-FAST model via WebSocket
  2. This client: runs LIBERO env with RBY1, sends obs -> receives actions

Usage:
  # Terminal 1: Start OpenPI server (in openpi venv)
  cd /home/user/molmo_ws
  source venv/bin/activate
  python3 scripts/serve_openpi_rby1.py

  # Terminal 2: Run evaluation (same venv or system python)
  cd /home/user/molmo_ws
  source venv/bin/activate  
  python3 rby1_openpi_eval.py --task spatial --task_id 0

  # Or run all tasks:
  python3 rby1_openpi_eval.py --task spatial
"""

import argparse
import collections
import logging
import math
import os
import sys
import time

import cv2
import imageio
import numpy as np
from PIL import Image
import tqdm

# Ensure DISPLAY is set for headless rendering
if not os.environ.get("DISPLAY"):
    os.environ["DISPLAY"] = ":1"

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "rby1_LIBERO", "experiments", "libero"))

from openpi_client import websocket_client_policy as wsclient

from libero.libero import benchmark
from rby1_libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    get_libero_wrist_image,
    get_libero_agentview_image,
    save_rollout_video,
    quat2axisangle,
)
from robot_utils import DATE_TIME, set_seed_everywhere

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]  # no-op with gripper open
RESIZE_SIZE = 224  # pi0 expects 224x224


def quat_to_axisangle(quat):
    """Convert quaternion (x,y,z,w) to axis-angle (3D)."""
    return quat2axisangle(quat)


def get_state_vector(obs):
    """
    Build the 8D state vector that OpenPI expects:
      [eef_pos(3), eef_ori_axisangle(3), gripper_qpos(2)]
    """
    eef_pos = obs["robot0_eef_pos"]           # (3,)
    eef_quat = obs["robot0_eef_quat"]         # (4,) xyzw
    eef_axisangle = quat_to_axisangle(eef_quat)  # (3,)
    gripper_qpos = obs["robot0_gripper_qpos"]  # (2,)
    return np.concatenate([eef_pos, eef_axisangle, gripper_qpos]).astype(np.float32)


def preprocess_image(img, size=RESIZE_SIZE):
    """Resize and convert to uint8 (H,W,C)."""
    if img.dtype != np.uint8:
        img = np.clip(img * 255, 0, 255).astype(np.uint8)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LANCZOS4)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def initialize_rby1(env, num_init_steps=30):
    """Warm up the RBY1 robot with no-op actions to stabilize."""
    obs = None
    for _ in range(num_init_steps):
        obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
        if done:
            break
    return obs


# ──────────────────────────────────────────────
# Task suite config
# ──────────────────────────────────────────────
TASK_CONFIGS = {
    "libero_spatial": {"max_steps": 220},
    "libero_object": {"max_steps": 280},
    "libero_goal":   {"max_steps": 300},
    "libero_10":     {"max_steps": 520},
    "libero_90":     {"max_steps": 400},
}


def eval_libero(args):
    """Main evaluation loop."""
    task_suite_name = f"libero_{args.task}"
    seed = args.seed
    set_seed_everywhere(seed)

    # ── Connect to OpenPI server ──
    logger.info(f"Connecting to OpenPI server at {args.host}:{args.port}...")
    client = wsclient.WebsocketClientPolicy(args.host, args.port)
    logger.info("Connected!")

    # ── Initialize LIBERO ──
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[task_suite_name]()
    logger.info(f"Task suite: {task_suite_name}")

    task_config = TASK_CONFIGS.get(task_suite_name, {"max_steps": 300})
    max_steps = task_config["max_steps"]

    # ── Determine tasks to run ──
    if args.task_id is not None:
        task_ids = [args.task_id]
    else:
        task_ids = list(range(task_suite.n_tasks))

    total_episodes, total_successes = 0, 0

    for task_id in task_ids:
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = get_libero_env(task, "openpi-rby1", resolution=256)

        logger.info(f"\n{'='*60}")
        logger.info(f"Task {task_id}: {task_description}")
        logger.info(f"{'='*60}")

        task_successes = 0
        for episode_idx in tqdm.tqdm(range(args.num_trials), desc=f"Task {task_id}"):
            env.reset()
            obs = env.set_init_state(initial_states[episode_idx % len(initial_states)])

            # Warm up RBY1
            obs = initialize_rby1(env, num_init_steps=30)

            action_plan = collections.deque()
            t = 0
            replay_frames = []
            done = False

            while t < max_steps + args.num_steps_wait and not done:
                # Warm-up steps (let objects settle)
                if t < args.num_steps_wait:
                    obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue

                # ── Get observations ──
                # IMPORTANT: rotate 180 degrees to match LIBERO train preprocessing
                agentview = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist_raw = obs.get("robot0_eye_in_right_hand_image",
                                    obs.get("robot0_eye_in_hand_image",
                                    np.zeros((256, 256, 3), dtype=np.uint8)))
                wrist_img = np.ascontiguousarray(np.rot90(wrist_raw, 3))

                img = preprocess_image(agentview, RESIZE_SIZE)
                wrist = preprocess_image(wrist_img, RESIZE_SIZE)
                state = get_state_vector(obs)

                # Save for replay
                replay_frames.append(img.copy())

                if not action_plan:
                    # ── Query OpenPI server ──
                    element = {
                        "observation/image": img,
                        "observation/wrist_image": wrist,
                        "observation/state": state,
                        "prompt": str(task_description),
                    }

                    try:
                        result = client.infer(element)
                        action_chunk = result["actions"]
                        assert len(action_chunk) >= args.replan_steps, \
                            f"Policy returned {len(action_chunk)} steps, need {args.replan_steps}"
                        action_plan.extend(action_chunk[:args.replan_steps])
                    except Exception as e:
                        logger.warning(f"Inference error: {e}, using dummy action")
                        action_plan.extend([LIBERO_DUMMY_ACTION] * args.replan_steps)

                # ── Execute action ──
                action = action_plan.popleft()
                action = np.array(action, dtype=np.float64)

                # Clip for safety
                action[:6] = np.clip(action[:6], -1.0, 1.0)
                action[6] = np.sign(action[6]) if abs(action[6]) > 0.01 else -1.0

                obs, reward, done, info = env.step(action)
                t += 1

                if done:
                    task_successes += 1
                    total_successes += 1

            total_episodes += 1
            success_str = "SUCCESS" if done else "FAIL"
            logger.info(f"Episode {episode_idx}: {success_str}")

            # Save video
            if args.save_video and replay_frames:
                save_rollout_video(
                    replay_frames, total_episodes, success=done,
                    task_description=task_description,
                    checkpoint="openpi_rby1",
                    task=task_suite_name,
                )

        logger.info(f"Task {task_id} success: {task_successes}/{args.num_trials}")

        env.close()

    logger.info(f"\n{'='*60}")
    logger.info(f"TOTAL: {total_successes}/{total_episodes} "
                f"({total_successes/max(total_episodes,1)*100:.1f}%)")
    logger.info(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="RBY1 + OpenPI LIBERO Evaluation")
    parser.add_argument("--task", type=str, required=True,
                        choices=["spatial", "object", "goal", "10", "90"],
                        help="LIBERO task suite")
    parser.add_argument("--task_id", type=int, default=None,
                        help="Specific task ID (0-9). If omitted, runs all.")
    parser.add_argument("--host", type=str, default="localhost",
                        help="OpenPI server host")
    parser.add_argument("--port", type=int, default=8000,
                        help="OpenPI server port")
    parser.add_argument("--num_trials", type=int, default=50,
                        help="Episodes per task")
    parser.add_argument("--num_steps_wait", type=int, default=10,
                        help="Warm-up steps for simulation")
    parser.add_argument("--replan_steps", type=int, default=5,
                        help="Execute N steps before re-querying model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_video", action="store_true", default=True)
    parser.add_argument("--no_video", action="store_true")
    args = parser.parse_args()

    if args.no_video:
        args.save_video = False

    eval_libero(args)


if __name__ == "__main__":
    main()
