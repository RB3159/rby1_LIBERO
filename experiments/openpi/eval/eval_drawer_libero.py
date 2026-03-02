#!/usr/bin/env python3
"""
Drawer Opening Evaluation on LIBERO with OpenPI (pi0.5)

Uses the standard LIBERO Franka robot (not RBY1) with pi05_libero checkpoint,
which is the SOTA model already trained on all LIBERO tasks including drawer tasks.

Usage:
  # Terminal 1: Start OpenPI server
  cd /home/user/molmo_ws
  source venv/bin/activate
  python3 serve_openpi_rby1.py --config pi05_libero

  # Terminal 2: Run drawer eval
  cd /home/user/molmo_ws
  source venv/bin/activate
  python3 eval_drawer_libero.py

  # Or run a specific drawer task:
  python3 eval_drawer_libero.py --task_suite libero_goal --task_id 0
  python3 eval_drawer_libero.py --task_suite libero_goal --task_id 3
  python3 eval_drawer_libero.py --task_suite libero_10 --task_id 3
"""

import argparse
import collections
import logging
import math
import os
import pathlib
import sys

import imageio
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm

# Ensure LIBERO is importable
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256

# Drawer-related tasks across LIBERO suites
DRAWER_TASKS = {
    "libero_goal": {
        0: "open the middle drawer of the cabinet",
        3: "open the top drawer and put the bowl inside",
    },
    "libero_10": {
        3: "put the black bowl in the bottom drawer of the cabinet and close it",
    },
}

MAX_STEPS_MAP = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def get_libero_env(task, resolution, seed):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": str(task_bddl_file),
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task_description


def quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def run_episode(env, client, task_description, initial_state, max_steps,
                num_steps_wait=10, resize_size=224, replan_steps=5):
    """Run a single episode. Returns (success, replay_images)."""
    env.reset()
    obs = env.set_init_state(initial_state)

    action_plan = collections.deque()
    replay_images = []
    t = 0

    while t < max_steps + num_steps_wait:
        # Wait for objects to stabilize
        if t < num_steps_wait:
            obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
            t += 1
            continue

        # Preprocess images (rotate 180 to match training)
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(img, resize_size, resize_size)
        )
        wrist_img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(wrist_img, resize_size, resize_size)
        )
        replay_images.append(img)

        if not action_plan:
            # Build observation dict
            element = {
                "observation/image": img,
                "observation/wrist_image": wrist_img,
                "observation/state": np.concatenate((
                    obs["robot0_eef_pos"],
                    quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                )),
                "prompt": str(task_description),
            }

            try:
                action_chunk = client.infer(element)["actions"]
                assert len(action_chunk) >= replan_steps
                action_plan.extend(action_chunk[:replan_steps])
            except Exception as e:
                logger.warning(f"Inference error: {e}")
                action_plan.extend([LIBERO_DUMMY_ACTION] * replan_steps)

        action = action_plan.popleft()
        obs, reward, done, info = env.step(action.tolist() if hasattr(action, 'tolist') else action)

        if done:
            return True, replay_images

        t += 1

    return False, replay_images


def main():
    parser = argparse.ArgumentParser(description="LIBERO Drawer Opening Evaluation")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--task_suite", type=str, default="libero_goal",
                        choices=list(MAX_STEPS_MAP.keys()))
    parser.add_argument("--task_id", type=int, default=None,
                        help="Specific task ID. If omitted, runs all drawer tasks in the suite.")
    parser.add_argument("--num_trials", type=int, default=20,
                        help="Number of episodes per task")
    parser.add_argument("--replan_steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--video_dir", type=str, default="data/libero/drawer_videos")
    parser.add_argument("--all_tasks", action="store_true",
                        help="Run ALL tasks in the suite, not just drawer tasks")
    args = parser.parse_args()

    np.random.seed(args.seed)
    pathlib.Path(args.video_dir).mkdir(parents=True, exist_ok=True)

    # Connect to OpenPI server
    logger.info(f"Connecting to OpenPI server at {args.host}:{args.port}...")
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    logger.info("Connected!")

    # Initialize LIBERO
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite]()
    max_steps = MAX_STEPS_MAP[args.task_suite]

    # Determine which tasks to run
    if args.task_id is not None:
        task_ids = [args.task_id]
    elif args.all_tasks:
        task_ids = list(range(task_suite.n_tasks))
    else:
        # Only drawer-related tasks
        drawer_ids = DRAWER_TASKS.get(args.task_suite, {})
        if drawer_ids:
            task_ids = list(drawer_ids.keys())
        else:
            logger.warning(f"No pre-defined drawer tasks for {args.task_suite}. Running all tasks.")
            task_ids = list(range(task_suite.n_tasks))

    # Run evaluation
    total_episodes, total_successes = 0, 0
    results_per_task = {}

    for task_id in task_ids:
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

        logger.info(f"\n{'='*60}")
        logger.info(f"Task {task_id}: {task_description}")
        logger.info(f"{'='*60}")

        task_successes = 0
        for ep_idx in tqdm.tqdm(range(args.num_trials), desc=f"Task {task_id}"):
            init_state = initial_states[ep_idx % len(initial_states)]
            success, replay_images = run_episode(
                env, client, task_description, init_state,
                max_steps=max_steps, replan_steps=args.replan_steps,
            )

            if success:
                task_successes += 1
                total_successes += 1
            total_episodes += 1

            suffix = "success" if success else "failure"
            tag = task_description.replace(" ", "_")[:50]
            video_path = pathlib.Path(args.video_dir) / f"task{task_id}_{tag}_ep{ep_idx}_{suffix}.mp4"
            if replay_images:
                imageio.mimwrite(str(video_path), [np.asarray(x) for x in replay_images], fps=10)

            logger.info(f"  Ep {ep_idx}: {'SUCCESS' if success else 'FAIL'}")

        rate = task_successes / args.num_trials * 100
        results_per_task[task_id] = (task_successes, args.num_trials, rate)
        logger.info(f"Task {task_id} result: {task_successes}/{args.num_trials} ({rate:.1f}%)")
        env.close()

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info(f"RESULTS SUMMARY")
    logger.info(f"{'='*60}")
    for tid, (succ, total, rate) in results_per_task.items():
        task = task_suite.get_task(tid)
        logger.info(f"  Task {tid}: {succ}/{total} ({rate:.1f}%) — {task.language}")
    logger.info(f"  TOTAL: {total_successes}/{total_episodes} ({total_successes/max(total_episodes,1)*100:.1f}%)")
    logger.info(f"Videos saved to: {args.video_dir}")


if __name__ == "__main__":
    main()
