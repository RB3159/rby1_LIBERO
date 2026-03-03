#!/usr/bin/env python3
"""
Render initial spawn of RBY1RightArm in LIBERO 'open the middle drawer' task.
Saves agentview + head + wrist camera images for visual verification.

Usage:
    PYTHONPATH="/home/user/molmo_ws/rby1_LIBERO/robosuite:/home/user/molmo_ws/rby1_LIBERO/experiments/LIBERO" \
    MUJOCO_GL=egl \
    /home/user/molmo_ws/libero_venv/bin/python3 check_spawn.py
"""

import sys
import os
import numpy as np

# Paths
sys.path.insert(0, "/home/user/molmo_ws/rby1_LIBERO/robosuite")
sys.path.insert(0, "/home/user/molmo_ws/molmoact/experiments/LIBERO")
os.environ.setdefault("MUJOCO_GL", "egl")

from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
import cv2

ROBOT_NAME = "RBY1RightArm"
TASK_SUITE = "libero_goal"
TASK_ID = 0  # "open the middle drawer of the cabinet"
RESOLUTION = 256
CAMERAS = ["agentview", "robot0_eye_in_head", "robot0_eye_in_right_hand"]
NUM_WARMUP = 30
DUMMY_ACTION = [0.0] * 6 + [-1.0]
OUT_DIR = "/home/user/molmo_ws/rby1_LIBERO/experiments/openpi/eval/spawn_check"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Get task
    bench = benchmark.get_benchmark_dict()[TASK_SUITE]()
    task = bench.get_task(TASK_ID)
    task_name = bench.get_task_names()[TASK_ID]
    from libero.libero import get_libero_path
    bddl_base = get_libero_path("bddl_files")
    task_bddl_file = os.path.join(bddl_base, task.problem_folder, task.bddl_file)
    print(f"Task: {task_name}")
    print(f"BDDL: {task_bddl_file}")

    # Create env
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": RESOLUTION,
        "camera_widths": RESOLUTION,
        "camera_names": CAMERAS,
        "robots": [ROBOT_NAME],
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(7)
    obs = env.reset()

    # Print robot initial state
    print(f"\n=== Robot Initial State ===")
    print(f"EEF pos:  {obs['robot0_eef_pos']}")
    print(f"EEF quat: {obs['robot0_eef_quat']}")
    print(f"Gripper:  {obs['robot0_gripper_qpos']}")
    if "robot0_joint_pos" in obs:
        print(f"Joint pos: {obs['robot0_joint_pos']}")

    # Warmup steps
    for _ in range(NUM_WARMUP):
        obs, _, _, _ = env.step(DUMMY_ACTION)

    print(f"\n=== After {NUM_WARMUP} warmup steps ===")
    print(f"EEF pos:  {obs['robot0_eef_pos']}")
    print(f"EEF quat: {obs['robot0_eef_quat']}")
    print(f"Gripper:  {obs['robot0_gripper_qpos']}")

    # Save camera images
    for cam in CAMERAS:
        img_key = f"{cam}_image"
        if img_key in obs:
            img = obs[img_key]
            # Flip for display (LIBERO renders upside-down for some cameras)
            out_path = os.path.join(OUT_DIR, f"{cam}_raw.png")
            cv2.imwrite(out_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            print(f"Saved: {out_path}")

            # Also save flipped version (as model sees it)
            img_flip = img[::-1, ::-1]
            out_path_flip = os.path.join(OUT_DIR, f"{cam}_flipped.png")
            cv2.imwrite(out_path_flip, cv2.cvtColor(img_flip, cv2.COLOR_RGB2BGR))

    # Save montage
    imgs = []
    for cam in CAMERAS:
        img_key = f"{cam}_image"
        if img_key in obs:
            imgs.append(obs[img_key])
    if imgs:
        montage = np.concatenate(imgs, axis=1)
        out_path = os.path.join(OUT_DIR, "montage_raw.png")
        cv2.imwrite(out_path, cv2.cvtColor(montage, cv2.COLOR_RGB2BGR))
        print(f"\nMontage saved: {out_path}")

        montage_flip = montage[::-1, ::-1]
        out_path = os.path.join(OUT_DIR, "montage_flipped.png")
        cv2.imwrite(out_path, cv2.cvtColor(montage_flip, cv2.COLOR_RGB2BGR))
        print(f"Montage (flipped) saved: {out_path}")

    env.close()
    print("\nDone. Check images in:", OUT_DIR)


if __name__ == "__main__":
    main()
