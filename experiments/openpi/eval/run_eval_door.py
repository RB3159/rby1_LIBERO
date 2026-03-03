#!/usr/bin/env python3
"""
Evaluate pi0.5 on robosuite Door task with RBY1 robot.

Usage (client — libero_venv):
    MUJOCO_GL=egl /home/user/molmo_ws/libero_venv/bin/python3 run_eval_door.py \
        --model_name pi05_libero \
        --flip \
        --num_trials 10 \
        --host localhost --port 8000

Server (venv):
    PYTHONPATH=/home/user/molmo_ws/openpi/src \
    /home/user/molmo_ws/venv/bin/python3 \
        /home/user/molmo_ws/rby1_LIBERO/experiments/openpi/scripts/serve_openpi_rby1.py \
        --config pi05_libero \
        --checkpoint_dir /home/user/.cache/openpi/openpi-assets/checkpoints/pi05_libero \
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

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio
import numpy as np
import robosuite as suite
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _wsclient
import tqdm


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


def resize_uint8(img, size):
    return image_tools.convert_to_uint8(
        image_tools.resize_with_pad(img, size, size)
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_eval(args):
    np.random.seed(args.seed)
    logging.basicConfig(level=logging.INFO, force=True)

    flip_tag = "flip180" if args.flip else "noflip"
    tag = f"{args.model_name}_{flip_tag}_door"
    out_dir = pathlib.Path(args.output_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"=== Evaluation: {tag} ===")
    logging.info(f"  Task        : Door (robosuite)")
    logging.info(f"  Robot       : RBY1RightArm")
    logging.info(f"  Flip        : {'180°' if args.flip else 'none'}")
    logging.info(f"  Trials      : {args.num_trials}")
    logging.info(f"  Max steps   : {args.max_steps}")
    logging.info(f"  Prompt      : {args.prompt}")
    logging.info(f"  Output      : {out_dir}")

    # Create env
    env = suite.make(
        "Door",
        robots="RBY1RightArm",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_head", "robot0_eye_in_right_hand"],
        camera_heights=256,
        camera_widths=256,
        reward_shaping=True,
        control_freq=20,
    )

    client = _wsclient.WebsocketClientPolicy(args.host, args.port)

    total_episodes = 0
    total_successes = 0
    results = {}

    for trial in tqdm.tqdm(range(args.num_trials), desc="Door"):
        obs = env.reset()

        # Warmup
        for _ in range(args.warmup_steps):
            obs, _, done, _ = env.step(np.zeros(env.action_dim))
            if done:
                break

        action_plan = collections.deque()
        replay_frames = []
        init_eef = None
        success = False

        for t in range(args.max_steps):
            try:
                # Raw images from MuJoCo
                agent_raw = obs["agentview_image"]
                wrist_raw = obs["robot0_eye_in_right_hand_image"]
                head_raw = obs.get("robot0_eye_in_head_image", agent_raw)

                # Model input: optionally flip
                if args.flip:
                    agent_model = np.ascontiguousarray(agent_raw[::-1, ::-1])
                    wrist_model = np.ascontiguousarray(wrist_raw[::-1, ::-1])
                else:
                    agent_model = agent_raw
                    wrist_model = wrist_raw

                agent_rsz = resize_uint8(agent_model, args.resize)
                wrist_rsz = resize_uint8(wrist_model, args.resize)

                # Visualization: always upright
                agent_vis = resize_uint8(np.ascontiguousarray(agent_raw[::-1, ::-1]), args.resize)
                head_vis = resize_uint8(np.ascontiguousarray(head_raw[::-1, ::-1]), args.resize)
                wrist_vis = resize_uint8(np.ascontiguousarray(wrist_raw[::-1, ::-1]), args.resize)

                composite = np.concatenate([agent_vis, head_vis, wrist_vis], axis=1)
                eef = obs["robot0_eef_pos"]
                if init_eef is None:
                    init_eef = eef.copy()
                disp = np.linalg.norm(eef - init_eef)

                # Overlay info
                handle_pos = obs.get("handle_pos", np.zeros(3))
                hinge_qpos = float(obs.get("hinge_qpos", 0.0))
                cv2.putText(composite, f"eef:[{eef[0]:.2f},{eef[1]:.2f},{eef[2]:.2f}] d={disp:.3f}",
                            (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 0), 1)
                cv2.putText(composite, f"t={t} hinge={hinge_qpos:.2f} {tag}",
                            (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 0), 1)
                replay_frames.append(composite)

                # Query policy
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
                        "prompt": args.prompt,
                    }
                    chunk = client.infer(element)["actions"]
                    assert len(chunk) >= args.replan_steps
                    action_plan.extend(chunk[:args.replan_steps])

                    if t <= args.replan_steps:
                        logging.info(f"  state: {raw_state.round(3)}")
                        logging.info(f"  action[0]: {chunk[0].round(4)}")
                        logging.info(f"  handle_pos: {handle_pos.round(3)}")

                action = action_plan.popleft()
                obs, reward, done, info = env.step(action.tolist())

                if env._check_success():
                    success = True
                    break
                if done:
                    break

            except Exception as e:
                logging.error(f"Exception at t={t}: {e}")
                break

        total_episodes += 1
        if success:
            total_successes += 1

        suffix = "success" if success else "failure"
        vid_name = f"trial{trial}_{suffix}.mp4"
        vid_path = out_dir / vid_name
        if replay_frames:
            imageio.mimwrite(str(vid_path), replay_frames, fps=10)
        logging.info(f"  Trial {trial}: {suffix} ({len(replay_frames)} frames)")
        logging.info(f"  Running: {total_successes}/{total_episodes} = {total_successes/total_episodes*100:.1f}%")

    env.close()

    overall_rate = total_successes / total_episodes if total_episodes else 0.0
    results["door"] = {
        "successes": total_successes,
        "trials": args.num_trials,
        "rate": overall_rate,
    }
    results["config"] = {
        "model_name": args.model_name,
        "flip": args.flip,
        "prompt": args.prompt,
        "num_trials": args.num_trials,
        "max_steps": args.max_steps,
        "replan_steps": args.replan_steps,
        "warmup_steps": args.warmup_steps,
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
    parser = argparse.ArgumentParser(description="RBY1 Door Evaluation")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--flip", action="store_true", default=False,
                        help="Apply 180° flip to model input images")
    parser.add_argument("--no_flip", dest="flip", action="store_false")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt", type=str, default="open the door",
                        help="Language prompt for the policy")
    parser.add_argument("--num_trials", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=300)
    parser.add_argument("--replan_steps", type=int, default=5)
    parser.add_argument("--warmup_steps", type=int, default=30)
    parser.add_argument("--resize", type=int, default=224)
    parser.add_argument("--output_dir", type=str,
                        default="/home/user/molmo_ws/rby1_LIBERO/experiments/openpi/eval/eval_results")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
