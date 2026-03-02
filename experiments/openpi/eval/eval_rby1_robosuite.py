#!/usr/bin/env python3
"""
Evaluate RBY1 bimanual LoRA policy in robosuite TwoArmLift environment.

The model was trained on "Open the drawer" task with real RBY1 data.
Since robosuite doesn't have a drawer env, we use TwoArmLift with RBY1BothArms
to verify the model produces reasonable joint-space actions.

Key mapping:
  - Model outputs: absolute joint positions (16D)
    [right_arm_0..6, left_arm_0..6, right_gripper, left_gripper]
  - Robosuite JOINT_POSITION: delta actions [-1, 1] mapped to [-0.05, 0.05] rad
    [right_arm_0..6, right_gripper, left_arm_0..6, left_gripper]
  - We compute: delta = predicted_abs - current_abs, then scale to [-1, 1]
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

os.environ.setdefault("DISPLAY", ":1")
sys.path.insert(0, "/home/user/molmo_ws/openpi")

from openpi_client import websocket_client_policy


def create_env(task="TwoArmLift", render=False):
    """Create robosuite environment with RBY1BothArms."""
    import robosuite as suite

    controller_cfg = suite.load_controller_config(default_controller="JOINT_POSITION")

    env = suite.make(
        env_name=task,
        robots="RBY1BothArms",
        has_renderer=render,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_right_hand", "robot0_eye_in_head"],
        camera_heights=480,
        camera_widths=640,
        controller_configs=controller_cfg,
        horizon=500,
    )
    return env


def get_state_from_obs(obs):
    """Extract 16D state vector from robosuite observation.

    Our model expects: [right_arm_0..6, left_arm_0..6, right_gripper, left_gripper]
    Robosuite gives: robot0_joint_pos_{cos,sin} (14,) + grippers (2, each)
    """
    cos_vals = obs["robot0_joint_pos_cos"]  # (14,) = [right_0..6, left_0..6]
    sin_vals = obs["robot0_joint_pos_sin"]  # (14,)
    joint_angles = np.arctan2(sin_vals, cos_vals)  # (14,)

    # Grippers: robosuite gives qpos (2,) for each, we use the first value
    right_grip = obs["robot0_right_gripper_qpos"][0]
    left_grip = obs["robot0_left_gripper_qpos"][0]

    # State: [right_arm_0..6, left_arm_0..6, right_gripper, left_gripper]
    state = np.concatenate([joint_angles, [right_grip, left_grip]])
    return state.astype(np.float32)


def abs_to_delta(predicted_abs, current_state):
    """Convert absolute joint target to delta action for robosuite.

    robosuite JOINT_POSITION controller: input [-1, 1] → output [-0.05, 0.05] rad
    So delta_rad / 0.05 gives the [-1, 1] range.
    """
    # Extract arm joints (14) and grippers (2) separately
    pred_arms = predicted_abs[:14]
    pred_grippers = predicted_abs[14:16]

    curr_arms = current_state[:14]
    curr_grippers = current_state[14:16]

    # Compute delta for arms
    delta_arms = pred_arms - curr_arms
    # Scale to [-1, 1] (0.05 rad max per step)
    delta_scaled = np.clip(delta_arms / 0.05, -1.0, 1.0)

    # Grippers: direct pass-through (robosuite gripper = [-1, 1])
    # Our data has gripper values in [0, ~0.64] range
    # robosuite expects [-1, 1] where -1=close, 1=open
    grip_right = np.clip(pred_grippers[0] * 2 - 1, -1.0, 1.0)
    grip_left = np.clip(pred_grippers[1] * 2 - 1, -1.0, 1.0)

    # Robosuite TwoArm action layout:
    # [right_arm_0..6, right_gripper, left_arm_0..6, left_gripper]
    action = np.concatenate([
        delta_scaled[:7],    # right arm deltas
        [grip_right],        # right gripper
        delta_scaled[7:14],  # left arm deltas
        [grip_left],         # left gripper
    ])
    return action.astype(np.float64)


def run_episode(env, policy, prompt="open the drawer", max_steps=200, save_video=True, episode_idx=0):
    """Run a single evaluation episode."""
    obs = env.reset()
    state = get_state_from_obs(obs)

    frames = []
    rewards = []
    actions_log = []

    print(f"\n=== Episode {episode_idx} ===")
    print(f"Initial state (first 4): {state[:4]}")

    for step in range(max_steps):
        # Get camera images (HWC, uint8)
        cam_high = obs["agentview_image"][::-1]  # flip vertically (robosuite convention)
        cam_right = obs["robot0_eye_in_right_hand_image"][::-1]
        cam_head = obs["robot0_eye_in_head_image"][::-1]

        # Build observation for the model
        model_obs = {
            "state": state,
            "images": {
                "cam_high": cam_high,
                "cam_left_wrist": cam_head,       # map head camera → left wrist slot
                "cam_right_wrist": cam_right,     # right hand camera → right wrist slot
            },
            "prompt": prompt,
        }

        # Get action from policy
        t0 = time.time()
        result = policy.infer(model_obs)
        infer_time = time.time() - t0
        predicted_actions = result["actions"]  # (horizon, 16) absolute joint positions

        # Use only the first action
        target = predicted_actions[0]

        # Convert to robosuite delta action
        action = abs_to_delta(target, state)

        # Step environment
        obs, reward, done, info = env.step(action)
        state = get_state_from_obs(obs)
        rewards.append(reward)
        actions_log.append(target.copy())

        if step % 20 == 0:
            print(f"  Step {step:3d}: reward={reward:.3f}, "
                  f"action_norm={np.linalg.norm(target[:14] - state[:14]):.4f}, "
                  f"infer={infer_time:.2f}s")

        if save_video:
            frame = cam_high.copy()
            # Add info text
            cv2.putText(frame, f"Step {step} R={reward:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        if done:
            print(f"  Episode done at step {step}")
            break

    total_reward = sum(rewards)
    print(f"  Total reward: {total_reward:.3f}")
    print(f"  Mean reward: {np.mean(rewards):.4f}")
    print(f"  Max reward: {np.max(rewards):.4f}")

    # Save video
    if save_video and frames:
        os.makedirs("eval_videos", exist_ok=True)
        video_path = f"eval_videos/rby1_bimanual_ep{episode_idx}.mp4"
        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
        for f in frames:
            writer.write(f)
        writer.release()
        print(f"  Video saved: {video_path}")

    return {
        "total_reward": total_reward,
        "mean_reward": np.mean(rewards),
        "max_reward": np.max(rewards),
        "steps": len(rewards),
        "actions": np.array(actions_log),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0", help="Policy server host")
    parser.add_argument("--port", type=int, default=8000, help="Policy server port")
    parser.add_argument("--prompt", default="open the drawer", help="Task prompt")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes")
    parser.add_argument("--max-steps", type=int, default=200, help="Max steps per episode")
    parser.add_argument("--task", default="TwoArmLift", help="Robosuite task")
    parser.add_argument("--no-video", action="store_true", help="Disable video saving")
    parser.add_argument("--render", action="store_true", help="Enable GUI rendering")
    args = parser.parse_args()

    # Connect to policy server
    print(f"Connecting to policy server at {args.host}:{args.port}...")
    policy = websocket_client_policy.WebsocketClientPolicy(
        host=args.host, port=args.port,
    )
    print("Connected!")

    # Create environment
    print(f"Creating {args.task} environment with RBY1BothArms...")
    env = create_env(task=args.task, render=args.render)
    print(f"Environment created. Action dim: {env.action_dim}")

    # Run episodes
    results = []
    for ep in range(args.episodes):
        result = run_episode(
            env, policy,
            prompt=args.prompt,
            max_steps=args.max_steps,
            save_video=not args.no_video,
            episode_idx=ep,
        )
        results.append(result)

    # Summary
    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    print(f"Task: {args.task} | Prompt: {args.prompt}")
    print(f"Episodes: {args.episodes} | Max steps: {args.max_steps}")
    rewards = [r["total_reward"] for r in results]
    print(f"Total rewards: {rewards}")
    print(f"Mean total reward: {np.mean(rewards):.4f} ± {np.std(rewards):.4f}")
    print(f"Mean max reward: {np.mean([r['max_reward'] for r in results]):.4f}")

    # Action analysis
    all_actions = np.concatenate([r["actions"] for r in results])
    print(f"\nAction statistics (across all episodes):")
    print(f"  Mean: {all_actions.mean(axis=0)[:4]}...")
    print(f"  Std:  {all_actions.std(axis=0)[:4]}...")
    print(f"  Range: [{all_actions.min():.4f}, {all_actions.max():.4f}]")

    env.close()
    print("\nDone!")


if __name__ == "__main__":
    main()
