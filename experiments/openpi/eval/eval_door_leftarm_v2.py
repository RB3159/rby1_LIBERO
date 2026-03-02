#!/usr/bin/env python3
"""
Evaluate RBY1 bimanual LoRA v2 policy in robosuite Door environment.
Same conditions as leftarm_v8: Door + RBY1LeftArm, 90deg rotation,
base_xpos=(-0.15, -0.05, 0), left hand camera, action indices 7:14+15.
"""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/home/user/molmo_ws/openpi")

import numpy as np
import cv2
import robosuite as suite
from openpi_client import websocket_client_policy

# === Config ===
MAX_STEPS = 150
VIDEO_NAME = "rby1_door_leftarm_v2_20k_fixed"
BASE_XPOS = (-0.15, 0.15, 0)
BASE_QUAT = (0.7071068, 0, 0, -0.7071068)  # 90deg CW around Z
# Ready pose for left arm: [0, 5, 0, -120, 0, 70, 0] degrees
LEFT_ARM_READY = np.deg2rad([0.0, 5.0, 0.0, -120.0, 0.0, 70.0, 0.0])
PROMPT = "open the drawer"
HOST, PORT = "0.0.0.0", 8000


def get_state_16d(obs):
    """Build 16D bimanual state from single left arm obs.
    Model expects: [right_arm(7), left_arm(7), right_grip, left_grip]
    """
    cos_v = obs["robot0_joint_pos_cos"]
    sin_v = obs["robot0_joint_pos_sin"]
    left_arm = np.arctan2(sin_v, cos_v).astype(np.float32)
    left_grip = obs["robot0_gripper_qpos"][0].astype(np.float32)
    right_arm = np.zeros(7, dtype=np.float32)
    right_grip = np.float32(0.0)
    return np.concatenate([right_arm, left_arm, [right_grip, left_grip]])


def draw_joint_bars(img, predicted, current, x0, y0):
    names = ["R0","R1","R2","R3","R4","R5","R6",
             "L0","L1","L2","L3","L4","L5","L6","RG","LG"]
    bw, bh, gap = 18, 50, 2
    for i, n in enumerate(names):
        x = x0 + i * (bw + gap)
        ph = int(np.clip((predicted[i] + 3) / 6, 0, 1) * bh)
        ch = int(np.clip((current[i] + 3) / 6, 0, 1) * bh)
        cv2.rectangle(img, (x, y0), (x + bw, y0 + bh), (40, 40, 40), -1)
        cv2.rectangle(img, (x, y0 + bh - ch), (x + bw // 2, y0 + bh), (255, 150, 0), -1)
        cv2.rectangle(img, (x + bw // 2, y0 + bh - ph), (x + bw, y0 + bh), (0, 255, 100), -1)
        cv2.putText(img, n, (x, y0 + bh + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.25, (200, 200, 200), 1)


def main():
    print("Creating Door + RBY1LeftArm env...", flush=True)
    cfg = suite.load_controller_config(default_controller="JOINT_POSITION")
    env = suite.make(
        env_name="Door", robots="RBY1LeftArm",
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_head", "robot0_eye_in_left_hand"],
        camera_heights=480, camera_widths=640,
        controller_configs=cfg, horizon=300,
    )

    # Rotate & reposition directly in sim (v8 conditions)
    obs = env.reset()
    body_id = env.sim.model.body_name2id("robot0_base")
    env.sim.model.body_pos[body_id] = np.array(BASE_XPOS)
    env.sim.model.body_quat[body_id] = np.array(BASE_QUAT)
    # Set left arm to ready pose
    robot = env.robots[0]
    qpos_addrs = robot._ref_joint_pos_indexes
    env.sim.data.qpos[qpos_addrs[:7]] = LEFT_ARM_READY
    env.sim.forward()
    # Re-reset preserving position
    obs = env.reset()
    env.sim.model.body_pos[body_id] = np.array(BASE_XPOS)
    env.sim.model.body_quat[body_id] = np.array(BASE_QUAT)
    env.sim.data.qpos[qpos_addrs[:7]] = LEFT_ARM_READY
    env.sim.forward()
    # Stabilize
    for _ in range(10):
        obs, _, _, _ = env.step(np.zeros(env.action_dim))

    body_id = env.sim.model.body_name2id("robot0_base")
    print(f"Base pos: {env.sim.model.body_pos[body_id]}", flush=True)
    print(f"Base quat: {env.sim.model.body_quat[body_id]}", flush=True)
    print(f"EEF pos: {obs['robot0_eef_pos']}", flush=True)
    latch_id = env.sim.model.body_name2id("Door_latch")
    print(f"Latch pos: {env.sim.data.body_xpos[latch_id]}", flush=True)
    print(f"handle_to_eef: {obs['handle_to_eef_pos']}", flush=True)

    print("Connecting to server...", flush=True)
    policy = websocket_client_policy.WebsocketClientPolicy(host=HOST, port=PORT)

    cam_w, cam_h = 320, 240
    canvas_w = cam_w * 3
    canvas_h = cam_h + 70

    frames = []
    state = get_state_16d(obs)
    print(f"Init left arm: {state[7:14].round(3)}", flush=True)
    print(f"Running {MAX_STEPS} steps...", flush=True)

    for step in range(MAX_STEPS):
        # Camera images with [::-1] flip
        img_a = obs["agentview_image"][::-1].copy()
        img_h = obs["robot0_eye_in_head_image"][::-1].copy()
        img_l = obs["robot0_eye_in_left_hand_image"][::-1].copy()

        result = policy.infer({
            "state": state,
            "images": {
                "cam_high": img_a,
                "cam_left_wrist": img_l,       # LEFT hand camera
                "cam_right_wrist": img_h,      # head as placeholder
            },
            "prompt": PROMPT,
        })
        target = result["actions"][0]

        # LEFT arm: indices 7:14, LEFT gripper: index 15
        left_arm_target = target[7:14]
        left_grip_target = target[15]
        current_left_arm = state[7:14]
        delta = np.clip((left_arm_target - current_left_arm) / 0.05, -1, 1)
        grip = np.clip(left_grip_target * 2 - 1, -1, 1)
        action = np.concatenate([delta, [grip]])

        obs, reward, done, info = env.step(action)
        new_state = get_state_16d(obs)
        delta_norm = np.linalg.norm(left_arm_target - current_left_arm)

        # Canvas: AgentView | Left Hand | Head
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        canvas[0:cam_h, 0:cam_w] = cv2.cvtColor(
            cv2.resize(img_a, (cam_w, cam_h)), cv2.COLOR_RGB2BGR)
        canvas[0:cam_h, cam_w:2*cam_w] = cv2.cvtColor(
            cv2.resize(img_l, (cam_w, cam_h)), cv2.COLOR_RGB2BGR)
        canvas[0:cam_h, 2*cam_w:3*cam_w] = cv2.cvtColor(
            cv2.resize(img_h, (cam_w, cam_h)), cv2.COLOR_RGB2BGR)

        for i, label in enumerate(["AgentView", "Left Hand", "Head"]):
            cv2.putText(canvas, label, (i * cam_w + 5, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        draw_joint_bars(canvas, target, state, 20, cam_h + 5)
        cv2.putText(canvas, f"Step {step:3d} R={reward:.2f} d={delta_norm:.4f}",
                    (canvas_w - 300, cam_h + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv2.putText(canvas, "v2(20k) rot90 leftcam",
                    (canvas_w - 250, cam_h + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
        frames.append(canvas)
        state = new_state

        if step % 20 == 0:
            print(f"  Step {step:3d}: d={delta_norm:.4f} r={reward:.3f} "
                  f"eef={obs['robot0_eef_pos'].round(3)} "
                  f"h2e={obs['handle_to_eef_pos'].round(3)}", flush=True)
        if done:
            print(f"  SUCCESS at step {step}!", flush=True)
            break

    env.close()

    # Save video
    os.makedirs("eval_videos", exist_ok=True)
    out = f"eval_videos/{VIDEO_NAME}.mp4"
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    print(f"Video saved: {out} ({len(frames)} frames)", flush=True)

    web = f"eval_videos/{VIDEO_NAME}_web.mp4"
    os.system(f"ffmpeg -y -i {out} -c:v libx264 -pix_fmt yuv420p -preset fast {web} 2>/dev/null")
    if os.path.exists(web):
        print(f"Web: {web}", flush=True)
    print("Done!", flush=True)


if __name__ == "__main__":
    main()
