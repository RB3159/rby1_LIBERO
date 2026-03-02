#!/usr/bin/env python3
"""
Visualize RBY1 bimanual policy evaluation in robosuite.
Creates a multi-view video with 3 cameras + action overlay.
Serves result on a local HTTP server for browser viewing.
"""
import os, sys, time, threading, http.server, socketserver
import cv2
import numpy as np

# Force MuJoCo to use EGL rendering
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("DISPLAY", ":1")
sys.path.insert(0, "/home/user/molmo_ws/openpi")

from openpi_client import websocket_client_policy
import robosuite as suite


def create_env():
    cfg = suite.load_controller_config(default_controller="JOINT_POSITION")
    env = suite.make(
        env_name="TwoArmLift",
        robots="RBY1BothArms",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_right_hand", "robot0_eye_in_head"],
        camera_heights=480,
        camera_widths=640,
        controller_configs=cfg,
        horizon=500,
    )
    return env


def get_state(obs):
    cos_v = obs["robot0_joint_pos_cos"]
    sin_v = obs["robot0_joint_pos_sin"]
    angles = np.arctan2(sin_v, cos_v)
    rg = obs["robot0_right_gripper_qpos"][0]
    lg = obs["robot0_left_gripper_qpos"][0]
    return np.concatenate([angles, [rg, lg]]).astype(np.float32)


def abs_to_delta(pred, cur):
    delta_arms = np.clip((pred[:14] - cur[:14]) / 0.05, -1, 1)
    gr = np.clip(pred[14] * 2 - 1, -1, 1)
    gl = np.clip(pred[15] * 2 - 1, -1, 1)
    return np.concatenate([delta_arms[:7], [gr], delta_arms[7:14], [gl]]).astype(np.float64)


def draw_joint_bars(img, predicted, current, x_start, y_start):
    """Draw joint angle comparison bars."""
    names = ["R0","R1","R2","R3","R4","R5","R6","L0","L1","L2","L3","L4","L5","L6","RG","LG"]
    bar_w, bar_h, gap = 18, 80, 2
    for i, name in enumerate(names):
        x = x_start + i * (bar_w + gap)
        # Normalize to bar height (joint range roughly -3 to 3)
        p_h = int(np.clip((predicted[i] + 3) / 6, 0, 1) * bar_h)
        c_h = int(np.clip((current[i] + 3) / 6, 0, 1) * bar_h)
        # Background
        cv2.rectangle(img, (x, y_start), (x + bar_w, y_start + bar_h), (40, 40, 40), -1)
        # Current (blue)
        cv2.rectangle(img, (x, y_start + bar_h - c_h), (x + bar_w//2, y_start + bar_h), (255, 150, 0), -1)
        # Predicted (green)
        cv2.rectangle(img, (x + bar_w//2, y_start + bar_h - p_h), (x + bar_w, y_start + bar_h), (0, 255, 100), -1)
        # Label
        cv2.putText(img, name, (x, y_start + bar_h + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (200, 200, 200), 1)


def run_visualization(max_steps=150):
    print("Connecting to policy server...", flush=True)
    policy = websocket_client_policy.WebsocketClientPolicy(host="0.0.0.0", port=8000)
    print("Creating environment...", flush=True)
    env = create_env()
    print("Resetting environment...", flush=True)
    obs = env.reset()
    state = get_state(obs)
    print("Environment ready!", flush=True)

    frames = []
    # Canvas: top row = 3 cameras (resized), bottom = joint bars + info
    cam_w, cam_h = 320, 240
    canvas_w = cam_w * 3
    canvas_h = cam_h + 130  # extra space for bars and text

    print(f"Running {max_steps} steps...", flush=True)
    for step in range(max_steps):
        # Get camera images (flip vertically for robosuite)
        img_agent = cv2.resize(obs["agentview_image"][::-1], (cam_w, cam_h))
        img_rhand = cv2.resize(obs["robot0_eye_in_right_hand_image"][::-1], (cam_w, cam_h))
        img_head  = cv2.resize(obs["robot0_eye_in_head_image"][::-1], (cam_w, cam_h))
        if step == 0:
            print("  First frame rendered", flush=True)

        # Infer
        model_obs = {
            "state": state,
            "images": {
                "cam_high": obs["agentview_image"][::-1],
                "cam_left_wrist": obs["robot0_eye_in_head_image"][::-1],
                "cam_right_wrist": obs["robot0_eye_in_right_hand_image"][::-1],
            },
            "prompt": "open the drawer",
        }
        result = policy.infer(model_obs)
        target = result["actions"][0]

        # Step env
        action = abs_to_delta(target, state)
        obs, reward, done, info = env.step(action)
        new_state = get_state(obs)

        # Build canvas
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

        # Top row: cameras
        canvas[0:cam_h, 0:cam_w] = cv2.cvtColor(img_agent, cv2.COLOR_RGB2BGR)
        canvas[0:cam_h, cam_w:2*cam_w] = cv2.cvtColor(img_rhand, cv2.COLOR_RGB2BGR)
        canvas[0:cam_h, 2*cam_w:3*cam_w] = cv2.cvtColor(img_head, cv2.COLOR_RGB2BGR)

        # Camera labels
        for i, label in enumerate(["AgentView", "Right Hand", "Head"]):
            cv2.putText(canvas, label, (i * cam_w + 5, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Joint bars
        draw_joint_bars(canvas, target, state, x_start=20, y_start=cam_h + 10)

        # Info text
        cv2.putText(canvas, f"Step {step:3d}  Reward {reward:.2f}",
                    (canvas_w - 250, cam_h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(canvas, "Blue=Current  Green=Predicted",
                    (canvas_w - 280, cam_h + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        delta_norm = np.linalg.norm(target[:14] - state[:14])
        cv2.putText(canvas, f"Delta norm: {delta_norm:.4f}",
                    (canvas_w - 250, cam_h + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 0), 1)

        frames.append(canvas)
        state = new_state

        if step % 20 == 0:
            print(f"  Step {step:3d}: delta_norm={delta_norm:.4f}")

        if done:
            break

    env.close()

    # Save video
    os.makedirs("eval_videos", exist_ok=True)
    video_path = "eval_videos/rby1_multiview.mp4"
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_path, fourcc, 15, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    print(f"\nVideo saved: {video_path} ({len(frames)} frames)")

    # Also save as web-compatible H.264
    web_path = "eval_videos/rby1_multiview_web.mp4"
    os.system(f"ffmpeg -y -i {video_path} -c:v libx264 -pix_fmt yuv420p -preset fast {web_path} 2>/dev/null")
    if os.path.exists(web_path):
        print(f"Web video: {web_path}")
        return web_path
    return video_path


def serve_video(video_path, port=8888):
    """Create an HTML page and serve the video."""
    html = f"""<!DOCTYPE html>
<html><head><title>RBY1 Eval</title>
<style>body{{background:#111;color:#eee;display:flex;flex-direction:column;align-items:center;font-family:sans-serif;margin:20px}}
video{{max-width:95%;border:2px solid #444;border-radius:8px}}h1{{color:#4fc3f7}}</style></head>
<body><h1>RBY1 Bimanual Policy - Robosuite Evaluation</h1>
<p>Task: TwoArmLift | Prompt: "open the drawer" | Model: pi05_base + LoRA</p>
<video controls autoplay loop><source src="/{os.path.basename(video_path)}" type="video/mp4"></video>
<p>Top: AgentView | Right Hand | Head Camera<br>Bottom: Joint angle bars (Blue=Current, Green=Predicted)</p>
</body></html>"""

    os.makedirs("eval_videos", exist_ok=True)
    with open("eval_videos/index.html", "w") as f:
        f.write(html)

    os.chdir("eval_videos")
    handler = http.server.SimpleHTTPRequestHandler
    with socketserver.TCPServer(("", port), handler) as httpd:
        print(f"\n>>> Video viewer ready at http://localhost:{port}")
        httpd.serve_forever()


if __name__ == "__main__":
    video = run_visualization(max_steps=150)
    serve_video(video, port=8888)
