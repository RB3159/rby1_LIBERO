#!/usr/bin/env python3
"""
Visualize RBY1 bimanual policy in robosuite TwoArmLift.
Multi-view (3 cameras) + joint angle bars + action delta overlay.
"""
import os, sys, time
sys.path.insert(0, "/home/user/molmo_ws/openpi")
import numpy as np
import cv2
import robosuite as suite
from openpi_client import websocket_client_policy

MAX_STEPS = 150

def draw_joint_bars(img, predicted, current, x0, y0):
    names = ["R0","R1","R2","R3","R4","R5","R6","L0","L1","L2","L3","L4","L5","L6","RG","LG"]
    bw, bh, gap = 18, 80, 2
    for i, n in enumerate(names):
        x = x0 + i * (bw + gap)
        ph = int(np.clip((predicted[i] + 3) / 6, 0, 1) * bh)
        ch = int(np.clip((current[i] + 3) / 6, 0, 1) * bh)
        cv2.rectangle(img, (x, y0), (x + bw, y0 + bh), (40, 40, 40), -1)
        cv2.rectangle(img, (x, y0 + bh - ch), (x + bw//2, y0 + bh), (255, 150, 0), -1)
        cv2.rectangle(img, (x + bw//2, y0 + bh - ph), (x + bw, y0 + bh), (0, 255, 100), -1)
        cv2.putText(img, n, (x, y0 + bh + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (200, 200, 200), 1)

# --- Setup ---
print("Creating environment...", flush=True)
cfg = suite.load_controller_config(default_controller="JOINT_POSITION")
env = suite.make(
    env_name="TwoArmLift", robots="RBY1BothArms",
    has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
    camera_names=["agentview", "robot0_eye_in_right_hand", "robot0_eye_in_head"],
    camera_heights=480, camera_widths=640, controller_configs=cfg, horizon=500,
)
obs = env.reset()
print("Connecting to server...", flush=True)
policy = websocket_client_policy.WebsocketClientPolicy(host="0.0.0.0", port=8000)

cam_w, cam_h = 320, 240
canvas_w, canvas_h = cam_w * 3, cam_h + 130
frames = []

print(f"Running {MAX_STEPS} steps...", flush=True)
for step in range(MAX_STEPS):
    cos_v = obs["robot0_joint_pos_cos"]
    sin_v = obs["robot0_joint_pos_sin"]
    state = np.concatenate([np.arctan2(sin_v, cos_v),
        [obs["robot0_right_gripper_qpos"][0], obs["robot0_left_gripper_qpos"][0]]]).astype(np.float32)

    img_a = obs["agentview_image"][::-1].copy()
    img_r = obs["robot0_eye_in_right_hand_image"][::-1].copy()
    img_h = obs["robot0_eye_in_head_image"][::-1].copy()

    result = policy.infer({
        "state": state,
        "images": {"cam_high": img_a, "cam_left_wrist": img_h, "cam_right_wrist": img_r},
        "prompt": "open the drawer",
    })
    target = result["actions"][0]

    # Convert to delta action for robosuite
    delta = np.clip((target[:14] - state[:14]) / 0.05, -1, 1)
    gr = np.clip(target[14] * 2 - 1, -1, 1)
    gl = np.clip(target[15] * 2 - 1, -1, 1)
    action = np.concatenate([delta[:7], [gr], delta[7:14], [gl]])

    obs, rew, done, info = env.step(action)
    delta_norm = np.linalg.norm(target[:14] - state[:14])

    # Build canvas
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[0:cam_h, 0:cam_w] = cv2.cvtColor(cv2.resize(img_a, (cam_w, cam_h)), cv2.COLOR_RGB2BGR)
    canvas[0:cam_h, cam_w:2*cam_w] = cv2.cvtColor(cv2.resize(img_r, (cam_w, cam_h)), cv2.COLOR_RGB2BGR)
    canvas[0:cam_h, 2*cam_w:3*cam_w] = cv2.cvtColor(cv2.resize(img_h, (cam_w, cam_h)), cv2.COLOR_RGB2BGR)

    for i, label in enumerate(["AgentView", "Right Hand", "Head"]):
        cv2.putText(canvas, label, (i*cam_w+5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    draw_joint_bars(canvas, target, state, 20, cam_h + 10)
    cv2.putText(canvas, f"Step {step:3d}  R={rew:.2f}  delta={delta_norm:.4f}",
                (canvas_w-300, cam_h+25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    cv2.putText(canvas, "Blue=Current  Green=Predicted",
                (canvas_w-280, cam_h+50), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    frames.append(canvas)

    if step % 20 == 0:
        print(f"  Step {step:3d}: delta_norm={delta_norm:.4f}, reward={rew:.3f}", flush=True)
    if done:
        break

env.close()

# Save video
os.makedirs("eval_videos", exist_ok=True)
out_path = "eval_videos/rby1_multiview.mp4"
h, w = frames[0].shape[:2]
writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
for f in frames:
    writer.write(f)
writer.release()
print(f"\nVideo saved: {out_path} ({len(frames)} frames)", flush=True)

# Convert to H.264 for browser
web_path = "eval_videos/rby1_multiview_web.mp4"
os.system(f"ffmpeg -y -i {out_path} -c:v libx264 -pix_fmt yuv420p -preset fast {web_path} 2>/dev/null")
final = web_path if os.path.exists(web_path) else out_path
print(f"Web-compatible: {final}", flush=True)

# Serve HTML
html = f"""<!DOCTYPE html><html><head><title>RBY1 Eval</title>
<style>body{{background:#111;color:#eee;display:flex;flex-direction:column;align-items:center;font-family:sans-serif;margin:20px}}
video{{max-width:95%;border:2px solid #444;border-radius:8px}}h1{{color:#4fc3f7}}</style></head>
<body><h1>RBY1 Bimanual Policy - Robosuite TwoArmLift</h1>
<p>Prompt: "open the drawer" | Model: pi05_base + LoRA (5000 steps)</p>
<video controls autoplay loop><source src="{os.path.basename(final)}" type="video/mp4"></video>
<p>Top: AgentView | Right Hand | Head | Bottom: Joint bars (Blue=Current, Green=Predicted)</p></body></html>"""
with open("eval_videos/index.html", "w") as f:
    f.write(html)

os.chdir("eval_videos")
import http.server, socketserver
print(f"\n>>> Video viewer: http://localhost:8888", flush=True)
socketserver.TCPServer(("", 8888), http.server.SimpleHTTPRequestHandler).serve_forever()
