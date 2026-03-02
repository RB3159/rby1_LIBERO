#!/usr/bin/env python3
"""Test inference for RBY1 bimanual LoRA model.

Loads a sample from the training dataset and runs inference to verify
the model produces reasonable actions.
"""
import numpy as np
import time
import sys
import json

sys.path.insert(0, "/home/user/molmo_ws/openpi")
from openpi_client import websocket_client_policy

# Load state/action from parquet directly, and decode one video frame with cv2
import pandas as pd
import cv2
import glob

ds_path = "/home/user/molmo_ws/datasets/rby1_20260213_102834"

# Load parquet data
parquet_files = sorted(glob.glob(f"{ds_path}/data/**/chunk-*.parquet", recursive=True))
if not parquet_files:
    parquet_files = sorted(glob.glob(f"{ds_path}/**/*.parquet", recursive=True))
print(f"Found {len(parquet_files)} parquet files")

df = pd.read_parquet(parquet_files[0])
print(f"Columns: {list(df.columns)}")
print(f"Rows: {len(df)}")

# Get a sample from the middle
sample_idx = len(df) // 2
row = df.iloc[sample_idx]

# Extract state and action
state_cols = [c for c in df.columns if c.startswith("observation.state")]
action_cols = [c for c in df.columns if c.startswith("action")]

# Try to get state as array
if "observation.state" in df.columns:
    state = np.array(row["observation.state"], dtype=np.float32)
else:
    state = np.array([row[c] for c in sorted(state_cols)], dtype=np.float32)

if "action" in df.columns:
    gt_action = np.array(row["action"], dtype=np.float32)
else:
    gt_action = np.array([row[c] for c in sorted(action_cols)], dtype=np.float32)

print(f"State ({state.shape}): {state[:4]}...")
print(f"GT action ({gt_action.shape}): {gt_action[:4]}...")

# Load video frames using cv2
def load_video_frame(video_path, frame_idx=0):
    """Load a single frame from video file."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print(f"WARNING: Could not read frame {frame_idx} from {video_path}")
        return np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
    # BGR -> RGB
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# Find video files
video_dir = f"{ds_path}/videos"
cam_high_videos = sorted(glob.glob(f"{video_dir}/**/cam_high*.mp4", recursive=True))
cam_left_videos = sorted(glob.glob(f"{video_dir}/**/cam_left_wrist*.mp4", recursive=True))
cam_right_videos = sorted(glob.glob(f"{video_dir}/**/cam_right_wrist*.mp4", recursive=True))

# Find which episode and frame index
ep_idx = int(row.get("episode_index", 0)) if "episode_index" in df.columns else 0
frame_in_ep = int(row.get("frame_index", sample_idx)) if "frame_index" in df.columns else sample_idx

print(f"Episode: {ep_idx}, Frame: {frame_in_ep}")

# Load frames
if cam_high_videos:
    # Pick the right episode video
    vid_idx = min(ep_idx, len(cam_high_videos)-1)
    cam_high_rgb = load_video_frame(cam_high_videos[vid_idx], frame_in_ep)
    cam_left_rgb = load_video_frame(cam_left_videos[vid_idx], frame_in_ep)
    cam_right_rgb = load_video_frame(cam_right_videos[vid_idx], frame_in_ep)
else:
    print("WARNING: No video files found, using random images")
    cam_high_rgb = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
    cam_left_rgb = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
    cam_right_rgb = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)

print(f"State shape: {state.shape}, values: {state[:4]}...")
print(f"GT action shape: {gt_action.shape}, values: {gt_action[:4]}...")
print(f"cam_high shape: {cam_high_rgb.shape}")
print(f"cam_left_wrist shape: {cam_left_rgb.shape}")
print(f"cam_right_wrist shape: {cam_right_rgb.shape}")

# Build observation dict
obs = {
    "state": state.astype(np.float32),
    "images": {
        "cam_high": cam_high_rgb,
        "cam_left_wrist": cam_left_rgb,
        "cam_right_wrist": cam_right_rgb,
    },
    "prompt": "open the drawer",
}

# Connect to server
print("\nConnecting to server...")
policy = websocket_client_policy.WebsocketClientPolicy(
    host="0.0.0.0",
    port=8000,
)

# Get metadata
meta = policy.get_server_metadata()
print(f"Server metadata: {meta}")

# Run inference
print("\nRunning inference...")
t0 = time.time()
result = policy.infer(obs)
t1 = time.time()

actions = result["actions"]
print(f"\nInference time: {t1-t0:.3f}s")
print(f"Action shape: {actions.shape}")
print(f"Action dtype: {actions.dtype}")

# Print first action step
print(f"\n--- First action step ---")
print(f"Predicted: {actions[0]}")
print(f"GT action: {gt_action}")

# Compare action magnitudes
print(f"\n--- Analysis ---")
print(f"Predicted action range: [{actions.min():.4f}, {actions.max():.4f}]")
print(f"Predicted action mean:  {actions.mean():.4f}")
print(f"Predicted action std:   {actions.std():.4f}")
print(f"GT action range: [{gt_action.min():.4f}, {gt_action.max():.4f}]")
print(f"GT action mean:  {gt_action.mean():.4f}")

# Per-joint comparison for first action
print(f"\n--- Per-joint comparison (predicted[0] vs GT) ---")
joint_names = [
    "right_arm_0", "right_arm_1", "right_arm_2", "right_arm_3",
    "right_arm_4", "right_arm_5", "right_arm_6",
    "left_arm_0", "left_arm_1", "left_arm_2", "left_arm_3",
    "left_arm_4", "left_arm_5", "left_arm_6",
    "right_gripper", "left_gripper",
]
for i, name in enumerate(joint_names):
    diff = actions[0, i] - gt_action[i]
    print(f"  {name:>15s}: pred={actions[0,i]:8.4f}  gt={gt_action[i]:8.4f}  diff={diff:+8.4f}")

# Check action horizon trajectory
print(f"\n--- Action horizon trajectory (dim 0: right_arm_0) ---")
for t in range(min(10, actions.shape[0])):
    print(f"  t={t}: {actions[t, 0]:.4f}")

# Multiple inference calls to check consistency
print(f"\n--- Consistency check (3 calls) ---")
for i in range(3):
    r = policy.infer(obs)
    a = r["actions"]
    print(f"  Call {i+1}: action[0,0]={a[0,0]:.4f}  action[0,-1]={a[0,-1]:.4f}  mean={a.mean():.4f}")

print("\nDone!")
