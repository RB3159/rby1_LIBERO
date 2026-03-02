#!/usr/bin/env python3
"""
Convert RBY1 bimanual joint-space dataset to EEF-space dataset for LIBERO-compatible LoRA training.

Input dataset (rby1_20260213_102834):
  - observation.state: float32[16] (joint positions)
  - observation.eef_pos: float32[12] (right_xyz + right_rpy + left_xyz + left_rpy)
  - action: float32[16] (joint-space targets)

Output dataset:
  - observation.state: float32[8] = [eef_xyz(3), axisangle(3), gripper(1), gripper(1)]
  - action: float32[7] = [delta_eef_xyz(3), delta_axisangle(3), gripper_sign(1)]
  - images: same as source (symlinked)
  - prompts: same as source
"""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation


def rpy_to_axisangle(rpy: np.ndarray) -> np.ndarray:
    """Convert RPY (roll, pitch, yaw) to axis-angle representation."""
    r = Rotation.from_euler("xyz", rpy)
    rotvec = r.as_rotvec()  # axis-angle representation
    return rotvec.astype(np.float32)


def rpy_to_axisangle_batch(rpy_batch: np.ndarray) -> np.ndarray:
    """Convert batch of RPY to axis-angle. rpy_batch: (N, 3)"""
    r = Rotation.from_euler("xyz", rpy_batch)
    return r.as_rotvec().astype(np.float32)


def compute_delta_orientation(rpy_curr: np.ndarray, rpy_next: np.ndarray) -> np.ndarray:
    """
    Compute delta orientation in axis-angle representation.
    delta_R = R_next @ R_curr.T → axis-angle
    """
    R_curr = Rotation.from_euler("xyz", rpy_curr)
    R_next = Rotation.from_euler("xyz", rpy_next)
    R_delta = R_next * R_curr.inv()
    return R_delta.as_rotvec().astype(np.float32)


def compute_delta_orientation_batch(rpy_curr_batch: np.ndarray, rpy_next_batch: np.ndarray) -> np.ndarray:
    """Batch version of delta orientation computation."""
    R_curr = Rotation.from_euler("xyz", rpy_curr_batch)
    R_next = Rotation.from_euler("xyz", rpy_next_batch)
    R_delta = R_next * R_curr.inv()
    return R_delta.as_rotvec().astype(np.float32)


def main():
    src_dir = Path("/home/user/molmo_ws/datasets/rby1_20260213_102834")
    dst_dir = Path("/home/user/molmo_ws/datasets/rby1_eef_libero")

    # Clean and create output
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True)

    # Read source parquet
    src_parquet = src_dir / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(src_parquet)
    n = len(table)
    print(f"Source frames: {n}")

    # Extract arrays
    ep_indices = np.array([table["episode_index"][i].as_py() for i in range(n)])
    frame_indices = np.array([table["frame_index"][i].as_py() for i in range(n)])
    timestamps = np.array([table["timestamp"][i].as_py() for i in range(n)])
    indices = np.array([table["index"][i].as_py() for i in range(n)])
    task_indices = np.array([table["task_index"][i].as_py() for i in range(n)])

    eef_all = np.array([table["observation.eef_pos"][i].as_py() for i in range(n)], dtype=np.float32)
    state_all = np.array([table["observation.state"][i].as_py() for i in range(n)], dtype=np.float32)

    # Right arm EEF: eef_all[:, 0:3] = xyz, eef_all[:, 3:6] = rpy
    right_xyz = eef_all[:, 0:3]
    right_rpy = eef_all[:, 3:6]
    right_gripper = state_all[:, 14:15]  # (N, 1)

    # Convert RPY to axis-angle
    print("Converting RPY to axis-angle...")
    right_axisangle = rpy_to_axisangle_batch(right_rpy)  # (N, 3)

    # Construct state: [eef_xyz(3), axisangle(3), gripper(1), gripper_copy(1)] = 8D
    # LIBERO has gripper_qpos[2] (two finger positions), we duplicate our single value
    new_state = np.concatenate([
        right_xyz,           # 3
        right_axisangle,     # 3
        right_gripper,       # 1
        right_gripper,       # 1 (duplicate for LIBERO compatibility)
    ], axis=1).astype(np.float32)
    print(f"New state shape: {new_state.shape}")  # (N, 8)

    # Compute delta actions per episode
    print("Computing delta EEF actions...")
    new_actions = np.zeros((n, 7), dtype=np.float32)

    unique_eps = np.unique(ep_indices)
    for ep in unique_eps:
        mask = ep_indices == ep
        idx = np.where(mask)[0]

        ep_xyz = right_xyz[idx]
        ep_rpy = right_rpy[idx]
        ep_grip = right_gripper[idx, 0]

        ep_len = len(idx)

        # Delta position: xyz[t+1] - xyz[t]
        delta_xyz = np.zeros((ep_len, 3), dtype=np.float32)
        delta_xyz[:-1] = ep_xyz[1:] - ep_xyz[:-1]
        # Last frame: repeat last delta (or zero)
        delta_xyz[-1] = delta_xyz[-2] if ep_len > 1 else 0.0

        # Delta orientation: proper rotation delta
        delta_ori = np.zeros((ep_len, 3), dtype=np.float32)
        if ep_len > 1:
            delta_ori[:-1] = compute_delta_orientation_batch(ep_rpy[:-1], ep_rpy[1:])
            delta_ori[-1] = delta_ori[-2]

        # Gripper command: map to LIBERO convention (-1 = open, 1 = close)
        # Our gripper values are ~0.003 (always open), threshold at 0.5
        gripper_cmd = np.where(ep_grip > 0.5, 1.0, -1.0).astype(np.float32)

        new_actions[idx] = np.column_stack([delta_xyz, delta_ori, gripper_cmd])

    print(f"New action shape: {new_actions.shape}")  # (N, 7)
    print(f"Action stats: pos_delta_std={new_actions[:,:3].std(0).round(6)}, ori_delta_std={new_actions[:,3:6].std(0).round(6)}")

    # Build new parquet table
    # Keep: episode_index, frame_index, timestamp, index, task_index
    # Replace: observation.state (8D), action (7D)
    # Remove: observation.velocity, observation.effort, observation.eef_pos
    new_columns = {
        "observation.state": pa.array([row.tolist() for row in new_state], type=pa.list_(pa.float32())),
        "action": pa.array([row.tolist() for row in new_actions], type=pa.list_(pa.float32())),
        "timestamp": table["timestamp"],
        "frame_index": table["frame_index"],
        "episode_index": table["episode_index"],
        "index": table["index"],
        "task_index": table["task_index"],
    }
    new_table = pa.table(new_columns)

    # Write parquet
    dst_data_dir = dst_dir / "data" / "chunk-000"
    dst_data_dir.mkdir(parents=True)
    pq.write_table(new_table, dst_data_dir / "file-000.parquet")
    print(f"Wrote {len(new_table)} rows to {dst_data_dir / 'file-000.parquet'}")

    # Symlink videos
    src_videos = src_dir / "videos"
    dst_videos = dst_dir / "videos"
    if src_videos.exists():
        os.symlink(src_videos.resolve(), dst_videos)
        print(f"Symlinked videos: {dst_videos} -> {src_videos.resolve()}")

    # Symlink images if exist
    src_images = src_dir / "images"
    if src_images.exists():
        os.symlink(src_images.resolve(), dst_dir / "images")

    # Copy and update meta
    src_meta = src_dir / "meta"
    dst_meta = dst_dir / "meta"
    dst_meta.mkdir(parents=True)

    # Copy tasks and episodes
    shutil.copy2(src_meta / "tasks.parquet", dst_meta / "tasks.parquet")
    src_episodes = src_meta / "episodes"
    if src_episodes.exists():
        shutil.copytree(src_episodes, dst_meta / "episodes")

    # Update info.json
    with open(src_meta / "info.json") as f:
        info = json.load(f)

    # Update features
    info["features"] = {
        "observation.state": {
            "dtype": "float32",
            "shape": [8],
            "names": {
                "coords": [
                    "eef.x", "eef.y", "eef.z",
                    "eef.ax", "eef.ay", "eef.az",
                    "gripper.pos", "gripper.pos_copy",
                ]
            }
        },
        "action": {
            "dtype": "float32",
            "shape": [7],
            "names": {
                "coords": [
                    "delta_eef.x", "delta_eef.y", "delta_eef.z",
                    "delta_eef.ax", "delta_eef.ay", "delta_eef.az",
                    "gripper.cmd",
                ]
            }
        },
        # Keep image features from source
        "observation.images.cam_high": info["features"]["observation.images.cam_high"],
        "observation.images.cam_right_wrist": info["features"]["observation.images.cam_right_wrist"],
        "observation.images.cam_left_wrist": info["features"]["observation.images.cam_left_wrist"],
        "timestamp": info["features"]["timestamp"],
        "frame_index": info["features"]["frame_index"],
        "episode_index": info["features"]["episode_index"],
        "index": info["features"]["index"],
        "task_index": info["features"]["task_index"],
    }

    with open(dst_meta / "info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"Updated info.json")

    # Compute and save stats.json
    stats = {
        "observation.state": {
            "mean": new_state.mean(0).tolist(),
            "std": new_state.std(0).tolist(),
            "min": new_state.min(0).tolist(),
            "max": new_state.max(0).tolist(),
        },
        "action": {
            "mean": new_actions.mean(0).tolist(),
            "std": new_actions.std(0).tolist(),
            "min": new_actions.min(0).tolist(),
            "max": new_actions.max(0).tolist(),
        },
    }
    with open(dst_meta / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved stats.json")

    # Verify
    print("\n=== Verification ===")
    print(f"State (8D): mean={new_state.mean(0).round(4)}")
    print(f"State (8D): std={new_state.std(0).round(6)}")
    print(f"Action (7D): mean={new_actions.mean(0).round(6)}")
    print(f"Action (7D): std={new_actions.std(0).round(6)}")
    print(f"Action xyz delta range: [{new_actions[:,:3].min():.6f}, {new_actions[:,:3].max():.6f}]")
    print(f"Action ori delta range: [{new_actions[:,3:6].min():.6f}, {new_actions[:,3:6].max():.6f}]")
    print(f"Gripper values: unique={np.unique(new_actions[:,6])}")
    print(f"\nDone! Output: {dst_dir}")


if __name__ == "__main__":
    main()
