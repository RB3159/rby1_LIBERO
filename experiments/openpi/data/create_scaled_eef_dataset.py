"""
Create a LIBERO-scaled version of the RBY1 EEF dataset.

Problem: The real RBY1 EEF data has action ranges 20~150x smaller than LIBERO.
When LoRA fine-tuning from pi05_libero base, this causes the model to learn
near-zero outputs, destroying the base model's action scale.

Solution:
  - State (absolute positions): Affine transform to match LIBERO range.
  - Action (deltas, zero-centered): Multiplicative scaling ONLY.
    scaled_action = action * (libero_range / rby1_range)
    This preserves zero-centering. Affine would shift zero → LIBERO center ≈ 0.095,
    causing the model to always output a constant non-zero action.
"""

import json
import logging
import pathlib
import shutil

import numpy as np


def load_norm_stats(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    return data.get("norm_stats", data)


def affine_transform(x: np.ndarray, src_q01, src_q99, dst_q01, dst_q99) -> np.ndarray:
    """Map x from [src_q01, src_q99] to [dst_q01, dst_q99]. For absolute values (state)."""
    eps = 1e-8
    normalized = (x - src_q01) / (src_q99 - src_q01 + eps)
    return normalized * (dst_q99 - dst_q01) + dst_q01


def scale_delta(x: np.ndarray, src_q01, src_q99, dst_q01, dst_q99) -> np.ndarray:
    """Multiplicative scaling for zero-centered delta values (actions).
    
    Preserves zero: if x=0, output=0.
    Only scales the magnitude to match the target range.
    """
    eps = 1e-8
    src_range = src_q99 - src_q01 + eps
    dst_range = dst_q99 - dst_q01
    return x * (dst_range / src_range)


def main():
    src_dir = pathlib.Path("/home/user/molmo_ws/datasets/rby1_eef_libero")
    dst_dir = pathlib.Path("/home/user/molmo_ws/datasets/rby1_eef_libero_scaled")

    # Load norm stats
    rby1_ns = load_norm_stats(str(src_dir / "norm_stats.json"))
    libero_ns = load_norm_stats(
        "/home/user/.cache/openpi/openpi-assets/checkpoints/pi05_libero/"
        "assets/physical-intelligence/libero/norm_stats.json"
    )

    # Prepare affine params
    rby1_state_q01 = np.array(rby1_ns["state"]["q01"], dtype=np.float64)
    rby1_state_q99 = np.array(rby1_ns["state"]["q99"], dtype=np.float64)
    libero_state_q01 = np.array(libero_ns["state"]["q01"], dtype=np.float64)
    libero_state_q99 = np.array(libero_ns["state"]["q99"], dtype=np.float64)

    rby1_act_q01 = np.array(rby1_ns["actions"]["q01"], dtype=np.float64)
    rby1_act_q99 = np.array(rby1_ns["actions"]["q99"], dtype=np.float64)
    libero_act_q01 = np.array(libero_ns["actions"]["q01"], dtype=np.float64)
    libero_act_q99 = np.array(libero_ns["actions"]["q99"], dtype=np.float64)

    logging.info(f"State scale ratios: {np.round((libero_state_q99 - libero_state_q01) / (rby1_state_q99 - rby1_state_q01 + 1e-8), 1)}")
    logging.info(f"Action scale ratios: {np.round((libero_act_q99 - libero_act_q01) / (rby1_act_q99 - rby1_act_q01 + 1e-8), 1)}")

    # Create destination
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Copy meta directory
    src_meta = src_dir / "meta"
    dst_meta = dst_dir / "meta"
    if dst_meta.exists():
        shutil.rmtree(dst_meta)
    shutil.copytree(src_meta, dst_meta)

    # Symlink videos (unchanged)
    src_videos = src_dir / "videos"
    dst_videos = dst_dir / "videos"
    if dst_videos.exists():
        dst_videos.unlink() if dst_videos.is_symlink() else shutil.rmtree(dst_videos)
    if src_videos.is_symlink():
        # Follow the original symlink target
        target = src_videos.resolve()
        dst_videos.symlink_to(target)
    else:
        dst_videos.symlink_to(src_videos.resolve())

    # Process data parquet files (contain the actual state/action data)
    data_dir = src_dir / "data"
    dst_data_dir = dst_dir / "data"
    dst_data_dir.mkdir(parents=True, exist_ok=True)

    for chunk_dir in sorted(data_dir.iterdir()):
        if not chunk_dir.is_dir():
            continue
        dst_chunk = dst_data_dir / chunk_dir.name
        dst_chunk.mkdir(parents=True, exist_ok=True)

        for pq_path in sorted(chunk_dir.glob("*.parquet")):
            import pandas as pd
            df = pd.read_parquet(pq_path)

            # Scale states
            if "observation.state" in df.columns:
                states = np.stack(df["observation.state"].values)
                ndim = min(len(rby1_state_q01), states.shape[-1])
                states[:, :ndim] = affine_transform(
                    states[:, :ndim],
                    rby1_state_q01[:ndim],
                    rby1_state_q99[:ndim],
                    libero_state_q01[:ndim],
                    libero_state_q99[:ndim],
                )
                df["observation.state"] = [states[i].astype(np.float32) for i in range(len(states))]

            # Scale actions — multiplicative only (preserve zero-centering for deltas)
            if "action" in df.columns:
                actions = np.stack(df["action"].values)
                ndim = min(len(rby1_act_q01), actions.shape[-1])
                for d in range(ndim):
                    if d == 6:
                        # Gripper: keep as-is (-1/+1)
                        continue
                    actions[:, d] = scale_delta(
                        actions[:, d],
                        rby1_act_q01[d],
                        rby1_act_q99[d],
                        libero_act_q01[d],
                        libero_act_q99[d],
                    )
                df["action"] = [actions[i].astype(np.float32) for i in range(len(actions))]

            df.to_parquet(dst_chunk / pq_path.name)
            logging.info(f"Processed {chunk_dir.name}/{pq_path.name}: {len(df)} rows")

    # Recompute norm stats for the scaled dataset
    all_states = []
    all_actions = []
    for chunk_dir in sorted(dst_data_dir.iterdir()):
        if not chunk_dir.is_dir():
            continue
        for pq_path in sorted(chunk_dir.glob("*.parquet")):
            import pandas as pd
            df = pd.read_parquet(pq_path)
            if "observation.state" in df.columns:
                all_states.append(np.stack(df["observation.state"].values))
            if "action" in df.columns:
                all_actions.append(np.stack(df["action"].values))

    states = np.concatenate(all_states, axis=0)
    actions = np.concatenate(all_actions, axis=0)

    new_norm_stats = {
        "norm_stats": {
            "state": {
                "mean": states.mean(0).tolist(),
                "std": states.std(0).tolist(),
                "q01": np.quantile(states, 0.01, axis=0).tolist(),
                "q99": np.quantile(states, 0.99, axis=0).tolist(),
            },
            "actions": {
                "mean": actions.mean(0).tolist(),
                "std": actions.std(0).tolist(),
                "q01": np.quantile(actions, 0.01, axis=0).tolist(),
                "q99": np.quantile(actions, 0.99, axis=0).tolist(),
            },
        }
    }

    with open(dst_dir / "norm_stats.json", "w") as f:
        json.dump(new_norm_stats, f, indent=2)

    # Print comparison
    print("\n=== SCALED DATASET NORM STATS ===")
    for key in ["state", "actions"]:
        ns = new_norm_stats["norm_stats"][key]
        lib = libero_ns[key]
        print(f"\n{key}:")
        print(f"  Scaled q01: {np.round(ns['q01'], 4)}")
        print(f"  LIBERO q01: {np.round(lib['q01'], 4)}")
        print(f"  Scaled q99: {np.round(ns['q99'], 4)}")
        print(f"  LIBERO q99: {np.round(lib['q99'], 4)}")
        print(f"  Scaled range: {np.round(np.array(ns['q99'])-np.array(ns['q01']), 4)}")
        print(f"  LIBERO range: {np.round(np.array(lib['q99'])-np.array(lib['q01']), 4)}")

    logging.info(f"\nScaled dataset saved to {dst_dir}")
    logging.info(f"Total samples: {len(states)} states, {len(actions)} actions")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
