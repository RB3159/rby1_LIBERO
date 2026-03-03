# RBY1 LIBERO Evaluation (OpenPI pi0.5)

This branch contains everything needed to reproduce the RBY1 robot evaluation on LIBERO benchmark tasks using the OpenPI pi0.5 VLA model.

## Quick Start

### 1. Clone
```bash
git clone -b libero_eval https://github.com/RB3159/rby1_LIBERO.git
cd rby1_LIBERO
```

### 2. Setup
```bash
bash experiments/openpi/setup_eval.sh
```
This will:
- Create `libero_venv` (Python 3.10 venv for LIBERO + robosuite eval)
- Install robosuite 1.4.1 and patch it with RBY1 robot files
- Clone OpenPI and patch it with RBY1 policy support
- Copy norm stats for domain scaling

### 3. Start Server (Terminal 1)
```bash
bash experiments/openpi/run_server.sh
# or: bash experiments/openpi/run_server.sh base  (for pi05_base checkpoint)
```

### 4. Run Evaluation (Terminal 2)
```bash
bash experiments/openpi/run_eval_libero.sh my_eval_run
```
Results (MP4 videos) will be saved to `../data/libero/my_eval_run/`.

## What's Inside

### Directory Structure
```
experiments/openpi/
├── setup_eval.sh              # One-shot setup script
├── run_server.sh              # Start pi0.5 inference server
├── run_eval_libero.sh         # Run 5-task x 3-trial evaluation
├── scripts/
│   └── serve_openpi_rby1.py   # Server launch script
├── eval/
│   ├── eval_rby1_libero.py    # Main eval script (DomainScaler)
│   ├── run_eval.py            # Alternative eval script
│   └── run_eval_door.py       # Door-only eval
├── assets/
│   └── libero_rby1_norm_stats.json  # RBY1 action/state statistics
└── pip_patches/
    ├── robosuite/             # Patched robosuite files
    │   ├── models/assets/robots/rby1/robot.xml
    │   ├── models/robots/manipulators/rby1_robot.py
    │   └── controllers/config/robots/default_rby1_single.json
    └── openpi/                # Patched openpi files
        ├── policies/rby1_policy.py
        ├── config.py
        ├── checkpoints.py
        ├── data_loader.py
        ├── array_typing.py
        ├── serve_policy.py
        └── train.py
```

### Key Configuration
- **Robot**: RBY1 right arm (7-DOF + parallel gripper)
- **Controller**: OSC_POSE, kp=1000
- **Spawn qpos**: `[0.2376, -0.3621, 0.0154, -1.4997, 1.9642, 0.2447, -0.1384]`
- **Cameras**: agentview, eye_in_head, eye_in_right_hand
- **Wrist camera**: `pos="0 0.05 -0.04" quat="1 0 0 0"`
- **DomainScaler**: Affine mapping from Panda (train) to RBY1 (eval) domains
- **Model**: pi0.5 with LIBERO fine-tuning (`pi05_libero` config)

### LIBERO Tasks (libero_goal, 0-4)
0. Open the middle drawer of the cabinet
1. Put the bowl on the stove
2. Turn on the stove
3. Put the cream cheese in the bowl
4. Put the wine bottle on the rack

## Requirements
- Ubuntu 22.04
- Python 3.10
- NVIDIA GPU (tested on RTX 5090, 32GB VRAM)
- CUDA 12.x
- ~15GB disk space for model checkpoints (downloaded automatically)

## Notes
- The eval uses **pip-installed robosuite** (not the git submodule). The setup script patches it automatically.
- The server downloads the pi0.5 checkpoint on first run (~12GB).
- Videos are named `rby1_<task>_ep<N>_success.mp4` or `..._failure.mp4`.
