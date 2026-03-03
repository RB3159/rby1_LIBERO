#!/bin/bash
# ============================================================
# RBY1 LIBERO Evaluation Setup Script
# ============================================================
# This script sets up the environment for reproducing RBY1 
# LIBERO evaluation with OpenPI (pi0.5).
#
# Prerequisites:
#   - Ubuntu 22.04, Python 3.10
#   - NVIDIA GPU with CUDA support
#   - conda/mamba installed
#
# Usage:
#   cd rby1_LIBERO/experiments/openpi
#   bash setup_eval.sh
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE="$(cd "$REPO_ROOT/.." && pwd)"

echo "============================================"
echo "  RBY1 LIBERO Eval Setup"
echo "============================================"
echo "Script dir : $SCRIPT_DIR"
echo "Repo root  : $REPO_ROOT"
echo "Workspace  : $WORKSPACE"
echo ""

# ---- Step 1: Create libero venv ----
echo "[1/5] Creating libero_venv..."
LIBERO_VENV="$WORKSPACE/libero_venv"
if [ ! -d "$LIBERO_VENV" ]; then
    python3.10 -m venv "$LIBERO_VENV"
    echo "  Created $LIBERO_VENV"
else
    echo "  $LIBERO_VENV already exists, skipping"
fi

echo "[1/5] Installing libero dependencies..."
"$LIBERO_VENV/bin/pip" install --upgrade pip
"$LIBERO_VENV/bin/pip" install numpy==1.24.4 torch torchvision
"$LIBERO_VENV/bin/pip" install robosuite==1.4.1
"$LIBERO_VENV/bin/pip" install openpi-client
"$LIBERO_VENV/bin/pip" install tyro imageio imageio-ffmpeg opencv-python-headless
"$LIBERO_VENV/bin/pip" install -e "$REPO_ROOT"  # Install LIBERO

# ---- Step 2: Patch robosuite with RBY1 files ----
echo ""
echo "[2/5] Patching pip robosuite with RBY1 files..."
ROBOSUITE_ROOT=$("$LIBERO_VENV/bin/python3" -c "import robosuite; import os; print(os.path.dirname(robosuite.__file__))")
echo "  robosuite location: $ROBOSUITE_ROOT"

PATCH_DIR="$SCRIPT_DIR/pip_patches/robosuite"

# robot.xml
cp "$PATCH_DIR/models/assets/robots/rby1/robot.xml" \
   "$ROBOSUITE_ROOT/models/assets/robots/rby1/robot.xml"
echo "  Patched robot.xml"

# rby1_robot.py
cp "$PATCH_DIR/models/robots/manipulators/rby1_robot.py" \
   "$ROBOSUITE_ROOT/models/robots/manipulators/rby1_robot.py"
echo "  Patched rby1_robot.py"

# controller config
cp "$PATCH_DIR/controllers/config/robots/default_rby1_single.json" \
   "$ROBOSUITE_ROOT/controllers/config/robots/default_rby1_single.json"
echo "  Patched default_rby1_single.json"

# ---- Step 3: Clone & setup openpi (server venv) ----
echo ""
echo "[3/5] Setting up OpenPI server..."
OPENPI_DIR="$WORKSPACE/openpi"
SERVER_VENV="$WORKSPACE/venv"

if [ ! -d "$OPENPI_DIR" ]; then
    cd "$WORKSPACE"
    git clone https://github.com/Physical-Intelligence/openpi.git
    echo "  Cloned openpi"
else
    echo "  openpi already exists"
fi

if [ ! -d "$SERVER_VENV" ]; then
    python3.10 -m venv "$SERVER_VENV"
    echo "  Created server venv"
else
    echo "  Server venv already exists"
fi

# Install openpi dependencies
echo "  Installing openpi dependencies (this may take a while)..."
cd "$OPENPI_DIR"
"$SERVER_VENV/bin/pip" install --upgrade pip
"$SERVER_VENV/bin/pip" install -e ".[dev]" 2>/dev/null || "$SERVER_VENV/bin/pip" install -e .

# ---- Step 4: Patch openpi with RBY1 policy & config ----
echo ""
echo "[4/5] Patching openpi with RBY1 support..."
OPENPI_PATCH="$SCRIPT_DIR/pip_patches/openpi"

# rby1_policy.py
cp "$OPENPI_PATCH/policies/rby1_policy.py" \
   "$OPENPI_DIR/src/openpi/policies/rby1_policy.py"
echo "  Patched rby1_policy.py"

# config.py (contains RBY1 training configs)
cp "$OPENPI_PATCH/config.py" \
   "$OPENPI_DIR/src/openpi/training/config.py"
echo "  Patched config.py"

# checkpoints.py
cp "$OPENPI_PATCH/checkpoints.py" \
   "$OPENPI_DIR/src/openpi/training/checkpoints.py"
echo "  Patched checkpoints.py"

# data_loader.py
cp "$OPENPI_PATCH/data_loader.py" \
   "$OPENPI_DIR/src/openpi/training/data_loader.py"
echo "  Patched data_loader.py"

# array_typing.py
cp "$OPENPI_PATCH/array_typing.py" \
   "$OPENPI_DIR/src/openpi/shared/array_typing.py"
echo "  Patched array_typing.py"

# serve_policy.py
cp "$OPENPI_PATCH/serve_policy.py" \
   "$OPENPI_DIR/scripts/serve_policy.py"
echo "  Patched serve_policy.py"

# train.py
cp "$OPENPI_PATCH/train.py" \
   "$OPENPI_DIR/scripts/train.py"
echo "  Patched train.py"

# ---- Step 5: Copy norm stats ----
echo ""
echo "[5/5] Setting up assets..."
mkdir -p "$WORKSPACE/datasets"
cp "$SCRIPT_DIR/assets/libero_rby1_norm_stats.json" \
   "$WORKSPACE/datasets/libero_rby1_norm_stats.json"
echo "  Copied norm stats"

echo ""
echo "============================================"
echo "  Setup Complete!"
echo "============================================"
echo ""
echo "To run evaluation:"
echo "  1. Start the server (in one terminal):"
echo "     bash experiments/openpi/run_server.sh"
echo ""
echo "  2. Run eval (in another terminal):"
echo "     bash experiments/openpi/run_eval_libero.sh"
echo ""
