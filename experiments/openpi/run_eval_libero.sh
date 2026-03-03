#!/bin/bash
# ============================================================
# Run RBY1 LIBERO Evaluation (5 tasks x 3 trials)
# ============================================================
# Usage:
#   bash experiments/openpi/run_eval_libero.sh [output_name]
#
# Make sure the server is running first:
#   bash experiments/openpi/run_server.sh
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE="$(cd "$REPO_ROOT/.." && pwd)"

OUTPUT_NAME=${1:-rby1_eval}
LIBERO_VENV="$WORKSPACE/libero_venv"

# Check server
if ! nc -z localhost 8000 2>/dev/null; then
    echo "ERROR: Server not running on port 8000"
    echo "Start it first: bash experiments/openpi/run_server.sh"
    exit 1
fi

# Find train norm stats (downloaded by server on first run)
TRAIN_STATS=$(find "$HOME/.cache/openpi" -name "norm_stats.json" -path "*libero*" 2>/dev/null | head -1)
if [ -z "$TRAIN_STATS" ]; then
    echo "WARNING: Train norm stats not found in cache."
    echo "The server should have downloaded them. Checking..."
    TRAIN_STATS="$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json"
fi

EVAL_STATS="$SCRIPT_DIR/assets/libero_rby1_norm_stats.json"

echo "============================================"
echo "  RBY1 LIBERO Evaluation"
echo "============================================"
echo "Tasks: 0 1 2 3 4 (libero_goal)"
echo "Trials per task: 3"
echo "Output: $WORKSPACE/data/libero/$OUTPUT_NAME/"
echo "Train stats: $TRAIN_STATS"
echo "Eval stats: $EVAL_STATS"
echo ""

cd "$WORKSPACE"
mkdir -p "data/libero/$OUTPUT_NAME"

PYTHONPATH="$REPO_ROOT:$WORKSPACE/molmoact/experiments/LIBERO" \
MUJOCO_GL=egl \
"$LIBERO_VENV/bin/python3" "$SCRIPT_DIR/eval/eval_rby1_libero.py" \
    --args.task-suite-name libero_goal \
    --args.task-ids 0 1 2 3 4 \
    --args.num-steps-wait 10 \
    --args.num-trials-per-task 3 \
    --args.video-out-path "data/libero/$OUTPUT_NAME" \
    --args.train-norm-stats "$TRAIN_STATS" \
    --args.eval-norm-stats "$EVAL_STATS"

echo ""
echo "============================================"
echo "  Evaluation Complete"
echo "============================================"
echo "Videos saved to: data/libero/$OUTPUT_NAME/"
echo ""
SUCCESSES=$(ls "data/libero/$OUTPUT_NAME/"*success* 2>/dev/null | wc -l)
FAILURES=$(ls "data/libero/$OUTPUT_NAME/"*failure* 2>/dev/null | wc -l)
TOTAL=$((SUCCESSES + FAILURES))
echo "Results: $SUCCESSES/$TOTAL success"
