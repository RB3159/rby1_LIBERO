#!/bin/bash
# ============================================================
# Start OpenPI pi0.5 Serving (LIBERO fine-tuned checkpoint)
# ============================================================
# Usage:
#   bash experiments/openpi/run_server.sh [checkpoint]
#
# checkpoint options:
#   libero  (default) - pi05_libero (LIBERO fine-tuned)
#   base              - pi05_base (base model)
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE="$(cd "$REPO_ROOT/.." && pwd)"

CHECKPOINT=${1:-libero}

if [ "$CHECKPOINT" = "libero" ]; then
    CKPT_DIR="gs://openpi-assets/checkpoints/pi05_libero"
elif [ "$CHECKPOINT" = "base" ]; then
    CKPT_DIR="gs://openpi-assets/checkpoints/pi05_base"
else
    CKPT_DIR="$CHECKPOINT"
fi

echo "Starting OpenPI server..."
echo "  Config: pi05_libero"
echo "  Checkpoint: $CKPT_DIR"
echo "  Port: 8000"
echo ""

cd "$WORKSPACE"
PYTHONPATH="$WORKSPACE/openpi/src" \
"$WORKSPACE/venv/bin/python3" \
    "$REPO_ROOT/experiments/openpi/scripts/serve_openpi_rby1.py" \
    --config pi05_libero \
    --checkpoint_dir "$CKPT_DIR" \
    --port 8000
