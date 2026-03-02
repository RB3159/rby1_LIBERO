#!/bin/bash
# ============================================================================
# RBY1 LoRA Fine-tuning on Custom LeRobot Data
# ============================================================================
#
# Prerequisites:
#   1. pi05_libero checkpoint downloaded
#   2. Your LeRobot dataset ready (local path or HuggingFace repo_id)
#   3. venv activated: source /home/user/molmo_ws/venv/bin/activate
#
# Usage:
#   # Step 1: Compute normalization stats (run once per dataset)
#   bash finetune_lora_rby1.sh norm_stats
#
#   # Step 2: Run LoRA training
#   bash finetune_lora_rby1.sh train
#
#   # Step 3: Evaluate the fine-tuned model
#   bash finetune_lora_rby1.sh eval
#
# To use your own data, set DATASET_REPO_ID below.
# ============================================================================

set -e

# ── Configuration ──
export OPENPI_ROOT="/home/user/molmo_ws/openpi"
export PYTHONPATH="${OPENPI_ROOT}/src:${OPENPI_ROOT}/scripts:${PYTHONPATH}"

# Config name — choose one:
#   pi0_rby1_lora        : LoRA from pi0_base (LIBERO data)
#   pi0_rby1_lora_custom : LoRA from pi05_libero SOTA (custom data)
CONFIG_NAME="${CONFIG_NAME:-pi0_rby1_lora}"

# Training settings
EXP_NAME="${EXP_NAME:-rby1_drawer_lora}"
WANDB="${WANDB:-false}"

# JAX memory settings (for RTX 5090 32GB)
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export JAX_PLATFORMS=cuda

cd "$OPENPI_ROOT"

case "${1:-help}" in
  norm_stats)
    echo "============================================"
    echo "  Computing normalization statistics..."
    echo "  Config: $CONFIG_NAME"
    echo "============================================"
    python3 scripts/compute_norm_stats.py --config-name "$CONFIG_NAME"
    echo "Done! Stats saved."
    ;;

  train)
    echo "============================================"
    echo "  Starting LoRA Fine-tuning"
    echo "  Config: $CONFIG_NAME"
    echo "  Experiment: $EXP_NAME"
    echo "  Wandb: $WANDB"
    echo "============================================"
    
    WANDB_FLAG=""
    if [ "$WANDB" = "false" ]; then
      WANDB_FLAG="--config.wandb-enabled=false"
    fi

    python3 scripts/train.py "$CONFIG_NAME" \
      --exp-name="$EXP_NAME" \
      $WANDB_FLAG \
      --overwrite
    ;;

  eval)
    echo "============================================"
    echo "  Evaluating fine-tuned model"
    echo "============================================"
    
    # Find the latest checkpoint
    CKPT_DIR=$(ls -td checkpoints/${CONFIG_NAME}/${EXP_NAME}/step_* 2>/dev/null | head -1)
    if [ -z "$CKPT_DIR" ]; then
      CKPT_DIR="checkpoints/${CONFIG_NAME}/${EXP_NAME}"
    fi
    echo "  Checkpoint: $CKPT_DIR"
    
    # Start server with the fine-tuned checkpoint
    echo "  Starting OpenPI server with fine-tuned model..."
    echo ""
    echo "  In another terminal, run:"
    echo "    cd /home/user/molmo_ws"
    echo "    source venv/bin/activate"
    echo "    python3 eval_drawer_libero.py --task_suite libero_goal --task_id 0"
    echo ""
    
    python3 -c "
import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'scripts')
from openpi.serving import websocket_policy_server
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config
import logging
logging.basicConfig(level=logging.INFO, force=True)

config = _config.get_config('$CONFIG_NAME')
policy = _policy_config.create_trained_policy(config, '$CKPT_DIR')
server = websocket_policy_server.WebsocketPolicyServer(
    policy=policy, host='0.0.0.0', port=8000, metadata=policy.metadata
)
logging.info('Server ready on port 8000')
server.serve_forever()
"
    ;;

  serve_pretrained)
    echo "============================================"
    echo "  Serving pre-trained pi05_libero model"
    echo "============================================"
    python3 /home/user/molmo_ws/serve_openpi_rby1.py \
      --config pi05_libero \
      --checkpoint_dir "gs://openpi-assets/checkpoints/pi05_libero"
    ;;

  *)
    echo "Usage: bash finetune_lora_rby1.sh {norm_stats|train|eval|serve_pretrained}"
    echo ""
    echo "Commands:"
    echo "  norm_stats       Compute normalization statistics for your dataset"
    echo "  train            Run LoRA fine-tuning"
    echo "  eval             Serve fine-tuned model for evaluation"
    echo "  serve_pretrained Serve the pre-trained pi05_libero model (no fine-tuning)"
    echo ""
    echo "Environment variables:"
    echo "  CONFIG_NAME   Training config (default: pi0_rby1_lora)"
    echo "  EXP_NAME      Experiment name (default: rby1_drawer_lora)"
    echo "  WANDB         Enable wandb logging (default: false)"
    ;;
esac
