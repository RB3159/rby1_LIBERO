#!/usr/bin/env python3
"""
OpenPI Server for RBY1 + LIBERO evaluation.

Serves a pi0 / pi0-FAST / pi0.5 model via WebSocket for the RBY1 robot.

Usage:
  source /home/user/molmo_ws/venv/bin/activate

  # Serve with default LIBERO pi0.5 checkpoint:
  python3 serve_openpi_rby1.py

  # Serve with a custom fine-tuned checkpoint:
  python3 serve_openpi_rby1.py --config pi0_rby1_libero --checkpoint_dir /path/to/checkpoint

  # Serve pi0-FAST model:
  python3 serve_openpi_rby1.py --config pi0_fast_rby1_libero --checkpoint_dir /path/to/checkpoint

Then in another terminal, run:
  python3 rby1_openpi_eval.py --task spatial --task_id 0
"""

import argparse
import logging
import socket
import sys
import os

# Add openpi to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "openpi", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "openpi", "scripts"))

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


def main():
    parser = argparse.ArgumentParser(description="OpenPI Server for RBY1")
    parser.add_argument("--config", type=str, default="pi05_libero",
                        help="OpenPI config name (e.g., pi0_rby1_libero, pi0_fast_rby1_libero, pi05_libero)")
    parser.add_argument("--checkpoint_dir", type=str,
                        default="gs://openpi-assets/checkpoints/pi05_libero",
                        help="Path to model checkpoint directory")
    parser.add_argument("--port", type=int, default=8000,
                        help="WebSocket server port")
    parser.add_argument("--default_prompt", type=str, default=None,
                        help="Default prompt if none provided in observation")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, force=True)

    # Load config and create policy
    logging.info(f"Loading config: {args.config}")
    config = _config.get_config(args.config)

    logging.info(f"Loading checkpoint: {args.checkpoint_dir}")
    policy = _policy_config.create_trained_policy(
        config, args.checkpoint_dir, default_prompt=args.default_prompt
    )

    policy_metadata = policy.metadata

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info(f"Starting OpenPI server for RBY1")
    logging.info(f"  Host: {hostname} ({local_ip})")
    logging.info(f"  Port: {args.port}")
    logging.info(f"  Config: {args.config}")
    logging.info(f"  Checkpoint: {args.checkpoint_dir}")
    logging.info(f"Waiting for client connections...")

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
