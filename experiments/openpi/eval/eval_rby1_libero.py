"""
Evaluate pi0.5 on LIBERO benchmark with RBY1 robot.

Usage:
    PYTHONPATH="/path/to/LIBERO" MUJOCO_GL=egl python eval_rby1_libero.py \
        --args.task-suite-name libero_goal \
        --args.num-trials-per-task 3 \
        --args.host localhost --args.port 8000

Requires:
    - OpenPI server running (pi05_libero checkpoint)
    - libero_venv with robosuite 1.4.1 + RBY1 installed via setup_robosuite.py
"""

import collections
import dataclasses
import json
import logging
import math
import pathlib

import cv2
import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256


# ---------------------------------------------------------------------------
# Client-side scaling bridge for cross-domain inference.
#
# When the server was trained on data from domain A (e.g. real RBY1) but we
# evaluate in domain B (e.g. LIBERO sim), the raw state/action distributions
# differ vastly.  We fix this by applying an affine map on the *client* side
# so that (1) the state sent to the server falls within the training
# distribution and (2) the returned actions are rescaled to the eval domain.
#
# affine(x, src_lo, src_hi, dst_lo, dst_hi):
#     normalized = (x - src_lo) / (src_hi - src_lo + eps)
#     return normalized * (dst_hi - dst_lo) + dst_lo
# ---------------------------------------------------------------------------

class DomainScaler:
    """Affine scaling bridge between two norm-stat domains."""

    def __init__(self, train_stats_path: str | None, eval_stats_path: str | None):
        if train_stats_path is None or eval_stats_path is None:
            self.enabled = False
            return

        train_ns = self._load(train_stats_path)
        eval_ns = self._load(eval_stats_path)

        # State: eval_domain → train_domain  (so server normalisation works)
        self.state_eval_q01 = np.array(eval_ns["state"]["q01"], dtype=np.float64)
        self.state_eval_q99 = np.array(eval_ns["state"]["q99"], dtype=np.float64)
        self.state_train_q01 = np.array(train_ns["state"]["q01"], dtype=np.float64)
        self.state_train_q99 = np.array(train_ns["state"]["q99"], dtype=np.float64)

        # Actions: train_domain → eval_domain  (so env.step works)
        self.act_train_q01 = np.array(train_ns["actions"]["q01"], dtype=np.float64)
        self.act_train_q99 = np.array(train_ns["actions"]["q99"], dtype=np.float64)
        self.act_eval_q01 = np.array(eval_ns["actions"]["q01"], dtype=np.float64)
        self.act_eval_q99 = np.array(eval_ns["actions"]["q99"], dtype=np.float64)

        self.enabled = True
        logging.info("DomainScaler enabled")
        logging.info(f"  state eval range: {np.round(self.state_eval_q99 - self.state_eval_q01, 4)}")
        logging.info(f"  state train range: {np.round(self.state_train_q99 - self.state_train_q01, 4)}")
        logging.info(f"  action train range: {np.round(self.act_train_q99 - self.act_train_q01, 4)}")
        logging.info(f"  action eval range: {np.round(self.act_eval_q99 - self.act_eval_q01, 4)}")

    @staticmethod
    def _load(path: str) -> dict:
        with open(path) as f:
            data = json.load(f)
        # Handle nested {"norm_stats": {...}} or flat layout
        return data.get("norm_stats", data)

    @staticmethod
    def _affine(x: np.ndarray, src_lo, src_hi, dst_lo, dst_hi) -> np.ndarray:
        eps = 1e-8
        normalized = (x - src_lo) / (src_hi - src_lo + eps)
        return normalized * (dst_hi - dst_lo) + dst_lo

    def scale_state(self, state: np.ndarray) -> np.ndarray:
        """Map eval-domain state → train-domain state."""
        if not self.enabled:
            return state
        return self._affine(
            state,
            self.state_eval_q01[: len(state)],
            self.state_eval_q99[: len(state)],
            self.state_train_q01[: len(state)],
            self.state_train_q99[: len(state)],
        ).astype(np.float32)

    def scale_actions(self, actions: np.ndarray) -> np.ndarray:
        """Map train-domain actions → eval-domain actions."""
        if not self.enabled:
            return actions
        ndim = actions.shape[-1]
        return self._affine(
            actions,
            self.act_train_q01[:ndim],
            self.act_train_q99[:ndim],
            self.act_eval_q01[:ndim],
            self.act_eval_q99[:ndim],
        ).astype(np.float32)


@dataclasses.dataclass
class Args:
    # Model server
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    # LIBERO
    task_suite_name: str = "libero_goal"
    task_ids: tuple[int, ...] = ()  # Empty = all tasks; e.g. (0, 3) for drawer tasks only
    num_steps_wait: int = 10
    num_trials_per_task: int = 50

    # RBY1-specific
    robot_name: str = "RBY1RightArm"  # RBY1RightArm, RBY1LeftArm, RBY1Single
    num_init_steps: int = 30  # Warmup steps for RBY1 stabilization

    # Domain scaling — maps eval state/action distributions to training ones
    train_norm_stats: str | None = None  # Path to training norm_stats.json
    eval_norm_stats: str | None = None   # Path to eval-domain norm_stats.json (e.g. pi05_libero)

    # Utils
    video_out_path: str = "data/libero/rby1_videos"
    seed: int = 7


def eval_libero(args: Args) -> None:
    np.random.seed(args.seed)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    logging.info(f"Task suite: {args.task_suite_name}")
    logging.info(f"Robot: {args.robot_name}")

    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    max_steps_map = {
        "libero_spatial": 220,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 520,
        "libero_90": 400,
    }
    if args.task_suite_name not in max_steps_map:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")
    max_steps = max_steps_map[args.task_suite_name]

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    scaler = DomainScaler(args.train_norm_stats, args.eval_norm_stats)

    total_episodes, total_successes = 0, 0
    task_id_list = list(args.task_ids) if args.task_ids else list(range(num_tasks_in_suite))
    for task_id in tqdm.tqdm(task_id_list):
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed, args.robot_name)

        task_episodes, task_successes = 0, 0
        for episode_idx in tqdm.tqdm(range(args.num_trials_per_task)):
            logging.info(f"\nTask: {task_description}")

            env.reset()
            action_plan = collections.deque()

            # NOTE: LIBERO initial states are Panda-specific (different qvel dim).
            # With RBY1 we skip set_init_state and rely on BDDL scene config + reset.
            # obs = env.set_init_state(initial_states[episode_idx])
            obs = env.env._get_observations()

            # RBY1 initialization: stabilize gripper orientation
            obs = _initialize_rby1(env, args.num_init_steps)

            t = 0
            replay_images = []
            init_eef = None

            logging.info(f"Starting episode {task_episodes+1}...")
            while t < max_steps + args.num_steps_wait:
                try:
                    if t < args.num_steps_wait:
                        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    # Get images — RBY1 camera names
                    img = _get_main_image(obs)
                    wrist_img = _get_wrist_image(obs)

                    img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                    )
                    wrist_img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                    )

                    # Build composite video frame: agentview | eye_in_head | wrist
                    head_img = obs.get("robot0_eye_in_head_image", obs["agentview_image"])
                    head_img = np.ascontiguousarray(head_img[::-1, ::-1])
                    head_img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(head_img, args.resize_size, args.resize_size)
                    )
                    composite = np.concatenate([img, head_img, wrist_img], axis=1)
                    # Overlay EEF info
                    eef = obs["robot0_eef_pos"]
                    if init_eef is None:
                        init_eef = eef.copy()
                    disp = np.linalg.norm(eef - init_eef)
                    cv2.putText(composite, f"eef: [{eef[0]:.3f},{eef[1]:.3f},{eef[2]:.3f}]  d={disp:.3f}m",
                                (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    cv2.putText(composite, f"t={t}", (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    replay_images.append(composite)

                    if not action_plan:
                        raw_state = np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                _quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        )
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist_img,
                            "observation/state": scaler.scale_state(raw_state),
                            "prompt": str(task_description),
                        }
                        action_chunk = scaler.scale_actions(client.infer(element)["actions"])
                        assert len(action_chunk) >= args.replan_steps
                        action_plan.extend(action_chunk[: args.replan_steps])
                        if t <= args.num_steps_wait + args.replan_steps:
                            logging.info(f"  raw state: {raw_state.round(3)}")
                            logging.info(f"  scaled st: {scaler.scale_state(raw_state).round(3)}")
                            logging.info(f"  state: eef_pos={obs['robot0_eef_pos'].round(3)}, gripper={obs['robot0_gripper_qpos'].round(3)}")
                            logging.info(f"  action_chunk[0]: {action_chunk[0].round(4)}")
                            logging.info(f"  action_chunk magnitude: pos={np.linalg.norm(action_chunk[0][:3]):.4f}, ori={np.linalg.norm(action_chunk[0][3:6]):.4f}, grip={action_chunk[0][6]:.2f}")

                    action = action_plan.popleft()
                    obs, reward, done, info = env.step(action.tolist())
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1

                except Exception as e:
                    logging.error(f"Caught exception: {e}")
                    break

            task_episodes += 1
            total_episodes += 1

            suffix = "success" if done else "failure"
            task_segment = task_description.replace(" ", "_")
            video_path = pathlib.Path(args.video_out_path) / f"rby1_{task_segment}_ep{episode_idx}_{suffix}.mp4"
            imageio.mimwrite(
                video_path,
                [np.asarray(x) for x in replay_images],
                fps=10,
            )
            logging.info(f"Video saved: {video_path} ({len(replay_images)} frames)")

            logging.info(f"Success: {done}")
            logging.info(f"# episodes completed so far: {total_episodes}")
            logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")

        logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")

    logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"Total episodes: {total_episodes}")


def _get_libero_env(task, resolution, seed, robot_name="RBY1RightArm"):
    """Initialize LIBERO environment with RBY1 robot."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
        "camera_names": ["agentview", "robot0_eye_in_head", "robot0_eye_in_right_hand"],
        "robots": [robot_name],
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task_description


def _initialize_rby1(env, num_init_steps=30):
    """Warmup steps to stabilize RBY1's gripper orientation (should point downward)."""
    obs = None
    for _ in range(num_init_steps):
        action = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]  # no movement, gripper open
        obs, _, done, _ = env.step(action)
        if done:
            break
    return obs


def _get_main_image(obs):
    """Get main camera image (agentview) with 180° rotation to match training preprocessing."""
    img = obs["agentview_image"]
    return np.ascontiguousarray(img[::-1, ::-1])


def _get_wrist_image(obs):
    """Get wrist camera image from RBY1's right hand camera."""
    if "robot0_eye_in_right_hand_image" in obs:
        img = obs["robot0_eye_in_right_hand_image"]
    elif "robot0_eye_in_hand_image" in obs:
        img = obs["robot0_eye_in_hand_image"]
    else:
        img = obs["agentview_image"]
    return np.ascontiguousarray(img[::-1, ::-1])


def _quat2axisangle(quat):
    """Convert quaternion to axis-angle representation."""
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)
