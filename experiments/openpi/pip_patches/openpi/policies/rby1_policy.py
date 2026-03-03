"""
RBY1 robot policy for OpenPI.

Supports multiple configurations:
1. RBY1 sim (LIBERO-style): 7D EEF-space, single arm
2. RBY1 real bimanual: 16D joint-space (7 joints + 1 gripper) x 2 arms
   Data layout: [right_arm_0..6, left_arm_0..6, right_gripper, left_gripper]
3. RBY1 real right-arm only: 8D extracted from bimanual

Camera setup (real robot):
  - cam_high (overhead) -> base_0_rgb
  - cam_left_wrist -> left_wrist_0_rgb
  - cam_right_wrist -> right_wrist_0_rgb
"""

import dataclasses
from typing import ClassVar

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_rby1_example() -> dict:
    """Creates a random input example for the RBY1 policy (for testing)."""
    return {
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/state": np.random.rand(8).astype(np.float32),
        "prompt": "pick up the red cube",
    }


def _parse_image(image) -> np.ndarray:
    """Parse image to uint8 (H, W, C) format."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class RBY1Inputs(transforms.DataTransformFn):
    """
    Convert RBY1 observations to the model input format.

    RBY1 in robosuite/LIBERO uses:
      - agentview_image -> base_0_rgb (third-person)
      - eye_in_hand_image -> left_wrist_0_rgb (wrist cam)
      - state: [eef_pos(3), eef_ori_axisangle(3), gripper_qpos(2)] = 8D
      - actions: 7D delta (pos3 + ori3 + gripper1)
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])

        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        if "actions" in data:
            inputs["actions"] = data["actions"]

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class RBY1Outputs(transforms.DataTransformFn):
    """
    Convert model outputs back to RBY1 action format.
    RBY1 uses 7-DOF actions: [dx, dy, dz, droll, dpitch, dyaw, gripper]
    """

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :7])}


# ============================================================================
# Real RBY1 Hardware Policy (bimanual, 16D state/action, 3 cameras)
# ============================================================================

# Dataset keys from LeRobot v3.0 format recorded with the real RBY1:
#   observation.state: float32[16]  (left_arm 7+1 + right_arm 7+1)
#   action: float32[16]             (left_arm 7+1 + right_arm 7+1)
#   observation.velocity: float32[14]
#   observation.effort: float32[14]
#   observation.eef_pos: float32[12] (left 6 + right 6)
#   observation.images.cam_high: video (480,640,3)
#   observation.images.cam_left_wrist: video (480,640,3)
#   observation.images.cam_right_wrist: video (480,640,3)

ACTION_DIM_REAL_RBY1 = 16  # 2 arms × (7 joints + 1 gripper)
STATE_DIM_REAL_RBY1 = 16


def make_real_rby1_example() -> dict:
    """Creates a random input example for the real RBY1 robot (bimanual, 3 cameras)."""
    return {
        "observation/image": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation/left_wrist_image": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation/right_wrist_image": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation/state": np.random.rand(STATE_DIM_REAL_RBY1).astype(np.float32),
        "prompt": "open the drawer",
    }


@dataclasses.dataclass(frozen=True)
class RealRBY1Inputs(transforms.DataTransformFn):
    """
    Convert real RBY1 robot observations to the model input format.

    Real RBY1 bimanual setup:
      - cam_high -> base_0_rgb (overhead/third-person)
      - cam_left_wrist -> left_wrist_0_rgb
      - cam_right_wrist -> right_wrist_0_rgb
      - state: 16D (left_arm_7 + left_gripper_1 + right_arm_7 + right_gripper_1)
      - actions: 16D (same layout as state)
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # Parse the 3 camera images
        base_image = _parse_image(data["observation/image"])
        left_wrist = _parse_image(data["observation/left_wrist_image"])
        right_wrist = _parse_image(data["observation/right_wrist_image"])

        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": left_wrist,
                "right_wrist_0_rgb": right_wrist,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        if "actions" in data:
            inputs["actions"] = data["actions"]

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class RealRBY1Outputs(transforms.DataTransformFn):
    """
    Convert model outputs back to real RBY1 action format.
    Real RBY1 bimanual: 16D (left_arm 7+1 + right_arm 7+1)
    """

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :ACTION_DIM_REAL_RBY1])}


# ============================================================================
# RBY1 Right Arm Only — extracted from bimanual 16D data
# ============================================================================
# Bimanual layout: [right_arm(7), left_arm(7), right_gripper(1), left_gripper(1)]
# Right arm indices: 0..6 (joints) + 14 (right gripper) = 8D
_RIGHT_ARM_INDICES = list(range(7)) + [14]
ACTION_DIM_RIGHT_ARM = 8
STATE_DIM_RIGHT_ARM = 8


def make_rby1_right_arm_example() -> dict:
    """Creates a random input example for right-arm-only RBY1 policy."""
    return {
        "observation/image": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation/state": np.random.rand(STATE_DIM_RIGHT_ARM).astype(np.float32),
        "prompt": "open the drawer",
    }


@dataclasses.dataclass(frozen=True)
class RBY1RightArmFromBimanualInputs(transforms.DataTransformFn):
    """
    Extract right arm data from bimanual 16D observations.

    Bimanual state layout:  [right_arm_0..6, left_arm_0..6, right_gripper, left_gripper]
    Right arm extraction:   state[0:7] + state[14] = 8D (7 joints + 1 gripper)

    Images:
      - cam_high -> base_0_rgb (overhead/third-person)
      - cam_right_wrist -> left_wrist_0_rgb (mapped to model's wrist slot)
      - right_wrist_0_rgb -> zeros (unused)
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])

        # Extract right arm state from bimanual 16D
        full_state = np.asarray(data["observation/state"], dtype=np.float32)
        if full_state.shape[-1] == 16:
            right_state = full_state[..., _RIGHT_ARM_INDICES]
        else:
            # Already single-arm 8D
            right_state = full_state

        inputs = {
            "state": right_state,
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.False_,
            },
        }

        if "actions" in data:
            full_actions = np.asarray(data["actions"], dtype=np.float32)
            if full_actions.shape[-1] == 16:
                inputs["actions"] = full_actions[..., _RIGHT_ARM_INDICES]
            else:
                inputs["actions"] = full_actions

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class RBY1RightArmFromBimanualOutputs(transforms.DataTransformFn):
    """
    Slice model outputs to right arm 8D: [joint_0..6, gripper]
    """

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :ACTION_DIM_RIGHT_ARM])}


# ============================================================================
# RBY1 Bimanual Joint-Space (ALOHA-style, for fine-tuning)
# ============================================================================
# Used with LeRobotRBY1BimanualDataConfig.
# Input format after repack: {"images": {...}, "state": [16], "actions": [H, 16]}
# Data layout: [right_arm_0..6, left_arm_0..6, right_gripper, left_gripper]

def make_rby1_bimanual_example() -> dict:
    """Creates a random input example for the RBY1 bimanual policy."""
    return {
        "state": np.ones((16,)),
        "images": {
            "cam_high": np.random.randint(256, size=(3, 480, 640), dtype=np.uint8),
            "cam_left_wrist": np.random.randint(256, size=(3, 480, 640), dtype=np.uint8),
            "cam_right_wrist": np.random.randint(256, size=(3, 480, 640), dtype=np.uint8),
        },
        "prompt": "open the drawer",
    }


@dataclasses.dataclass(frozen=True)
class RBY1BimanualInputs(transforms.DataTransformFn):
    """Input transforms for RBY1 bimanual joint-space policy (ALOHA-style).

    Expected inputs (after repack):
    - images: dict[cam_name, img] where img is [C, H, W] or [H, W, C]
    - state: [16] = [right_arm_0..6, left_arm_0..6, right_gripper, left_gripper]
    - actions: [action_horizon, 16] (training only)
    """

    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("cam_high", "cam_left_wrist", "cam_right_wrist")

    def __call__(self, data: dict) -> dict:
        in_images = data["images"]

        def convert_image(img):
            img = np.asarray(img)
            if np.issubdtype(img.dtype, np.floating):
                img = (255 * img).astype(np.uint8)
            if img.ndim == 3 and img.shape[0] in (1, 3):
                img = einops.rearrange(img, "c h w -> h w c")
            return img

        base_image = convert_image(in_images["cam_high"])
        images = {"base_0_rgb": base_image}
        image_masks = {"base_0_rgb": np.True_}

        camera_mapping = {
            "left_wrist_0_rgb": "cam_left_wrist",
            "right_wrist_0_rgb": "cam_right_wrist",
        }
        for dest, source in camera_mapping.items():
            if source in in_images:
                images[dest] = convert_image(in_images[source])
                image_masks[dest] = np.True_
            else:
                images[dest] = np.zeros_like(base_image)
                image_masks[dest] = np.False_

        inputs = {
            "image": images,
            "image_mask": image_masks,
            "state": np.asarray(data["state"], dtype=np.float32),
        }

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class RBY1BimanualOutputs(transforms.DataTransformFn):
    """Output transforms for RBY1 bimanual policy. Slice padded 32D -> 16D."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :16])}


# ============================================================================
# RBY1 Bimanual EEF-Space (ALOHA-style, for fine-tuning)
# ============================================================================
# Used with LeRobotRBY1BimanualEefDataConfig.
# State/Action layout (14D, same as ALOHA):
#   [left_xyz(3), left_axisangle(3), left_grip(1), right_xyz(3), right_axisangle(3), right_grip(1)]
# Delta mask: make_bool_mask(6, -1, 6, -1)
#   = [T,T,T,T,T,T, F, T,T,T,T,T,T, F]  (6 EEF delta + 1 abs gripper per arm)

ACTION_DIM_BIMANUAL_EEF = 14
STATE_DIM_BIMANUAL_EEF = 14


def make_rby1_bimanual_eef_example() -> dict:
    """Creates a random input example for the RBY1 bimanual EEF policy."""
    return {
        "state": np.ones((14,)),
        "images": {
            "cam_high": np.random.randint(256, size=(3, 480, 640), dtype=np.uint8),
            "cam_left_wrist": np.random.randint(256, size=(3, 480, 640), dtype=np.uint8),
            "cam_right_wrist": np.random.randint(256, size=(3, 480, 640), dtype=np.uint8),
        },
        "prompt": "open the drawer",
    }


@dataclasses.dataclass(frozen=True)
class RBY1BimanualEefInputs(transforms.DataTransformFn):
    """Input transforms for RBY1 bimanual EEF-space policy.

    Expected inputs (after repack):
    - images: dict[cam_name, img] where img is [C, H, W] or [H, W, C]
    - state: [14] = [left_xyz(3), left_aa(3), left_grip(1), right_xyz(3), right_aa(3), right_grip(1)]
    - actions: [action_horizon, 14] = absolute EEF targets (same layout)

    DeltaActions transform computes deltas for EEF dims (mask=True), keeping grippers absolute.
    """

    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("cam_high", "cam_left_wrist", "cam_right_wrist")

    def __call__(self, data: dict) -> dict:
        in_images = data["images"]

        def convert_image(img):
            img = np.asarray(img)
            if np.issubdtype(img.dtype, np.floating):
                img = (255 * img).astype(np.uint8)
            if img.ndim == 3 and img.shape[0] in (1, 3):
                img = einops.rearrange(img, "c h w -> h w c")
            return img

        base_image = convert_image(in_images["cam_high"])
        images = {"base_0_rgb": base_image}
        image_masks = {"base_0_rgb": np.True_}

        camera_mapping = {
            "left_wrist_0_rgb": "cam_left_wrist",
            "right_wrist_0_rgb": "cam_right_wrist",
        }
        for dest, source in camera_mapping.items():
            if source in in_images:
                images[dest] = convert_image(in_images[source])
                image_masks[dest] = np.True_
            else:
                images[dest] = np.zeros_like(base_image)
                image_masks[dest] = np.False_

        inputs = {
            "image": images,
            "image_mask": image_masks,
            "state": np.asarray(data["state"], dtype=np.float32),
        }

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class RBY1BimanualEefOutputs(transforms.DataTransformFn):
    """Output transforms for RBY1 bimanual EEF policy. Slice padded output -> 14D."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :ACTION_DIM_BIMANUAL_EEF])}
