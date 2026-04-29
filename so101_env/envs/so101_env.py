"""Gym Interface for real SO-101 robot arm.

Architecture overview
---------------------
* Directly communicates with the SO-101 via lerobot's ``SO101Follower``
  (Feetech serial bus) – no Flask / HTTP server needed.
* OpenCV cameras are read in background threads (``VideoCapture``).
* Observation and action spaces **match** the SO-101 simulation
  (``So101PickCubeGymEnv``) so that sim-trained policies transfer
  directly to the real robot.

State  : joint_pos (6-D, radians), joint_delta (6-D, radians)
Action : 6-D in [-1, 1], applied as  target = current + action * ACTION_SCALE
Images : 128×128×3 uint8 from each configured camera
"""

import os
import copy
import time
import queue
import threading
import atexit
import signal
import logging
import numpy as np
import gymnasium as gym
import cv2
from pathlib import Path
from datetime import datetime
from collections import OrderedDict
from typing import Dict

from so101_env.camera.opencv_capture import OpenCVCapture
from so101_env.camera.video_capture import VideoCapture
from so101_env.kinematics import (
    compute_world_pose,
    default_robot,
    world_pose_delta,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
#  Helper: threaded image display (same pattern as FrankaEnv)
# ---------------------------------------------------------------------------
class ImageDisplayer(threading.Thread):
    """Displays camera images in an OpenCV window from a background thread."""

    def __init__(self, q, name, display_size=(480, 480)):
        super().__init__()
        self.queue = q
        self.daemon = True
        self.name = name
        self.display_size = display_size

    def run(self):
        while True:
            img_dict = self.queue.get()
            if img_dict is None:  # sentinel to exit
                break
            
            # 为每个相机添加标题
            frames_with_labels = []
            for cam_name, img in img_dict.items():
                # 缩放到显示大小
                #print(img.shape)
                img_resized = cv2.resize(img, self.display_size)
                
                # 添加相机名称标签
                img_labeled = img_resized.copy()
                cv2.putText(
                    img_labeled, cam_name, 
                    (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1.0, (0, 255, 0), 2
                )
                frames_with_labels.append(img_labeled)
            
            # 横向拼接所有相机
            frame = np.concatenate(frames_with_labels, axis=1)
            
            try:
                cv2.imshow(self.name, frame)
                cv2.waitKey(1)
            except cv2.error:
                # opencv-python-headless doesn't support imshow;
                # silently disable display for the rest of the session.
                print("Warning: cv2.imshow not available (headless OpenCV). "
                      "Disabling image display.")
                while True:
                    if self.queue.get() is None:
                        return


# ---------------------------------------------------------------------------
#  Default configuration
# ---------------------------------------------------------------------------
class DefaultSo101Config:
    """Default configuration for the real SO-101 environment.

    Override in your experiment config to set task-specific values.
    """

    # ---- Robot connection ----
    SERIAL_PORT: str = "/dev/ttyACM0"
    ROBOT_ID: str = "so101_follower"
    CALIBRATION_DIR: str = None

    # ---- Cameras ----
    # Each entry: {name: {"device_id": int|str, "dim": (w, h), "fps": int}}
    CAMERAS: Dict = {
        "front": {"device_id": 0, "dim": (640, 480), "fps": 30},
        "wrist": {"device_id": 2, "dim": (640, 480), "fps": 30},
    }
    IMAGE_CROP: dict = {}   # {cam_name: callable}

    # ---- Joint configuration ----
    # Joint order: shoulder_pan, shoulder_lift, elbow_flex,
    #              wrist_flex, wrist_roll, gripper
    #
    # HOME_QPOS_NORMALIZED is in lerobot's normalized space:
    #   joints 0-4: [-100, 100],  gripper (joint 5): [0, 100]
    #   [0, 0, 0, 0, 0, 50] = all arm joints mid-range, gripper half-open
    HOME_QPOS_NORMALIZED: np.ndarray = np.asarray([0.0, -90.0, 90.0, 0.0, 0.0, 50.0])
    ACTION_SCALE: np.ndarray = np.asarray([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])

    # Joint limits in **radians** (from ILStudio defaults for SO-101)
    JOINT_LIMITS_LOW: np.ndarray = np.asarray([-2.1, -3.1, 0.0, -1.375, -1.57, -0.15])
    JOINT_LIMITS_HIGH: np.ndarray = np.asarray([2.1, 0.0, 3.1, 1.475, 3.1, 1.5])

    # Direction signs for each joint (1 = normal, -1 = reversed).
    # Adjust if your hardware wiring reverses a motor direction.
    JOINT_SIGNS: np.ndarray = np.ones(6)

    # ---- Environment ----
    MAX_EPISODE_LENGTH: int = 1000
    DISPLAY_IMAGE: bool = True
    RESET_STEPS: int = 50          # interpolation steps for smooth reset
    MAX_RELATIVE_TARGET: float | None = None  # lerobot safety limit (None = disabled)
    MAX_ABS_TARGET_DELTA: np.ndarray | None = None  # per-step clamp for absolute targets

    # ---- Reward design ----
    # Failure reward applied at the terminal step when the human marks the
    # episode as failed. Should be << -MAX_EPISODE_LENGTH * |reward_bias|
    # (typical reward_bias = -1) so that early termination is strictly worse
    # than running to max_episode_length, eliminating the "death is good"
    # incentive when a per-step bias is added during training.
    C_FAIL: float = -1000.0

    # ---- TCP (end-effector) observation ----
    # When True, ``_get_obs()`` augments the state dict with ``tcp_pose``
    # (6-D world-frame pose computed from joint_pos) and ``tcp_delta``
    # (wrap-around-safe step difference).  Set False to keep the legacy
    # joint-only observation for backward compatibility with existing
    # checkpoints.
    INCLUDE_TCP_OBS: bool = True
    # NOTE: ``TCP_POSE_LOW/HIGH`` are intentionally aligned with the
    # learner's EE action bounds (see ``EE_ACTION_LOW/HIGH`` below) so
    # that the policy's input ``tcp_pose`` and output EE action share the
    # same Box.  ``gym.spaces.Box`` is declarative — runtime values are
    # not clipped against it — so a slightly loose realisation of the FK
    # output is OK.  Override in experiment config if you need a wider
    # workspace.
    TCP_POSE_LOW: np.ndarray = np.asarray(
        [-0.35, -0.35, -0.05, -np.pi, -np.pi, -np.pi], dtype=np.float32
    )
    TCP_POSE_HIGH: np.ndarray = np.asarray(
        [0.35, 0.35, 0.35, np.pi, np.pi, np.pi], dtype=np.float32
    )
    # Per-step max delta for tcp_delta box (rough; only used to define the
    # observation space, not enforced at runtime).
    TCP_DELTA_LIMIT: np.ndarray = np.asarray(
        [0.1, 0.1, 0.1, np.pi / 2, np.pi / 2, np.pi / 2], dtype=np.float32
    )

    # ---- EE action box (7-D, used by data_pipeline ee_absolute mode) ----
    # ``[x, y, z, roll, pitch, yaw, gripper]``.  The pose part matches
    # ``TCP_POSE_LOW/HIGH`` so policy input and output share the same
    # Box.  The gripper part matches the joint-5 limits (last entry of
    # ``JOINT_LIMITS_LOW/HIGH``).  Read by
    # :func:`examples.data_pipeline.build_pipeline` in ``ee_absolute``
    # mode; the env's own ``action_space`` (joint 6-D) is unaffected.
    EE_ACTION_LOW: np.ndarray = np.asarray(
        [-0.35, -0.35, -0.05, -np.pi, -np.pi, -np.pi, -0.15],
        dtype=np.float32,
    )
    EE_ACTION_HIGH: np.ndarray = np.asarray(
        [0.35, 0.35, 0.35, np.pi, np.pi, np.pi, 1.5],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
#  Gym environment
# ---------------------------------------------------------------------------
class So101Env(gym.Env):
    """Gym environment for the **real** SO-101 robot arm.

    Communicates with the robot through lerobot's ``SO101Follower`` over
    serial (Feetech bus).  Joint values are internally converted between
    lerobot's normalised space and radians for consistency with the sim.

    Parameters
    ----------
    hz : int
        Control frequency (default 10 Hz).
    fake_env : bool
        If ``True``, skip hardware initialisation (useful for building
        observation / action spaces without a robot).
    save_video : bool
        Record all camera frames and save as mp4 on each ``reset()``.
    config : DefaultSo101Config
        Environment / robot configuration.
    """

    def __init__(
        self,
        hz: int = 10,
        fake_env: bool = False,
        save_video: bool = False,
        config: DefaultSo101Config = None,
    ):
        if config is None:
            config = DefaultSo101Config()

        self.config = config
        self.hz = hz
        self.fake_env = fake_env
        self.save_video = save_video
        self.display_image = config.DISPLAY_IMAGE
        self.max_episode_length = config.MAX_EPISODE_LENGTH

        # ---- Joint parameters ----
        self._action_scale = np.asarray(config.ACTION_SCALE, dtype=np.float32)
        self._home_qpos_norm = np.asarray(config.HOME_QPOS_NORMALIZED, dtype=np.float64)
        self._qpos_min = np.asarray(config.JOINT_LIMITS_LOW, dtype=np.float32)
        self._qpos_max = np.asarray(config.JOINT_LIMITS_HIGH, dtype=np.float32)
        self._joint_signs = np.asarray(config.JOINT_SIGNS, dtype=np.float64)
        self._reset_steps = config.RESET_STEPS
        self._max_abs_target_delta = (
            None
            if config.MAX_ABS_TARGET_DELTA is None
            else np.asarray(config.MAX_ABS_TARGET_DELTA, dtype=np.float32)
        )

        # State tracking
        self._prev_qpos = None
        self._target_qpos = None  # commanded target (radians), held across steps
        self.curr_path_length = 0
        self._closed = False

        # ---- Forward kinematics (for tcp_pose / tcp_delta in observation) ----
        # The kinematic chain is shared and stateless, so it is safe to use
        # the process-wide singleton.
        self._include_tcp_obs = bool(getattr(config, "INCLUDE_TCP_OBS", True))
        self._kin = default_robot() if self._include_tcp_obs else None
        self._prev_tcp_pose: np.ndarray | None = None

        # Motor names (must match lerobot SO101Follower order)
        self._motor_names = [
            "shoulder_pan", "shoulder_lift", "elbow_flex",
            "wrist_flex", "wrist_roll", "gripper",
        ]

        # Image keys
        self._image_keys = list(config.CAMERAS.keys())

        # ---- Observation space (matches sim) ----
        max_delta = self._action_scale
        state_dict = {
            "joint_pos": gym.spaces.Box(
                low=self._qpos_min, high=self._qpos_max, dtype=np.float32
            ),
            "joint_delta": gym.spaces.Box(
                low=-max_delta, high=max_delta, dtype=np.float32
            ),
        }
        if self._include_tcp_obs:
            tcp_low = np.asarray(config.TCP_POSE_LOW, dtype=np.float32)
            tcp_high = np.asarray(config.TCP_POSE_HIGH, dtype=np.float32)
            tcp_delta_limit = np.asarray(
                config.TCP_DELTA_LIMIT, dtype=np.float32
            )
            state_dict["tcp_pose"] = gym.spaces.Box(
                low=tcp_low, high=tcp_high, dtype=np.float32
            )
            state_dict["tcp_delta"] = gym.spaces.Box(
                low=-tcp_delta_limit, high=tcp_delta_limit, dtype=np.float32
            )
        state_space = gym.spaces.Dict(state_dict)
        self.observation_space = gym.spaces.Dict(
            {
                "state": state_space,
                "images": gym.spaces.Dict(
                    {
                        key: gym.spaces.Box(
                            0, 255, shape=(128, 128, 3), dtype=np.uint8
                        )
                        for key in self._image_keys
                    }
                ),
            }
        )

        # ---- Action space (6-D, matches sim) ----
        self.action_space = gym.spaces.Box(
            low=-np.ones(6, dtype=np.float32),
            high=np.ones(6, dtype=np.float32),
        )

        if fake_env:
            return

        # ============================================================
        #  Hardware initialisation (skipped when fake_env=True)
        # ============================================================
        self._init_robot()

        self.cap = None
        self.init_cameras(config.CAMERAS)

        if self.display_image:
            self.img_queue = queue.Queue()
            # 显示尺寸可在 EnvConfig 中配置
            display_size = getattr(config, 'DISPLAY_SIZE', (480, 480))
            self.displayer = ImageDisplayer(
                self.img_queue, 
                "SO101 Cameras", 
                display_size=display_size
            )
            self.displayer.start()

        if self.save_video:
            print("Video recording enabled.")
            self.recording_frames = []

        # Best-effort cleanup on exit (Ctrl+C / process termination).
        atexit.register(self._safe_close_on_exit)
        signal.signal(signal.SIGINT, self._handle_exit_signal)
        signal.signal(signal.SIGTERM, self._handle_exit_signal)

        print("Initialized SO-101 Real Environment")

    # ==================================================================
    #  Robot communication
    # ==================================================================

    def _init_robot(self):
        """Connect to the SO-101 via lerobot's SO101Follower."""
        from lerobot.robots.so_follower import SO101FollowerConfig, SO101Follower

        try:
            from lerobot.errors import DeviceAlreadyConnectedError
        except ImportError:
            try:
                from lerobot.utils.errors import DeviceAlreadyConnectedError
            except ImportError:
                DeviceAlreadyConnectedError = Exception

        cfg = self.config
        robot_config = SO101FollowerConfig(
            port=cfg.SERIAL_PORT,
            id=cfg.ROBOT_ID,
        )
        if cfg.MAX_RELATIVE_TARGET is not None:
            robot_config.max_relative_target = cfg.MAX_RELATIVE_TARGET
        if cfg.CALIBRATION_DIR:
            robot_config.calibration_dir = Path(cfg.CALIBRATION_DIR)

        self._robot = SO101Follower(robot_config)

        max_retries = 10
        for attempt in range(max_retries):
            try:
                if not self._robot.is_connected:
                    self._robot.connect()
                print(f"SO-101 connected on {cfg.SERIAL_PORT}")
                break
            except DeviceAlreadyConnectedError:
                print("Robot already connected")
                break
            except Exception as e:
                print(f"Connection attempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(1)
                else:
                    raise RuntimeError(
                        f"Failed to connect to SO-101 after {max_retries} attempts"
                    )

    # ---- normalised ↔ radians conversion ----

    def _normalized_to_radians(self, normalized: np.ndarray) -> np.ndarray:
        """Convert lerobot normalised values → radians.

        lerobot normalisation modes:
        - Joints 0-4 (body): RANGE_M100_100 → [-100, 100]
        - Joint 5 (gripper): RANGE_0_100   → [0, 100]
        """
        radians = np.zeros(6, dtype=np.float64)
        for i in range(5):
            qmin, qmax = float(self._qpos_min[i]), float(self._qpos_max[i])
            n = float(normalized[i]) * float(self._joint_signs[i])
            n = np.clip(n, -100.0, 100.0)
            radians[i] = (n + 100.0) / 200.0 * (qmax - qmin) + qmin
        # Gripper
        qmin, qmax = float(self._qpos_min[5]), float(self._qpos_max[5])
        n = float(normalized[5]) * float(self._joint_signs[5])
        n = np.clip(n, 0.0, 100.0)
        radians[5] = n / 100.0 * (qmax - qmin) + qmin
        return radians.astype(np.float32)

    def _radians_to_normalized(self, radians: np.ndarray) -> np.ndarray:
        """Convert radians → lerobot normalised values."""
        normalized = np.zeros(6, dtype=np.float64)
        for i in range(5):
            qmin, qmax = float(self._qpos_min[i]), float(self._qpos_max[i])
            r = np.clip(float(radians[i]), qmin, qmax)
            normalized[i] = ((r - qmin) / (qmax - qmin)) * 200.0 - 100.0
            normalized[i] *= float(self._joint_signs[i])
        # Gripper
        qmin, qmax = float(self._qpos_min[5]), float(self._qpos_max[5])
        r = np.clip(float(radians[5]), qmin, qmax)
        normalized[5] = ((r - qmin) / (qmax - qmin)) * 100.0
        normalized[5] *= float(self._joint_signs[5])
        return normalized

    # ---- read / write ----

    def _read_joint_positions_normalized(self) -> np.ndarray:
        """Read current joint positions in lerobot normalized space."""
        obs = self._robot.get_observation()
        return np.array(
            [obs[m + ".pos"] for m in self._motor_names], dtype=np.float64
        )

    def _read_joint_positions(self) -> np.ndarray:
        """Read current joint positions from the robot in radians."""
        return self._normalized_to_radians(self._read_joint_positions_normalized())

    def _send_joint_command_normalized(self, target_norm: np.ndarray):
        """Send target joint positions in lerobot normalized space."""
        action_dict = {
            m + ".pos": float(target_norm[i])
            for i, m in enumerate(self._motor_names)
        }
        self._robot.send_action(action_dict)

    def _send_joint_command(self, target_qpos_rad: np.ndarray):
        """Send target joint positions (radians) to the robot."""
        target_norm = self._radians_to_normalized(target_qpos_rad)
        self._send_joint_command_normalized(target_norm)

    # ==================================================================
    #  Camera
    # ==================================================================

    def init_cameras(self, camera_configs: Dict):
        """Initialise OpenCV cameras from the config dict."""
        if self.cap is not None:
            self.close_cameras()

        self.cap = OrderedDict()
        for cam_name, cam_cfg in camera_configs.items():
            device_id = cam_cfg.get("device_id", 0)
            dim = cam_cfg.get("dim", (640, 480))
            fps = cam_cfg.get("fps", 30)
            cap = VideoCapture(
                OpenCVCapture(name=cam_name, device_id=device_id, dim=dim, fps=fps)
            )
            self.cap[cam_name] = cap

    def close_cameras(self):
        """Close all cameras."""
        if self.cap is not None:
            for cap in self.cap.values():
                try:
                    cap.close()
                except Exception as e:
                    print(f"Failed to close camera: {e}")
            self.cap = None

    def get_im(self) -> Dict[str, np.ndarray]:
        """Grab the latest frame from every camera.

        Returns dict of RGB images resized to 128×128.
        """
        images = {}
        display_images = {}

        for key, cap in self.cap.items():
            try:
                read_start = time.perf_counter()
                rgb = cap.read()
                cropped = (
                    self.config.IMAGE_CROP[key](rgb)
                    if key in self.config.IMAGE_CROP
                    else rgb
                )
                # elapsed_ms = (time.perf_counter() - read_start) * 1000.0
                # logger.info("Camera '%s' read+crop took %.2f ms", key, elapsed_ms)
                resized = cv2.resize(cropped, (128, 128))
                images[key] = resized                       # RGB
                display_images[key] = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
            except Exception as e:
                print(f"Camera '{key}' read error: {e}")
                images[key] = np.zeros((128, 128, 3), dtype=np.uint8)
                display_images[key] = np.zeros((128, 128, 3), dtype=np.uint8)

        if self.save_video:
            self.recording_frames.append(copy.deepcopy(images))

        if self.display_image:
            self.img_queue.put(display_images)

        return images

    # ==================================================================
    #  Gym interface
    # ==================================================================

    def step(self, action: np.ndarray):
        """Execute one environment step.

        Follows the Gymnasium 0.26+ API: returns
        ``(obs, reward, terminated, truncated, info)`` with the two flags
        kept strictly separate.

        - ``terminated`` is always ``False`` here; task-level termination
          (e.g. a human pressing ``End``) is set by upstream wrappers
          (see :class:`KeyBoardIntervention` / :class:`SO101LeaderIntervention`).
        - ``truncated`` becomes ``True`` only when the time budget
          ``max_episode_length`` is exhausted.
        """
        start_time = time.time()
        action = np.clip(action, self.action_space.low, self.action_space.high)

        if self._target_qpos is None:
            self._target_qpos = self._read_joint_positions().astype(np.float32)

        delta = action * self._action_scale
        self._target_qpos = np.clip(
            self._target_qpos + delta, self._qpos_min, self._qpos_max
        )

        self._send_joint_command(self._target_qpos)

        self.curr_path_length += 1

        dt = time.time() - start_time
        time.sleep(max(0, (1.0 / self.hz) - dt))

        obs = self._get_obs()
        reward = 0.0  # reward is determined by a wrapper (classifier / human)
        terminated = False
        truncated = self.curr_path_length >= self.max_episode_length

        return obs, reward, terminated, truncated, {"succeed": False}

    def reset(self, **kwargs):
        """Reset: save video if needed, move robot to HOME_QPOS, return obs."""
        if self.save_video and hasattr(self, "recording_frames"):
            self._save_video_recording()

        self.curr_path_length = 0
        self._prev_qpos = None
        self._prev_tcp_pose = None
        self._target_qpos = None

        if not self.fake_env:
            self._go_to_home()

        obs = self._get_obs()
        return obs, {"succeed": False}

    def _go_to_home(self):
        """Smoothly interpolate the robot to HOME_QPOS in normalized space.

        We interpolate directly in normalized space to avoid radians
        round-trip conversion errors, which can cause the arm to jump
        to unexpected positions.
        """
        current_norm = self._read_joint_positions_normalized()
        debug=self._read_joint_positions()
        target_norm = self._home_qpos_norm
        steps = max(self._reset_steps, 2)
        path = np.linspace(current_norm, target_norm, steps)

        for p in path:
            self._send_joint_command_normalized(p)
            time.sleep(1.0 / self.hz)

        # Let the robot settle
        time.sleep(0.3)
        # Sync hold target to actual post-reset position.
        self._target_qpos = self._read_joint_positions().astype(np.float32)

    def _get_obs(self) -> dict:
        """Build the current observation dict."""
        if self.fake_env:
            joint_pos = self._normalized_to_radians(self._home_qpos_norm)
        else:
            joint_pos = self._read_joint_positions()

        if self._prev_qpos is None:
            joint_delta = np.zeros_like(joint_pos)
        else:
            joint_delta = (joint_pos - self._prev_qpos).astype(np.float32)
        self._prev_qpos = joint_pos.copy()

        state = {
            "joint_pos": joint_pos,
            "joint_delta": joint_delta,
        }

        # ---- TCP (end-effector) pose & delta in world frame ----
        if self._include_tcp_obs:
            tcp_pose = compute_world_pose(joint_pos, self._kin).astype(
                np.float32
            )
            if self._prev_tcp_pose is None:
                tcp_delta = np.zeros(6, dtype=np.float32)
            else:
                tcp_delta = world_pose_delta(
                    tcp_pose, self._prev_tcp_pose
                ).astype(np.float32)
            self._prev_tcp_pose = tcp_pose.copy()
            state["tcp_pose"] = tcp_pose
            state["tcp_delta"] = tcp_delta

        if self.fake_env:
            images = {
                key: np.zeros((128, 128, 3), dtype=np.uint8)
                for key in self._image_keys
            }
        else:
            images = self.get_im()

        return copy.deepcopy(
            {
                "state": state,
                "images": images,
            }
        )

    # ==================================================================
    #  Video recording
    # ==================================================================

    def _save_video_recording(self):
        """Dump recorded frames to mp4 files (one per camera)."""
        try:
            if not hasattr(self, "recording_frames") or len(self.recording_frames) == 0:
                return
            os.makedirs("./videos", exist_ok=True)
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

            for cam_key in self.recording_frames[0]:
                video_path = f"./videos/so101_{cam_key}_{timestamp}.mp4"
                first = self.recording_frames[0][cam_key]
                h, w = first.shape[:2]
                writer = cv2.VideoWriter(
                    video_path, cv2.VideoWriter_fourcc(*"mp4v"), self.hz, (w, h)
                )
                for frame_dict in self.recording_frames:
                    writer.write(cv2.cvtColor(frame_dict[cam_key], cv2.COLOR_RGB2BGR))
                writer.release()
                print(f"Saved video: {video_path}")

            self.recording_frames.clear()
        except Exception as e:
            print(f"Failed to save video: {e}")

    # ==================================================================
    #  Cleanup
    # ==================================================================

    def close(self):
        """Release all hardware resources."""
        if self._closed:
            return
        self._closed = True
        if not self.fake_env:
            self.close_cameras()
            if hasattr(self, "_robot") and self._robot.is_connected:
                self._robot.disconnect()
        if self.display_image and hasattr(self, "img_queue"):
            self.img_queue.put(None)
            cv2.destroyAllWindows()
            if hasattr(self, "displayer"):
                self.displayer.join()

    def _safe_close_on_exit(self):
        """Best-effort cleanup for interpreter shutdown."""
        try:
            self.close()
        except Exception:
            pass

    def _handle_exit_signal(self, signum, frame):
        """Handle Ctrl+C / kill to ensure disconnect."""
        self._safe_close_on_exit()
        raise SystemExit(0)


# ---------------------------------------------------------------------------
#  Leader teleop environment (absolute joint targets)
# ---------------------------------------------------------------------------
class So101LeaderEnv(So101Env):
    """SO-101 env variant that accepts absolute joint targets (radians).

    This is useful for leader-follower teleoperation where the leader provides
    continuous joint positions that should directly drive the follower.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Action is absolute target in radians, not [-1, 1] delta
        self.action_space = gym.spaces.Box(
            low=self._qpos_min, high=self._qpos_max, dtype=np.float32
        )

    @property
    def max_step_delta(self) -> np.ndarray:
        """Per-step delta clamp used in ``step()``."""
        if self._max_abs_target_delta is not None:
            return self._max_abs_target_delta
        return self._action_scale * 1.25

    def step(self, action: np.ndarray):
        """Execute one environment step with absolute joint targets.

        Same Gymnasium 0.26+ contract as :meth:`So101Env.step`:
        ``terminated=False`` (set by wrappers when needed), ``truncated``
        flips on at ``max_episode_length``.
        """
        start_time = time.time()
        action = np.clip(action, self._qpos_min, self._qpos_max)

        if self._target_qpos is None:
            self._target_qpos = self._read_joint_positions().astype(np.float32)

        delta = np.clip(action - self._target_qpos,
                        -self.max_step_delta, self.max_step_delta)
        self._target_qpos = np.clip(
            self._target_qpos + delta, self._qpos_min, self._qpos_max
        ).astype(np.float32)
        self._send_joint_command(self._target_qpos)

        self.curr_path_length += 1

        reward = 0.0
        terminated = False
        truncated = self.curr_path_length >= self.max_episode_length

        dt = time.time() - start_time
        time.sleep(max(0, (1.0 / self.hz) - dt))
        obs_get_time=time.time()
        obs = self._get_obs()
        obs_get_time = time.time() - obs_get_time


        #logger.info(f"obs_fps: {1/obs_get_time}")
        dt = time.time() - start_time
        #logger.info(f"real_fps: {1/dt}")

        return obs, reward, terminated, truncated, {"succeed": False}
