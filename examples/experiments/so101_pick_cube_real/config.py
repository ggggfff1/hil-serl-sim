"""Experiment config for real SO-101 pick-cube task.

Usage
-----
  # Record demos
  cd examples
  python record_demos.py --exp_name=so101_pick_cube_real --successes_needed=20

  # Train
  python train_rlpd.py --exp_name=so101_pick_cube_real ...

Adjust ``EnvConfig`` below to match your hardware setup (serial port,
camera device IDs, joint limits, etc.).
"""

import os
from pathlib import Path
import numpy as np

from so101_env.envs.so101_env import DefaultSo101Config, So101LeaderEnv
from so101_env.envs.wrappers import (
    EEActionWrapper,
    HumanClassifierWrapper,
    KeyBoardIntervention,
    SO101LeaderIntervention,
)
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper

from examples.experiments.config import DefaultTrainingConfig


# ======================================================================
#  Optional third camera switch
# ======================================================================
# 通过环境变量打开/关闭第三个相机（/dev/video6）：
#   export SO101_USE_SIDE_CAM=1   # 启用
#   unset  SO101_USE_SIDE_CAM     # 或设为 0 关闭（默认）
# 启用时 EnvConfig.CAMERAS 与 TrainConfig.image_keys/classifier_keys 都会自动联动。
USE_SIDE_CAM = bool(int(os.environ.get("SO101_USE_SIDE_CAM", "0")))
# 加载「重构前 joint-only」checkpoint 做推理对比时打开：
#   export SO101_LEGACY_JOINT_EVAL=1
# 效果：proprio_keys=['joint_pos'] (6-D)，action_mode='absolute'，
# 不包 EEActionWrapper，与旧训练维度一致。默认关闭。
LEGACY_JOINT_EVAL = bool(int(os.environ.get("SO101_LEGACY_JOINT_EVAL", "0")))


# ======================================================================
#  Environment configuration
# ======================================================================

class EnvConfig(DefaultSo101Config):
    """Hardware-specific config — edit to match your setup."""

    # ---- Robot ----
    SERIAL_PORT = "/dev/ttyACM0"
    # Use existing calibration: calibration_fpath = CALIBRATION_DIR / f"{ROBOT_ID}.json"
    CALIBRATION_DIR = str(Path.home() / ".cache/huggingface/lerobot/calibration/robots/hil_follower")
    ROBOT_ID = "my_follower_arm"    # loads my_follower_arm.json from CALIBRATION_DIR

    # ---- Leader (teleop) ----
    LEADER_PORT = "/dev/ttyACM1"
    LEADER_ID = "my_leader_arm"
    LEADER_CALIBRATION_DIR = str(Path.home() / ".cache/huggingface/lerobot/calibration/robots/hil_leader")

    # ---- Cameras ----
    # Two OpenCV cameras.  Use `v4l2-ctl --list-devices` to find device IDs.
    # 第三路相机 "side" (/dev/video6) 通过 SO101_USE_SIDE_CAM 环境变量按需启用。
    CAMERAS = {
        "front": {"device_id": 0, "dim": (640, 480), "fps": 30},
        "wrist": {"device_id": 2, "dim": (640, 480), "fps": 30},
    }
    if USE_SIDE_CAM:
        CAMERAS["side"] = {
            "device_id": "/dev/video4",
            "dim": (1280, 720),
            "fps": 30,
        }

    IMAGE_CROP = {
        # "wrist_1": lambda img: img[100:400, 150:550],
        # "wrist_2": lambda img: img[100:400, 150:550],
    }

    # ---- Joints ----
    # HOME_QPOS is in **normalized** space (NOT radians).
    # lerobot joints 0-4: [-100, 100], gripper (joint 5): [0, 100].
    # [0, 0, 0, 0, 0, 50] = all arm joints at mid-range, gripper half-open.
    # Adjust these to a safe rest pose for your specific setup.
    HOME_QPOS_NORMALIZED = np.asarray([0.0, -90.0, 100.0, 60.0, -50.0, 60.0])

    ACTION_SCALE = np.asarray([0.05, 0.05, 0.05, 0.08, 0.08, 0.2])

    JOINT_LIMITS_LOW = np.asarray([-2.1, -3.1, 0.0, -1.375, -1.57, -0.15])
    JOINT_LIMITS_HIGH = np.asarray([2.1, 0.0, 3.1, 1.475, 3.1, 1.5])
    JOINT_SIGNS = np.ones(6)

    # ---- Environment ----
    MAX_EPISODE_LENGTH = 500
    DISPLAY_IMAGE = True
    DISPLAY_SIZE = (480, 480)  # 每个相机的显示尺寸 (width, height)
    RESET_STEPS = 40

    # ---- Reward design ----
    # Failure reward at the terminal step. Should satisfy
    # |C_FAIL| > MAX_EPISODE_LENGTH * |reward_bias| (typically 1) so that
    # early-terminating into "fail" is strictly worse than running long
    # and failing, eliminating the reward-hacking incentive introduced by
    # the per-step reward bias used in training.
    C_FAIL: float = -1000.0


# ======================================================================
#  Training configuration
# ======================================================================

class TrainConfig(DefaultTrainingConfig):
    # image_keys / classifier_keys 必须与 EnvConfig.CAMERAS 的 key 集合一致。
    image_keys = ["front", "wrist"] + (["side"] if USE_SIDE_CAM else [])
    classifier_keys = ["front", "wrist"] + (["side"] if USE_SIDE_CAM else [])
    # 训练用 12-D state（字母序 flatten）：
    #   joint_pos(6)[0:6] + tcp_pose(6)[6:12]
    # 底层 So101Env 仍然计算 joint_delta / tcp_delta（保留在
    # observation_space["state"] dict 里），方便日后再启用；
    # SERLObsWrapper 只按 proprio_keys 子集 flatten，不参与训练。
    # 切回 24-D 时改为：
    #   proprio_keys = ["joint_delta", "joint_pos", "tcp_delta", "tcp_pose"]
    # （并重迁移数据集）
    proprio_keys = (
        ["joint_pos"]
        if LEGACY_JOINT_EVAL
        else ["joint_pos", "tcp_pose"]
    )

    # Action mode used by examples.data_pipeline.build_pipeline.
    #   "absolute"    : 6-D joint targets, normalised to [-1, 1] only
    #   "delta"       : 6-D delta targets relative to current joint_pos
    #   "ee_absolute" : 7-D world-frame EE [x, y, z, roll, pitch, yaw, gripper]
    #                   - env 包一层 EEActionWrapper（IK 在 actor 频率下做）
    #                   - replay buffer 中的 actions 必须已经是 7-D EE
    #                     (record_demos 直接采集 7-D EE / 老数据用
    #                      tools/migrate_transitions_to_eef.py 迁移)
    action_mode = "absolute" if LEGACY_JOINT_EVAL else "ee_absolute"

    buffer_period = 1000
    checkpoint_period = 5000
    steps_per_update = 50
    encoder_type = "resnet-pretrained"
    setup_mode = "single-arm-fixed-gripper"
    # 离线训练 demo 数 ~110k，调小容量避免预分配物理内存爆掉。
    # 可通过环境变量覆盖：export SO101_REPLAY_CAPACITY=200000
    replay_buffer_capacity = int(os.environ.get("SO101_REPLAY_CAPACITY", "120000"))

    def get_environment(
        self,
        fake_env=False,
        save_video=False,
        classifier=False,
        replay_mode=False,
        record_mode=False,
        render_mode=None,
    ):
        env_config = EnvConfig()
        if replay_mode:
            # replay 时关闭环境自带的实时显示，避免覆盖录制画面
            env_config.DISPLAY_IMAGE = False
        env = So101LeaderEnv(
#            hz=10,
            hz=25,
            fake_env=fake_env,
            save_video=save_video,
            config=env_config,
        )

        # ---- 选择 action 空间 ----
        # ``ee_absolute`` 时把底层 6-D joint 接口改成 7-D world EE，
        # leader teleop 仍按 6-D joint 介入（leader → joint 直接给底层），
        # EEActionWrapper 必须包在 SO101LeaderIntervention *外面*。
        #
        # 离线训练会用 fake_env=True + classifier=True；若仍用「not classifier /
        # not fake_env」跳过 EEActionWrapper，则 env.action_space 仍为 6-D，
        # 与迁移后 demo 里 7-D EE actions 不匹配 → replay insert 报错。
        # 因此这里只用 record_mode / replay_mode 排除「人类直接控 6-D joint」
        # 的场景；训练与 eval 都必须暴露 7-D，使 buffer / agent 维度一致。
        wrap_with_ee_action = (
            getattr(self, "action_mode", "absolute") == "ee_absolute"
            and not record_mode
            and not replay_mode
        )

        if not fake_env:
            env = SO101LeaderIntervention(
                env,
                leader_port=EnvConfig.LEADER_PORT,
                leader_id=EnvConfig.LEADER_ID,
                leader_calibration_dir=EnvConfig.LEADER_CALIBRATION_DIR,
            )

        if wrap_with_ee_action:
            env = EEActionWrapper(
                env,
                ee_action_low=env_config.EE_ACTION_LOW,
                ee_action_high=env_config.EE_ACTION_HIGH,
            )

        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
        env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)

        if classifier:
            # 真人录制 demo 时用人标注成功/失败，不用 ML classifier
            env = HumanClassifierWrapper(env, c_fail=env_config.C_FAIL)

        return env
