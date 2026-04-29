# import debugpy
# debugpy.listen(10010)
# print('wait debugger')
# debugpy.wait_for_client()
# print("Debugger Attached")

import sys
sys.path.insert(0, '../../../')
import os
from tqdm import tqdm
import numpy as np
import copy
import pickle as pkl
import datetime
from absl import app, flags
import time

from experiments.mappings import CONFIG_MAPPING
from serl_launcher.utils.demo_utils import save_demo_dataset, build_metadata
from serl_launcher.utils.task_token_utils import save_task_map
from serl_launcher.utils.dataset_info import create_dataset_info, save_dataset_info

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("successes_needed", 20, "Number of successful demos to collect.")
flags.DEFINE_string("task", "default_task", "Task description string for this collection session.")
flags.DEFINE_enum(
    "action_format", "eef", ["joint", "eef", "both"],
    "Which action format to write into the primary 'actions' field. "
    "Both 'actions_joint' and 'actions_eef' are always saved alongside.",
)


def _joint_to_eef(joint_action):
    """Best-effort 6-D joint -> 7-D world EE conversion."""
    from so101_env.kinematics import compute_world_pose
    a = np.asarray(joint_action, dtype=np.float32).flatten()
    if a.shape[0] != 6:
        return None
    tcp_pose = compute_world_pose(a[:5]).astype(np.float32)
    return np.concatenate([tcp_pose, a[5:6]], axis=-1).astype(np.float32)

def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = config.get_environment(
        fake_env=False, save_video=False, classifier=True, record_mode=True,
    )
    
    obs, info = env.reset()
    print("=" * 50)
    print("Reset done！")
    print("Instructions:")
    print("  - Use keyboard to control the robot (W/A/S/D/J/K move, L toggle gripper)")
    print("  - Press ; key to toggle manual intervention mode")
    print("  - Enter: 结束本轨迹并评价 Success? (1/0)")
    print("  - Space: 开始采集轨迹")
    print("=" * 50)
    print("Waiting for Space to start trajectory...")
    
    success_transitions = []
    failure_transitions = []
    success_count = 0
    fail_count = 0
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed, desc="Success trajectories")
    trajectory = []
    returns = 0
    while success_count < success_needed:
        actions = np.zeros(env.action_space.sample().shape)
        actions, _= env.action(actions)
        next_obs, rew, terminated, truncated, info = env.step(actions)
        # qc-style episode boundary (terminated OR truncated)
        done = bool(terminated or truncated)

        # 采集每一步，done 的最后一步也要保存
        returns += rew
        if "intervene_action" in info:
            actions = info["intervene_action"]

        # 同时计算 joint(6) 与 eef(7) 两种 action 表示，按 --action_format
        # 选其一写入主字段。底层 env 在 record 模式下不会包 EEActionWrapper
        # （见 TrainConfig.get_environment），leader 给的 actions 就是 6-D
        # joint。
        actions_joint = np.asarray(actions, dtype=np.float32).flatten()
        actions_eef = _joint_to_eef(actions_joint)

        if FLAGS.action_format == "joint":
            primary_action = actions_joint
        else:  # 'eef' or 'both'
            primary_action = (
                actions_eef if actions_eef is not None else actions_joint
            )

        transition = copy.deepcopy(
            dict(
                observations=obs,
                actions=primary_action,
                actions_joint=actions_joint,
                actions_eef=actions_eef,
                next_observations=next_obs,
                rewards=rew,
                # TD bootstrap mask: only zero out V(s') when truly terminated.
                # Truncated steps keep mask=1 so the bootstrap is preserved.
                masks=1.0 - float(terminated),
                # Episode boundary flag (qc semantics: terminals = done).
                dones=float(done),
                task_id=0,
            )
        )
        trajectory.append(transition)
        pbar.set_description(f"采集中 | Return: {returns:.2f} | 步数: {len(trajectory)}")

        obs = next_obs

        # 处理 episode 结束：End 键 -> terminated；max_episode_length -> truncated。
        # 两种情况下 HumanClassifierWrapper 都已经问过 Success? 并把 reward 改写为 +1 / C_FAIL。
        if done and len(trajectory) > 0:
            if info.get("succeed", False):
                for transition in trajectory:
                    success_transitions.append(copy.deepcopy(transition))
                success_count += 1
                pbar.update(1)
                print(f"\n✓ 轨迹成功！已采集 {success_count}/{success_needed} 条成功轨迹")
            else:
                for transition in trajectory:
                    failure_transitions.append(copy.deepcopy(transition))
                fail_count += 1
                print(f"\n✗ 轨迹失败，已保存到失败经验池 (共 {len(failure_transitions)} 条)")

            trajectory = []
            returns = 0
            obs, info = env.reset()
            print("环境已重置，按空格键开始下一次采集...")
        elif done and len(trajectory) == 0:
            # 非采集模式下 episode 结束
            obs, info = env.reset()
            
    pbar.close()

    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    task_map = {0: FLAGS.task}

    real_fps = getattr(env.unwrapped, "hz", 10)
    obs_horizon = getattr(env, "obs_horizon", 1)

    base_env = env.unwrapped
    action_scale = getattr(base_env, "_action_scale", None)
    env_is_leader = hasattr(base_env, "max_step_delta")

    action_type = "absolute" if env_is_leader else "delta_normalized"

    # State key layout (alphabetical Gym Dict.flatten order)
    proprio_keys = sorted(getattr(config, "proprio_keys", []))
    state_dim_dict = {}
    if hasattr(env, "observation_space") and "state" in getattr(env.observation_space, "spaces", {}):
        # Try to recover per-key dim from base env's un-flattened state Dict.
        base_state_space = (
            base_env.observation_space.spaces.get("state")
            if hasattr(base_env, "observation_space") else None
        )
        if base_state_space is not None and hasattr(base_state_space, "spaces"):
            for k in proprio_keys:
                sub = base_state_space.spaces.get(k)
                if sub is not None:
                    state_dim_dict[k] = int(np.prod(sub.shape))

    env_extra = {
        "action_type": action_type,
        "env_class": base_env.__class__.__name__,
        # ---- new format metadata ----
        "format_version": "2.1",
        "state_keys": proprio_keys,
        "state_dims": state_dim_dict,
        "action_format": FLAGS.action_format,
        "actions_joint_dim": 6,
        "actions_eef_dim": 7,
    }
    if action_scale is not None:
        env_extra["action_scale"] = action_scale.tolist()
    if env_is_leader:
        env_extra["max_step_delta"] = base_env.max_step_delta.tolist()
    qpos_min = getattr(base_env, "_qpos_min", None)
    qpos_max = getattr(base_env, "_qpos_max", None)
    if qpos_min is not None:
        env_extra["joint_limits_low"] = qpos_min.tolist()
    if qpos_max is not None:
        env_extra["joint_limits_high"] = qpos_max.tolist()
    ee_low = getattr(base_env.config if hasattr(base_env, "config") else None,
                     "EE_ACTION_LOW", None)
    ee_high = getattr(base_env.config if hasattr(base_env, "config") else None,
                      "EE_ACTION_HIGH", None)
    if ee_low is not None and ee_high is not None:
        env_extra["ee_action_low"] = np.asarray(ee_low).tolist()
        env_extra["ee_action_high"] = np.asarray(ee_high).tolist()

    # 保存成功轨迹
    success_dir = f"./demo_data/{FLAGS.exp_name}_success_{uuid}"
    success_meta = build_metadata(
        task=FLAGS.task, exp_name=FLAGS.exp_name,
        total_episodes=success_count,
        total_transitions=len(success_transitions),
        extra=env_extra,
    )
    ds_info = create_dataset_info(
        env=env, config=config, task=FLAGS.task,
        total_episodes=success_count,
        total_transitions=len(success_transitions),
        fps=real_fps,
        obs_horizon=obs_horizon,
        extra=env_extra,
    )
    save_demo_dataset(
        success_transitions, success_dir,
        metadata=success_meta, task_map=task_map, info=ds_info,
    )
    print(f"\n保存 {success_count} 条成功演示到 {success_dir}/")

    # 保存失败轨迹（失败经验池）
    if failure_transitions:
        failure_dir = f"./demo_data/{FLAGS.exp_name}_failure_{uuid}"
        failure_meta = build_metadata(
            task=FLAGS.task, exp_name=FLAGS.exp_name,
            total_episodes=fail_count,
            total_transitions=len(failure_transitions),
            extra=env_extra,
        )
        save_demo_dataset(
            failure_transitions, failure_dir,
            metadata=failure_meta, task_map=task_map, info=ds_info,
        )
        print(f"保存 {fail_count} 条失败轨迹到 {failure_dir}/")

if __name__ == "__main__":
    app.run(main)
