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

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("successes_needed", 1, "Number of successful demos to collect.")

def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = config.get_environment(fake_env=False, save_video=False, classifier=True)
    
    obs, info = env.reset()
    print("=" * 50)
    print("Reset done！")
    print("Instructions:")
    print("  - Use keyboard to control the robot (W/A/S/D/J/K move, L toggle gripper)")
    print("  - Press ; key to toggle manual intervention mode")
    print("  - 1st Enter: 开始采集 | 2nd Enter: 结束本轨迹并评价 Success? (1/0)")
    print("=" * 50)
    print("Waiting for key press to start recording...")
    
    success_transitions = []
    failure_transitions = []
    success_count = 0
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed, desc="Success trajectories")
    trajectory = []
    returns = 0
    is_recording = False  # Whether currently recording
    
    while success_count < success_needed:
        actions = np.zeros(env.action_space.sample().shape) 
        next_obs, rew, done, truncated, info = env.step(actions)
        
        # 检查采集状态变化
        current_recording = info.get("recording", False)
        if current_recording != is_recording:
            is_recording = current_recording
            if is_recording:
                print("\n>>> 开始采集数据...")
                trajectory = []
                returns = 0
            # 2nd Enter 会触发 done，不再单独打印「暂停」
        
        # 采集模式下记录，或本步触发 done 且已有轨迹（最后一 transition 也要保存）
        if is_recording or (done and len(trajectory) > 0):
            returns += rew
            if "intervene_action" in info:
                actions = info["intervene_action"]
            transition = copy.deepcopy(
                dict(
                    observations=obs,
                    actions=actions,
                    next_observations=next_obs,
                    rewards=rew,
                    masks=1.0 - done,
                    dones=done,
                    infos=info,
                )
            )
            trajectory.append(transition)
            pbar.set_description(f"采集中 | Return: {returns:.2f} | 步数: {len(trajectory)}")
        elif not is_recording:
            pbar.set_description(f"等待中 | 成功: {success_count}/{success_needed}")

        obs = next_obs
        
        # 处理 episode 结束：2nd Enter 触发 done，HumanClassifierWrapper 已问过 Success?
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
                print(f"\n✗ 轨迹失败，已保存到失败经验池 (共 {len(failure_transitions)} 条)")
            
            trajectory = []
            returns = 0
            is_recording = False
            obs, info = env.reset()
            print("环境已重置，按回车键开始下一次采集...")
        elif done and len(trajectory) == 0:
            # 非采集模式下 episode 结束
            obs, info = env.reset()
            
    pbar.close()
    
    if not os.path.exists("./demo_data"):
        os.makedirs("./demo_data")
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    # 保存成功轨迹
    success_file = f"./demo_data/{FLAGS.exp_name}_{success_needed}_success_{uuid}.pkl"
    with open(success_file, "wb") as f:
        pkl.dump(success_transitions, f)
    print(f"\n保存 {len(success_transitions)} 条成功演示到 {success_file}")
    
    # 保存失败轨迹（失败经验池）
    if failure_transitions:
        failure_file = f"./demo_data/{FLAGS.exp_name}_{len(failure_transitions)}_failure_{uuid}.pkl"
        with open(failure_file, "wb") as f:
            pkl.dump(failure_transitions, f)
        print(f"保存 {len(failure_transitions)} 条失败轨迹到 {failure_file}")

if __name__ == "__main__":
    app.run(main)
