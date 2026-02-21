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
flags.DEFINE_integer("successes_needed", 20, "Number of successful demos to collect.")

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
        next_obs, rew, done, truncated, info = env.step(actions)

        # 采集每一步，done 的最后一步也要保存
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

        obs = next_obs
        
        # 处理 episode 结束：Enter 触发 done，HumanClassifierWrapper 已问过 Success?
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
    
    if not os.path.exists("./demo_data"):
        os.makedirs("./demo_data")
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    # 保存成功轨迹
    success_file = f"./demo_data/{FLAGS.exp_name}_{success_needed}_success_{uuid}.pkl"
    with open(success_file, "wb") as f:
        pkl.dump(success_transitions, f)
    print(f"\n保存 {success_count} 条成功演示到 {success_file}")
    
    # 保存失败轨迹（失败经验池）
    if failure_transitions:
        failure_file = f"./demo_data/{FLAGS.exp_name}_{len(failure_transitions)}_failure_{uuid}.pkl"
        with open(failure_file, "wb") as f:
            pkl.dump(failure_transitions, f)
        print(f"保存 {fail_count} 条失败轨迹到 {failure_file}")

if __name__ == "__main__":
    app.run(main)
