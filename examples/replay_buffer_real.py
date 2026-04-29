#!/usr/bin/env python3
"""
Replay script: Load saved buffer data and replay actions on the REAL SO-101 robot
"""

import sys
sys.path.insert(0, '../../../')

import os
import glob
import pickle as pkl
import numpy as np
import time
from absl import app, flags
from natsort import natsorted
import cv2

from experiments.mappings import CONFIG_MAPPING
from data_pipeline import DataPipeline, ActionNormalizer, build_pipeline

FLAGS = flags.FLAGS

flags.DEFINE_string("exp_name", "so101_pick_cube_real", "Name of experiment corresponding to folder.")
flags.DEFINE_string("pkl_file", None, "Path to pkl file (demo or buffer data).")
flags.DEFINE_integer("start_episode", 0, "Start episode index to replay.")
flags.DEFINE_integer("num_episodes", 1, "Number of episodes to replay.")
flags.DEFINE_boolean("save_video", False, "Save replay video from camera images.")
flags.DEFINE_string("video_path", "./replay_videos", "Path to save replay videos.")
flags.DEFINE_float("replay_speed", 1.0, "Replay speed multiplier (1.0 = normal speed).")
flags.DEFINE_boolean("show_rewards", True, "Display rewards during replay.")
flags.DEFINE_boolean("display_cameras", True, "Display real-time camera feed.")
flags.DEFINE_string(
    "action_mode", "absolute",
    "Action space mode: 'absolute' or 'delta'."
)
flags.DEFINE_boolean(
    "use_pipeline", True,
    "Verify pipeline: normalize raw action → [-1,1] then denormalize back before execution. "
    "Confirms the normalize/denormalize roundtrip is lossless.",
)


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def print_yellow(x):
    return print("\033[93m {}\033[00m".format(x))


def load_pkl_data(pkl_file):
    """Load transitions from a pkl file or directory containing transitions.pkl.
    
    Args:
        pkl_file: Path to a .pkl file, or a directory that contains transitions.pkl
    
    Returns:
        List of transitions
    """
    if not os.path.exists(pkl_file):
        raise ValueError(f"Path does not exist: {pkl_file}")

    if os.path.isdir(pkl_file):
        candidate = os.path.join(pkl_file, "transitions.pkl")
        if os.path.exists(candidate):
            pkl_file = candidate
        else:
            pkls = sorted(glob.glob(os.path.join(pkl_file, "*.pkl")))
            if not pkls:
                raise ValueError(f"No .pkl files found in directory: {pkl_file}")
            pkl_file = pkls[0]
        print_green(f"Resolved directory to: {pkl_file}")
    
    print_green(f"Loading pkl file: {pkl_file}")
    with open(pkl_file, "rb") as f:
        data = pkl.load(f)

    # 兼容 v2 格式 {"format_version": "2.0", "metadata": ..., "transitions": [...]}
    if isinstance(data, dict) and "transitions" in data:
        transitions = data["transitions"]
        metadata = data.get("metadata", {})
        if metadata:
            print_green(f"Dataset metadata: {metadata}")
    elif isinstance(data, list):
        transitions = data
    else:
        raise ValueError(f"Unrecognized pkl format in {pkl_file}.")

    print_green(f"Total transitions loaded: {len(transitions)}")
    return transitions


def split_into_episodes(transitions):
    """Split transitions into episodes
    
    Args:
        transitions: List of transitions
    
    Returns:
        List of episodes, each episode is a list of transitions
    """
    episodes = []
    current_episode = []
    
    for transition in transitions:
        current_episode.append(transition)
        
        # Episode ends when done is True
        if transition.get('dones', False):
            episodes.append(current_episode)
            current_episode = []
    
    # If there's an incomplete episode at the end
    if len(current_episode) > 0:
        episodes.append(current_episode)
    
    return episodes


def replay_episode(env, episode, replay_speed=1.0, show_rewards=True, save_video=False, video_path=None, episode_idx=0, display_cameras=True, pipeline=None):
    """Replay an episode on the real SO-101 robot
    
    Args:
        env: Real SO-101 environment instance
        episode: List of transitions
        replay_speed: Playback speed multiplier
        show_rewards: Whether to display rewards
        save_video: Whether to save video from camera images
        video_path: Path to save videos
        episode_idx: Episode index
        display_cameras: Whether to display camera feeds
    """
    print_yellow(f"\n{'='*60}")
    print_yellow(f"Replaying Episode {episode_idx} (Length: {len(episode)} steps)")
    print_yellow(f"{'='*60}\n")
    
    # 获取底层 env
    base_env = env
    while hasattr(base_env, "env"):
        base_env = base_env.env
    
    # 获取录制时的初始关节位置
    # state 展平顺序按字母序: joint_delta(0:6), joint_pos(6:12)
    recorded_init_state = None
    if len(episode) > 0 and "observations" in episode[0]:
        first_obs = episode[0]["observations"]
        if "state" in first_obs:
            recorded_init_state = first_obs["state"]
            if recorded_init_state.ndim > 1:
                recorded_init_state = recorded_init_state.squeeze()
            # joint_pos 在 state[6:12]
            if recorded_init_state.shape[0] >= 12:
                recorded_init_state = recorded_init_state[6:12]
            print_yellow(f"Recorded initial joint positions: {np.round(recorded_init_state, 4)}")
    
    # Reset environment
    _, _ = env.reset()
    
    # 移动到录制时的初始位置
    if recorded_init_state is not None and hasattr(base_env, "_send_joint_command"):
        print_green("Moving to recorded initial position...")
        current_qpos = base_env._read_joint_positions()
        steps = 25
        for i in range(steps):
            interp = current_qpos + (recorded_init_state - current_qpos) * (i + 1) / steps
            base_env._send_joint_command(interp.astype(np.float32))
            time.sleep(1.0 / base_env.hz)
        # 同步 _target_qpos，避免 step() 中的 clamp 导致回弹
        base_env._target_qpos = recorded_init_state.astype(np.float32)
        print_green("Reached recorded initial position.")
    
    # Video saving setup (save from recorded images in transitions)
    video_writers = {}
    if save_video and len(episode) > 0 and "observations" in episode[0]:
        os.makedirs(video_path, exist_ok=True)
        # Create a video writer for each camera using first transition's image dimensions
        for cam_key in ["front", "wrist"]:
            if cam_key in episode[0]["observations"]:
                img = episode[0]["observations"][cam_key]
                # 去掉可能的额外维度 (1, H, W, 3) -> (H, W, 3)
                if img.ndim == 4 and img.shape[0] == 1:
                    img = img[0]
                video_file = os.path.join(video_path, f"episode_{episode_idx:04d}_{cam_key}.mp4")
                h, w = img.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                fps = 15  # Real robot typically runs at 15Hz
                video_writers[cam_key] = cv2.VideoWriter(video_file, fourcc, fps, (w, h))
                print_green(f"Saving {cam_key} video to: {video_file}")
    
    total_reward = 0.0
    #step_delay = 1.0 / 15.0 / replay_speed  # 15Hz control frequency

    def _prepare_image_for_display(obs_dict, cam_key):
        """Fetch camera image from obs and convert to display-ready BGR image."""
        if obs_dict is None:
            return None
        if cam_key not in obs_dict:
            return None

        img = obs_dict[cam_key]
        if img is None:
            return None

        # Remove optional batch dimension: (1, H, W, 3) -> (H, W, 3)
        if hasattr(img, "ndim") and img.ndim == 4 and img.shape[0] == 1:
            img = img[0]

        # Ensure uint8 for OpenCV display
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        img_display = cv2.resize(img, (256, 256))
        return cv2.cvtColor(img_display, cv2.COLOR_RGB2BGR)
    
    for step_idx, transition in enumerate(episode):
        # Get saved action
        action = transition['actions']
        reward = transition['rewards']
        done = transition['dones']
        masks = transition['masks']

        # Pipeline roundtrip: raw → normalize → denormalize → execute
        obs = transition.get("observations")
        if pipeline is not None:
            action_norm = pipeline.normalize_action(action, obs=obs)
            action_exec = pipeline.denormalize_action(action_norm, obs=obs)
            if step_idx < 5:
                diff = np.abs(action - action_exec)
                print(f"  [pipeline diag step={step_idx}]"
                      f"  raw={np.round(action, 4)}"
                      f"  norm={np.round(action_norm, 4)}"
                      f"  reconstructed={np.round(action_exec, 4)}"
                      f"  |diff|={np.round(diff, 6)}")
        else:
            action_exec = action

        # Execute action on real robot
        current_obs, _, _, _, info = env.step(action_exec)
        
        # Display recorded camera images from transition (not current obs)
        if display_cameras:
            # Show recorded transition images
            recorded_imgs = []
            if "observations" in transition:
                for cam_key in ["front", "wrist"]:
                    img_bgr = _prepare_image_for_display(transition["observations"], cam_key)
                    if img_bgr is not None:
                        recorded_imgs.append(img_bgr)
            if recorded_imgs:
                recorded_combined = np.concatenate(recorded_imgs, axis=1)
                cv2.imshow("SO-101 Recorded Images (Buffer)", recorded_combined)

            # Show current live camera images from environment step() observation
            live_imgs = []
            for cam_key in ["front", "wrist"]:
                img_bgr = _prepare_image_for_display(current_obs, cam_key)
                if img_bgr is not None:
                    live_imgs.append(img_bgr)
            if live_imgs:
                live_combined = np.concatenate(live_imgs, axis=1)
                cv2.imshow("SO-101 Current Images (Live)", live_combined)

            if recorded_imgs or live_imgs:
                cv2.waitKey(1)
        
        # Save video frames from recorded images
        if save_video and "observations" in transition:
            for cam_key in ["front", "wrist"]:
                if cam_key in transition["observations"] and cam_key in video_writers:
                    img = transition["observations"][cam_key]
                    # 去掉可能的额外维度 (1, H, W, 3) -> (H, W, 3)
                    if img.ndim == 4 and img.shape[0] == 1:
                        img = img[0]
                    # Convert RGB to BGR for video
                    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    video_writers[cam_key].write(img_bgr)
        
        # Display information
        total_reward += reward
        if show_rewards:
            display_action = action_exec if pipeline is not None else action
            print(f"Step {step_idx + 1}/{len(episode)}: "
                  f"Reward: {reward:.3f}, "
                  f"Action: {np.round(display_action, 4)}, "
                  f"Total Reward: {total_reward:.3f}, "
                  f"Masks: {np.round(masks, 2)}, "
                  f"Done: {done}")
        
        # Control playback speed
        #time.sleep(step_delay)
        
        # If episode ends
        if done:
            print_green(f"\nEpisode {episode_idx} completed!")
            print_green(f"Total steps: {step_idx + 1}")
            print_green(f"Total reward: {total_reward:.3f}")
            if 'succeed' in info:
                print_green(f"Success: {info['succeed']}")
            break
    
    # Release video writers
    for cam_key, writer in video_writers.items():
        writer.release()
    if video_writers:
        print_green(f"Videos saved successfully!")
    
    # Close camera display window
    if display_cameras:
        cv2.destroyAllWindows()
    
    return total_reward


def main(_):
    # Check parameters
    if FLAGS.pkl_file is None:
        raise ValueError("Please specify --pkl_file")
    else:
        pkl_file = os.path.abspath(FLAGS.pkl_file)
    
    # Load configuration
    assert FLAGS.exp_name in CONFIG_MAPPING, f"Experiment {FLAGS.exp_name} not found."
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    
    # Create REAL robot environment
    print_green("Initializing REAL SO-101 robot environment...")
    print_yellow("WARNING: This will control the REAL robot!")
    print_yellow("Make sure the robot is in a safe starting position.")
    
    user_confirm = input("Continue? (y/n): ").strip().lower()
    if user_confirm != 'y':
        print("Replay cancelled.")
        return
    
    env = config.get_environment(
        fake_env=False,  # Use REAL robot
        save_video=False,  # We handle video saving from camera images
        classifier=False,  # Classifier not needed for replay
        replay_mode=True,  # Skip leader intervention wrapper during replay
    )
    
    print_green("Real robot environment initialized successfully!")

    # Build data pipeline
    pipeline = None
    if FLAGS.use_pipeline:
        action_mode = getattr(config, "action_mode", FLAGS.action_mode)
        pipeline = build_pipeline(env, config, action_mode=action_mode)

    # Load pkl data
    print_green("\nLoading pkl data...")
    transitions = load_pkl_data(pkl_file)
    
    # Split into episodes
    print_green("\nSplitting transitions into episodes...")
    episodes = split_into_episodes(transitions)
    print_green(f"Total episodes: {len(episodes)}")
    
    # Calculate episode range to replay
    start_idx = FLAGS.start_episode
    end_idx = min(start_idx + FLAGS.num_episodes, len(episodes))
    
    if start_idx >= len(episodes):
        raise ValueError(f"start_episode ({start_idx}) >= total episodes ({len(episodes)})")
    
    print_yellow(f"\nReplaying episodes {start_idx} to {end_idx - 1}")
    
    # Replay episodes
    total_rewards = []
    for episode_idx in range(start_idx, end_idx):
        total_reward = replay_episode(
            env=env,
            episode=episodes[episode_idx],
            replay_speed=FLAGS.replay_speed,
            show_rewards=FLAGS.show_rewards,
            save_video=FLAGS.save_video,
            video_path=FLAGS.video_path,
            episode_idx=episode_idx,
            display_cameras=FLAGS.display_cameras,
            pipeline=pipeline,
        )
        total_rewards.append(total_reward)
        
        # Wait before playing next episode
        if episode_idx < end_idx - 1:
            print("\n准备 replay 下一条轨迹...")
            print("按回车继续 (或 Ctrl+C 退出)...")
            input()
    
    # Statistics
    print_yellow(f"\n{'='*60}")
    print_yellow("Replay Summary")
    print_yellow(f"{'='*60}")
    print_green(f"Episodes replayed: {len(total_rewards)}")
    print_green(f"Average reward: {np.mean(total_rewards):.3f}")
    print_green(f"Min reward: {np.min(total_rewards):.3f}")
    print_green(f"Max reward: {np.max(total_rewards):.3f}")
    
    env.close()
    print_green("\nReplay completed!")


if __name__ == "__main__":
    app.run(main)

