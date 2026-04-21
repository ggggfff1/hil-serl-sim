#!/usr/bin/env python3
"""
ACFQL Offline Training Script.

This script trains the ACFQL agent on a static demonstration dataset.
Similar to train_bc.py but includes Q-learning components.

Usage:
    # Training mode
    python train_acfql_offline.py --exp_name so101_pick_cube_real \
        --demo_path /path/to/demo_dir \
        --checkpoint_path /path/to/save \
        --train_steps 100000

    # Evaluation mode
    python train_acfql_offline.py --exp_name so101_pick_cube_real \
        --checkpoint_path /path/to/ckpt \
        --eval_n_trajs 20
"""

import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
#os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.5"


import sys
sys.path.insert(0, '../../../')

import glob
import time
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
import os
import pickle as pkl

try:
    from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
except ModuleNotFoundError:
    from gymnasium.wrappers import RecordEpisodeStatistics

from serl_launcher.agents.continuous.acfql import ACFQLAgent
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.launcher import (
    make_acfql_agent,
    load_fm_params_to_acfql,
    make_wandb_logger,
)
from serl_launcher.utils.train_utils import load_resnet10_params, load_resnet18_params, load_mobilenetv2_params
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

from experiments.mappings import CONFIG_MAPPING
from experiments.config import DefaultTrainingConfig
from data_pipeline import DataPipeline, ActionNormalizer
from chunk_manager import FIFOChunkManager, RecedingHorizonChunkManager

FLAGS = flags.FLAGS

flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_string("checkpoint_path", None, "Path to save/load checkpoints.")
flags.DEFINE_string(
    "demo_path", None,
    "Directory containing demo .pkl files. If not set, uses <cwd>/demo_data.",
)
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate (0 = train mode).")
flags.DEFINE_integer("train_steps", 100000, "Number of training steps.")
flags.DEFINE_boolean("save_video", False, "Save video of the evaluation.")

flags.DEFINE_integer("chunk_size", 32, "Action chunk size (horizon).")
flags.DEFINE_string(
    "chunk_strategy", "fifo",
    "Chunk execution strategy: 'fifo' (execute all), 'receding' (replan every step)."
)
flags.DEFINE_integer("replan_interval", 1, "For receding horizon: replan every N steps.")
flags.DEFINE_integer(
    "exec_chunk_size", 16,
    "Number of actions to execute from each chunk. Defaults to chunk_size."
)

flags.DEFINE_integer("flow_steps", 10, "Number of Euler steps for flow inference.")
flags.DEFINE_string("velocity_net_type", "unet", "Velocity network type: 'unet' or 'mlp'.")
flags.DEFINE_list("down_dims", None, "UNet channel widths, e.g. '128,256,512'.")
flags.DEFINE_list("mlp_hidden_dims", None, "MLP hidden dims for velocity net.")
flags.DEFINE_string("encoder_type", "resnet10-spatial-softmax", "Encoder type.")
flags.DEFINE_boolean("use_pretrained_backbone", False, "Load ImageNet pretrained weights.")

flags.DEFINE_float("discount", 0.99, "Discount factor.")
flags.DEFINE_float("tau", 0.005, "Target network update rate.")
flags.DEFINE_float("alpha", 100.0, "Distillation loss coefficient.")
flags.DEFINE_float("q_loss_weight", 1.0, "Q loss coefficient.")
flags.DEFINE_string("q_agg", "min", "Q aggregation: 'min' or 'mean'.")
flags.DEFINE_string("actor_type", "distill-ddpg", "Actor type.")

flags.DEFINE_string("pretrain_checkpoint_path", None, "Path to pretrained FM checkpoint.")
flags.DEFINE_boolean("use_onestep", True, "Use one-step inference during eval (faster).")
flags.DEFINE_boolean("debug", False, "Debug mode (disables wandb logging).")

devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def print_yellow(x):
    return print("\033[93m {}\033[00m".format(x))


##############################################################################


def eval(
    env,
    agent,
    sampling_rng,
    pipeline=None,
    chunk_manager=None,
):
    """
    Evaluation loop for ACFQL agent.
    
    Args:
        env: Gym environment.
        agent: ACFQLAgent.
        sampling_rng: JAX random key.
        pipeline: Data pipeline for action denormalization.
        chunk_manager: ChunkManager for action chunk execution.
    """
    if pipeline is None:
        pipeline = DataPipeline()

    success_counter = 0
    time_list = []
    return_list = []
    
    sample_kwargs = {
        "use_onestep": FLAGS.use_onestep,
        "num_inference_steps": FLAGS.flow_steps,
    }
    
    for episode in range(FLAGS.eval_n_trajs):
        obs, _ = env.reset()
        done = False
        start_time = time.time()
        step_count = 0
        episode_return = 0.0
        
        if chunk_manager is not None:
            chunk_manager.reset()
        
        while not done:
            sampling_rng, key = jax.random.split(sampling_rng)
            
            if chunk_manager is not None:
                action = chunk_manager.get_action(
                    agent, jax.device_put(obs), key, **sample_kwargs
                )
            else:
                actions = agent.sample_actions(
                    observations=jax.device_put(obs),
                    seed=key,
                    **sample_kwargs,
                )
                action = jax.device_get(actions)[0]
            
            action_denorm = pipeline.denormalize_action(action)
            next_obs, reward, done, truncated, info = env.step(action_denorm)
            
            obs = next_obs
            step_count += 1
            episode_return += reward
            done = done or truncated
            
            if done:
                dt = time.time() - start_time
                if reward:
                    time_list.append(dt)
                    print(f"Episode {episode}: time={dt:.2f}s, steps={step_count}, return={episode_return:.2f}")
                success_counter += int(info.get('succeed', reward > 0))
                return_list.append(episode_return)
                print(f"Reward: {reward}, Success: {success_counter}/{episode + 1}")

    print(f"\n=== Evaluation Summary ===")
    print(f"Success rate: {success_counter / FLAGS.eval_n_trajs:.2%}")
    print(f"Average return: {np.mean(return_list):.2f} +/- {np.std(return_list):.2f}")
    if time_list:
        print(f"Average time (success): {np.mean(time_list):.2f}s")


##############################################################################


def train(
    agent,
    replay_buffer,
    config: DefaultTrainingConfig,
    wandb_logger=None,
    pipeline=None,
):
    """
    Offline training loop for ACFQL agent.
    
    Args:
        agent: ACFQLAgent.
        replay_buffer: Replay buffer with demo data.
        config: Training configuration.
        wandb_logger: W&B logger.
        pipeline: Data pipeline for action normalization.
    """
    if pipeline is None:
        pipeline = DataPipeline()
    
    chunk_size = FLAGS.chunk_size
    
    print_green(f"Training ACFQL offline with action chunks (chunk_size={chunk_size})")
    
    chunk_iterator = replay_buffer.get_chunk_iterator(
        batch_size=config.batch_size,
        chunk_size=chunk_size,
        device=sharding.replicate(),
    )
    
    timer = Timer()
    
    for step in tqdm.tqdm(
        range(FLAGS.train_steps),
        dynamic_ncols=True,
        desc="acfql_offline",
    ):
        with timer.context("sample"):
            batch = next(chunk_iterator)
            batch = pipeline.normalize_batch(batch)
        
        with timer.context("train"):
            agent, update_info = agent.update(batch)
        
        if step % config.log_period == 0:
            if wandb_logger:
                wandb_logger.log({"acfql_offline": update_info}, step=step)
                wandb_logger.log({"timer": timer.get_average_times()}, step=step)
        
        if step > 0 and step % config.checkpoint_period == 0:
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path),
                agent.state,
                step=step,
                keep=5,
            )
    
    checkpoints.save_checkpoint(
        os.path.abspath(FLAGS.checkpoint_path),
        agent.state,
        step=FLAGS.train_steps,
        keep=5,
    )
    print_green("ACFQL offline training done and saved checkpoint")
    
    return agent


##############################################################################


def main(_):
    assert FLAGS.exp_name is not None, "Must specify --exp_name"
    
    config: DefaultTrainingConfig = CONFIG_MAPPING[FLAGS.exp_name]()
    
    assert config.batch_size % num_devices == 0
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    
    eval_mode = FLAGS.eval_n_trajs > 0
    chunk_size = FLAGS.chunk_size
    
    print_green(f"ACFQL Offline: chunk_size={chunk_size}, strategy={FLAGS.chunk_strategy}")
    
    if FLAGS.exp_name == 'pick_cube_sim' or FLAGS.exp_name == 'so101_pick_cube_sim':
        if eval_mode:
            env = config.get_environment(
                fake_env=False,
                save_video=FLAGS.save_video,
                classifier=True,
            )
        else:
            env = config.get_environment(
                fake_env=True,
                save_video=FLAGS.save_video,
                classifier=True,
                render_mode="rgb_array"
            )
    else:
        env = config.get_environment(
            fake_env=not eval_mode,
            save_video=FLAGS.save_video,
            classifier=True,
        )
    env = RecordEpisodeStatistics(env)
    
    if hasattr(config, 'get_data_pipeline'):
        pipeline = config.get_data_pipeline(env)
    else:
        pipeline = DataPipeline()
        al, ah = env.action_space.low, env.action_space.high
        if not (np.allclose(al, -1.0) and np.allclose(ah, 1.0)):
            pipeline.add(ActionNormalizer(env.action_space))
            print_green(
                f"Auto-added ActionNormalizer: [{al.min():.2f}..{ah.max():.2f}] → [-1, 1]"
            )
    
    norm_action_space = pipeline.get_action_space(env.action_space)
    norm_obs_space = pipeline.get_obs_space(env.observation_space)
    
    down_dims = (
        tuple(int(d) for d in FLAGS.down_dims)
        if FLAGS.down_dims else (256, 512, 1024)
    )
    mlp_hidden_dims = (
        tuple(int(d) for d in FLAGS.mlp_hidden_dims)
        if FLAGS.mlp_hidden_dims else (512, 512, 512, 512)
    )
    
    agent = make_acfql_agent(
        seed=FLAGS.seed,
        sample_obs=norm_obs_space.sample(),
        sample_action=norm_action_space.sample(),
        horizon=chunk_size,
        image_keys=config.image_keys,
        encoder_type=FLAGS.encoder_type,
        velocity_net_type=FLAGS.velocity_net_type,
        down_dims=down_dims,
        mlp_hidden_dims=mlp_hidden_dims,
        discount=FLAGS.discount,
        tau=FLAGS.tau,
        alpha=FLAGS.alpha,
        q_loss_weight=FLAGS.q_loss_weight,
        q_agg=FLAGS.q_agg,
        flow_steps=FLAGS.flow_steps,
        actor_type=FLAGS.actor_type,
    )
    
    if FLAGS.pretrain_checkpoint_path:
        print_green(f"Loading pretrained FM checkpoint from {FLAGS.pretrain_checkpoint_path}")
        agent = load_fm_params_to_acfql(
            agent, FLAGS.pretrain_checkpoint_path, image_keys=config.image_keys
        )
    elif FLAGS.use_pretrained_backbone:
        if "mobilenetv2" in FLAGS.encoder_type:
            agent = load_mobilenetv2_params(agent, image_keys=config.image_keys)
        elif "resnet18" in FLAGS.encoder_type:
            agent = load_resnet18_params(agent, image_keys=config.image_keys)
        elif "resnet10" in FLAGS.encoder_type:
            agent = load_resnet10_params(agent, image_keys=config.image_keys)
        print_green("Loaded pretrained backbone weights")
    
    agent = jax.device_put(
        jax.tree_util.tree_map(jnp.array, agent), sharding.replicate()
    )
    
    chunk_manager = None
    if FLAGS.chunk_strategy == "fifo":
        chunk_manager = FIFOChunkManager(
            chunk_size=chunk_size, 
            exec_chunk_size=FLAGS.exec_chunk_size
        )
    elif FLAGS.chunk_strategy == "receding":
        chunk_manager = RecedingHorizonChunkManager(
            chunk_size=chunk_size,
            exec_chunk_size=FLAGS.exec_chunk_size,
            replan_interval=FLAGS.replan_interval,
        )
    
    if not eval_mode:
        assert FLAGS.checkpoint_path is not None, "Must specify --checkpoint_path for training"
        
        if not os.path.exists(FLAGS.checkpoint_path):
            os.makedirs(FLAGS.checkpoint_path)
        
        replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
        )
        
        wandb_logger = make_wandb_logger(
            project="hil-serl",
            description=f"{FLAGS.exp_name}_acfql_offline_{chunk_size}",
            debug=FLAGS.debug,
        )
        
        demo_dir = FLAGS.demo_path or os.path.join(os.getcwd(), "demo_data")
        demo_files = sorted(glob.glob(os.path.join(demo_dir, "*.pkl")))
        assert len(demo_files) > 0, f"No .pkl files found in {demo_dir}"

        from serl_launcher.data.data_store import populate_data_store as _populate

        print_green(f"Loading demos from: {demo_dir} ({len(demo_files)} files)")
        _populate(replay_buffer, demo_files, default_task_id=0)
        print_green(f"Replay buffer size: {len(replay_buffer)}")
        
        print_green("Starting ACFQL offline training")
        train(
            agent=agent,
            replay_buffer=replay_buffer,
            config=config,
            wandb_logger=wandb_logger,
            pipeline=pipeline,
        )
    
    else:
        assert FLAGS.checkpoint_path is not None, "Must specify --checkpoint_path for evaluation"
        
        rng = jax.random.PRNGKey(FLAGS.seed)
        sampling_rng = jax.device_put(rng, sharding.replicate())
        
        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
        )
        agent = agent.replace(state=ckpt)
        print_green(f"Loaded checkpoint from {FLAGS.checkpoint_path}")
        
        print_green(f"Starting evaluation (n_trajs={FLAGS.eval_n_trajs})")
        eval(
            env=env,
            agent=agent,
            sampling_rng=sampling_rng,
            pipeline=pipeline,
            chunk_manager=chunk_manager,
        )


if __name__ == "__main__":
    app.run(main)
