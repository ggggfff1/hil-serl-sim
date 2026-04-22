#!/usr/bin/env python3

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
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics

from serl_launcher.agents.continuous.bc import BCAgent
from serl_launcher.agents.continuous.bc_chunk import BCChunkAgent
from serl_launcher.agents.continuous.flow_matching import FlowMatchingAgent

from serl_launcher.utils.launcher import (
    make_bc_agent,
    make_bc_chunk_agent,
    make_flow_matching_agent,
    make_trainer_config,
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
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_string("bc_checkpoint_path", None, "Path to save checkpoints.")
flags.DEFINE_string(
    "demo_path", None,
    "Directory containing demo .pkl files. If not set, uses <cwd>/demo_data.",
)
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate.")
flags.DEFINE_integer("train_steps", 20_000, "Number of pretraining steps.")
flags.DEFINE_bool("save_video", False, "Save video of the evaluation.")

# Policy type and action chunking flags
flags.DEFINE_string(
    "policy_type", "bc",
    "Policy type: 'bc' (standard), 'bc_chunk' (MLP chunk), 'flow_matching' (FM chunk)."
)
flags.DEFINE_integer(
    "chunk_size", 16,
    "Action chunk size (horizon). Only used for bc_chunk and flow_matching."
)
flags.DEFINE_string(
    "chunk_strategy", "fifo",
    "Chunk execution strategy: 'fifo' (execute all), 'receding' (replan every step)."
)
flags.DEFINE_integer(
    "replan_interval", 1,
    "For receding horizon: replan every N steps. Only used when chunk_strategy='receding'."
)
flags.DEFINE_integer(
    "exec_chunk_size", None,
    "Number of actions to actually execute from each chunk. If not set, defaults to chunk_size. Must be <= chunk_size."
)
flags.DEFINE_integer(
    "drop_chunk_size", 0,
    "Number of earliest actions to drop from the selected execution chunk for latency compensation. Must satisfy 0 <= drop_chunk_size < exec_chunk_size.",
)

# Flow Matching specific flags
flags.DEFINE_integer(
    "fm_inference_steps", 10,
    "Number of Euler integration steps for Flow Matching inference."
)
flags.DEFINE_boolean(
    "fm_mask_padding", False,
    "Whether to mask loss for padded actions in Flow Matching training."
)
flags.DEFINE_boolean(
    "fm_freeze_encoder", False,
    "Stop gradient at encoder output (only train UNet). Much faster training."
)
flags.DEFINE_list(
    "fm_down_dims", None,
    "UNet channel widths, e.g. '128,256,512'. Default: 256,512,1024."
)
flags.DEFINE_boolean(
    "fm_use_pretrained_backbone", False,
    "Load ImageNet pretrained ResNet18 weights (run convert_resnet18_imagenet.py first)."
)
flags.DEFINE_string(
    "fm_velocity_net_type", "unet",
    "Velocity network type: 'unet' (lerobot-style, accurate but slow) or "
    "'mlp' (QC-style, ~10x faster training, good for most tasks)."
)
flags.DEFINE_list(
    "fm_mlp_hidden_dims", None,
    "MLP hidden layer widths when fm_velocity_net_type=mlp, e.g. '256,256,256'."
)
flags.DEFINE_string(
    "fm_encoder_type", "resnet18-spatial-softmax",
    "Encoder type: 'resnet18-spatial-softmax' (11M params) or 'resnet10-spatial-softmax' (5M, faster)."
)

flags.DEFINE_boolean(
    "debug", False, "Debug mode."
)  # debug mode will disable wandb logging
flags.DEFINE_string(
    "wandb_mode", None,
    "W&B mode override: 'online', 'offline', or 'disabled'. "
    "If set, this script will export WANDB_MODE before logger init."
)
flags.DEFINE_string(
    "wandb_dir", None,
    "W&B local directory override. If set, this script will export WANDB_DIR."
)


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
    bc_agent,
    sampling_rng,
    pipeline=None,
    chunk_manager=None,
    policy_type: str = "bc",
):
    """
    Evaluation loop for BC agent. Supports standard BC, action chunking, and flow matching.
    
    Args:
        env: Gym environment.
        bc_agent: BCAgent, BCChunkAgent, or FlowMatchingAgent.
        sampling_rng: JAX random key.
        pipeline: Data pipeline for action denormalization.
        chunk_manager: Optional ChunkManager for action chunking.
        policy_type: Policy type ('bc', 'bc_chunk', 'flow_matching').
    """
    if pipeline is None:
        pipeline = DataPipeline()

    success_counter = 0
    time_list = []
    
    # Additional kwargs for flow matching inference
    sample_kwargs = {"argmax": True}
    if policy_type == "flow_matching":
        sample_kwargs["num_inference_steps"] = FLAGS.fm_inference_steps
    
    for episode in range(FLAGS.eval_n_trajs):
        obs, _ = env.reset()
        done = False
        start_time = time.time()
        step_count = 0
        
        # Reset chunk manager at episode start
        if chunk_manager is not None:
            chunk_manager.reset()
        
        while not done:
            sampling_rng, key = jax.random.split(sampling_rng)
            
            if chunk_manager is not None:
                # Get single action from chunk manager (handles chunk prediction internally)
                # device_put ensures observations are on accelerator before inference
                action = chunk_manager.get_action(
                    bc_agent, jax.device_put(obs), key, **sample_kwargs
                )
            else:
                # Standard BC: single action prediction
                action = bc_agent.sample_actions(observations=obs, seed=key, **sample_kwargs)
                action = jax.device_get(action)
            
            # Denormalize action before env.step
            action_denorm = pipeline.denormalize_action(action)
            next_obs, reward, done, truncated, info = env.step(action_denorm)
            
            obs = next_obs
            step_count += 1
            
            if done:
                if reward:
                    dt = time.time() - start_time
                    time_list.append(dt)
                    print(f"Episode {episode}: time={dt:.2f}s, steps={step_count}")
                success_counter += reward
                print(f"Reward: {reward}, Success: {success_counter}/{episode + 1}")

    print(f"\n=== Evaluation Summary ===")
    print(f"Success rate: {success_counter / FLAGS.eval_n_trajs:.2%}")
    if time_list:
        print(f"Average time (success): {np.mean(time_list):.2f}s")


##############################################################################


def train(
    bc_agent,
    bc_replay_buffer,
    config: DefaultTrainingConfig,
    wandb_logger=None,
    pipeline=None,
    chunk_size: int = 1,
    policy_type: str = "bc",
):
    """Train BC agent. Supports standard BC, action chunking, and flow matching.
    
    Args:
        bc_agent: BCAgent, BCChunkAgent, or FlowMatchingAgent.
        bc_replay_buffer: Replay buffer with demo data.
        config: Training configuration.
        wandb_logger: W&B logger.
        pipeline: Data pipeline for action normalization.
        chunk_size: Action chunk size (1 = standard BC).
        policy_type: Policy type ('bc', 'bc_chunk', 'flow_matching').
    """
    if pipeline is None:
        pipeline = DataPipeline()

    if chunk_size > 1:
        # Action chunk training: use iterator with chunk sampling
        log_key = "flow_matching" if policy_type == "flow_matching" else "bc_chunk"
        print_green(f"Training {policy_type} with action chunks (chunk_size={chunk_size})")
        
        bc_chunk_iterator = bc_replay_buffer.get_chunk_iterator(
            batch_size=config.batch_size,
            chunk_size=chunk_size,
            device=sharding.replicate(),
        )
        
        for step in tqdm.tqdm(
            range(FLAGS.train_steps),
            dynamic_ncols=True,
            desc=f"{policy_type}_pretraining",
        ):
            batch = next(bc_chunk_iterator)
            batch = pipeline.normalize_batch(batch)
            
            bc_agent, bc_update_info = bc_agent.update(batch)
            
            if step % config.log_period == 0 and wandb_logger:
                wandb_logger.log({log_key: bc_update_info}, step=step)
            if step > 0 and step % 10000 == 0:
                checkpoints.save_checkpoint(
                    os.path.abspath(FLAGS.bc_checkpoint_path), 
                    bc_agent.state, 
                    step=step, 
                    keep=5
                )
    else:
        # Standard BC training
        bc_replay_iterator = bc_replay_buffer.get_iterator(
            sample_args={
                "batch_size": config.batch_size,
                "pack_obs_and_next_obs": False,
            },
            device=sharding.replicate(),
        )
        
        for step in tqdm.tqdm(
            range(FLAGS.train_steps),
            dynamic_ncols=True,
            desc="bc_pretraining",
        ):
            batch = next(bc_replay_iterator)
            batch = pipeline.normalize_batch(batch)
            bc_agent, bc_update_info = bc_agent.update(batch)
            
            if step % config.log_period == 0 and wandb_logger:
                wandb_logger.log({"bc": bc_update_info}, step=step)
            if step > FLAGS.train_steps - 100 and step % 10 == 0:
                checkpoints.save_checkpoint(
                    os.path.abspath(FLAGS.bc_checkpoint_path), 
                    bc_agent.state, 
                    step=step, 
                    keep=5
                )
    
    print_green("bc pretraining done and saved checkpoint")


##############################################################################


def main(_):
    config: DefaultTrainingConfig = CONFIG_MAPPING[FLAGS.exp_name]()

    assert config.batch_size % num_devices == 0
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    eval_mode = FLAGS.eval_n_trajs > 0
    
    # Determine policy type and chunk settings
    policy_type = FLAGS.policy_type
    chunk_size = FLAGS.chunk_size
    
    # For standard BC, chunk_size is always 1
    if policy_type == "bc":
        chunk_size = 1
        use_chunking = False
    else:
        use_chunking = True
        assert chunk_size > 1, f"chunk_size must be > 1 for {policy_type}"
    
    if use_chunking:
        print_green(f"Policy: {policy_type}, chunk_size={chunk_size}, strategy={FLAGS.chunk_strategy}")
        if FLAGS.drop_chunk_size > 0:
            print_yellow(
                f"Latency compensation enabled: exec_chunk_size={FLAGS.exec_chunk_size or chunk_size}, "
                f"drop_chunk_size={FLAGS.drop_chunk_size}, "
                f"effective_exec={ (FLAGS.exec_chunk_size or chunk_size) - FLAGS.drop_chunk_size }"
            )
    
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

    # ---- Build data pipeline ----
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

    # ---- Create BC agent based on policy type ----
    if policy_type == "flow_matching":
        fm_down_dims = (
            tuple(int(d) for d in FLAGS.fm_down_dims)
            if FLAGS.fm_down_dims
            else (256, 512, 1024)
        )
        fm_mlp_hidden_dims = (
            tuple(int(d) for d in FLAGS.fm_mlp_hidden_dims)
            if FLAGS.fm_mlp_hidden_dims
            else (512, 512, 512, 512)
        )
        bc_agent = make_flow_matching_agent(
            seed=FLAGS.seed,
            sample_obs=norm_obs_space.sample(),
            sample_action=norm_action_space.sample(),
            horizon=chunk_size,
            image_keys=config.image_keys,
            encoder_type=FLAGS.fm_encoder_type,
            velocity_net_type=FLAGS.fm_velocity_net_type,
            down_dims=fm_down_dims,
            mlp_hidden_dims=fm_mlp_hidden_dims,
            do_mask_loss_for_padding=FLAGS.fm_mask_padding,
            num_inference_steps=FLAGS.fm_inference_steps,
            freeze_encoder=FLAGS.fm_freeze_encoder,
        )
        if FLAGS.fm_use_pretrained_backbone:
            if "mobilenetv2" in FLAGS.fm_encoder_type:
                bc_agent = load_mobilenetv2_params(bc_agent, image_keys=config.image_keys)
            elif "resnet18" in FLAGS.fm_encoder_type:
                bc_agent = load_resnet18_params(bc_agent, image_keys=config.image_keys)
            elif "resnet10" in FLAGS.fm_encoder_type:
                bc_agent = load_resnet10_params(bc_agent, image_keys=config.image_keys)
    elif policy_type == "bc_chunk":
        bc_agent = make_bc_chunk_agent(
            seed=FLAGS.seed,
            sample_obs=norm_obs_space.sample(),
            sample_action=norm_action_space.sample(),
            chunk_size=chunk_size,
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
        )
    else:  # policy_type == "bc"
        bc_agent = make_bc_agent(
            seed=FLAGS.seed,
            sample_obs=norm_obs_space.sample(),
            sample_action=norm_action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
        )

    # replicate agent across devices
    bc_agent = jax.device_put(
        jax.tree_util.tree_map(jnp.array, bc_agent), sharding.replicate()
    )

    # ---- Create chunk manager for eval (if using chunking) ----
    chunk_manager = None
    if use_chunking:
        if FLAGS.chunk_strategy == "fifo":
            chunk_manager = FIFOChunkManager(
                chunk_size=chunk_size,
                exec_chunk_size=FLAGS.exec_chunk_size,
                drop_chunk_size=FLAGS.drop_chunk_size,
            )
        elif FLAGS.chunk_strategy == "receding":
            chunk_manager = RecedingHorizonChunkManager(
                chunk_size=chunk_size,
                exec_chunk_size=FLAGS.exec_chunk_size,
                drop_chunk_size=FLAGS.drop_chunk_size,
                replan_interval=FLAGS.replan_interval,
            )
        else:
            raise ValueError(f"Unknown chunk strategy: {FLAGS.chunk_strategy}")

    if not eval_mode:
        assert not os.path.isdir(
            os.path.join(FLAGS.bc_checkpoint_path, f"checkpoint_{FLAGS.train_steps}")
        )

        bc_replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
        )

        # set up wandb and logging
        if FLAGS.wandb_mode is not None:
            wandb_mode = FLAGS.wandb_mode.lower()
            if wandb_mode not in {"online", "offline", "disabled"}:
                raise ValueError(
                    f"Invalid --wandb_mode={FLAGS.wandb_mode}. "
                    "Expected one of: online, offline, disabled."
                )
            os.environ["WANDB_MODE"] = wandb_mode
            print_green(f"W&B mode set by flag: {wandb_mode}")
        if FLAGS.wandb_dir is not None:
            os.environ["WANDB_DIR"] = FLAGS.wandb_dir
            print_green(f"W&B dir set by flag: {FLAGS.wandb_dir}")

        if policy_type == "flow_matching":
            desc_suffix = f"_fm{chunk_size}"
        elif policy_type == "bc_chunk":
            desc_suffix = f"_chunk{chunk_size}"
        else:
            desc_suffix = ""
        wandb_logger = make_wandb_logger(
            project="hil-serl",
            description=FLAGS.exp_name + desc_suffix,
            debug=FLAGS.debug,
        )

        demo_dir = FLAGS.demo_path or os.path.join(os.getcwd(), "demo_data")
        demo_files = sorted(glob.glob(os.path.join(demo_dir, "*.pkl")))
        assert len(demo_files) > 0, f"No .pkl files found in {demo_dir}"

        from serl_launcher.data.data_store import populate_data_store as _populate

        print_green(f"Loading demos from: {demo_dir} ({len(demo_files)} files)")
        _populate(bc_replay_buffer, demo_files, default_task_id=0)
        print(f"bc replay buffer size: {len(bc_replay_buffer)}")

        # learner loop
        print_green("starting learner loop")
        train(
            bc_agent=bc_agent,
            bc_replay_buffer=bc_replay_buffer,
            wandb_logger=wandb_logger,
            config=config,
            pipeline=pipeline,
            chunk_size=chunk_size,
            policy_type=policy_type,
        )

    else:
        rng = jax.random.PRNGKey(FLAGS.seed)
        sampling_rng = jax.device_put(rng, sharding.replicate())

        bc_ckpt = checkpoints.restore_checkpoint(
            FLAGS.bc_checkpoint_path,
            bc_agent.state,
        )
        bc_agent = bc_agent.replace(state=bc_ckpt)

        print_green(f"starting actor loop ({policy_type}" + (f", chunk_size={chunk_size})" if use_chunking else ")"))
        eval(
            env=env,
            bc_agent=bc_agent,
            sampling_rng=sampling_rng,
            pipeline=pipeline,
            chunk_manager=chunk_manager,
            policy_type=policy_type,
        )


if __name__ == "__main__":
    app.run(main)
