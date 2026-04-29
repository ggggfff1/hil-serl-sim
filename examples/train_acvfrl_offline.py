#!/usr/bin/env python3
"""
ACVFRL Offline Training Script.

Trains the ACVFRL agent (Velocity-Field RL) on a static demonstration dataset.
Combines BC flow matching with velocity-space Q-learning.

Usage:
    python train_acvfrl_offline.py --exp_name so101_pick_cube_real \
        --demo_path /path/to/demo_dir \
        --checkpoint_path /path/to/save \
        --train_steps 100000

    python train_acvfrl_offline.py --exp_name so101_pick_cube_real \
        --checkpoint_path /path/to/ckpt \
        --eval_n_trajs 20

    # Resume (same --checkpoint_path; loads latest checkpoint_* and continues)
    python train_acvfrl_offline.py ... --resume
"""

import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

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
import pickle as pkl

try:
    from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
except ModuleNotFoundError:
    from gymnasium.wrappers import RecordEpisodeStatistics

from serl_launcher.agents.continuous.acvfrl import ACVFRLAgent
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.launcher import (
    make_acvfrl_agent,
    make_wandb_logger,
)
from serl_launcher.utils.train_utils import load_resnet10_params, load_resnet18_params, load_mobilenetv2_params
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

from experiments.mappings import CONFIG_MAPPING
from experiments.config import DefaultTrainingConfig
from data_pipeline import DataPipeline, ActionNormalizer, RewardBias, build_pipeline
from chunk_manager import FIFOChunkManager, RecedingHorizonChunkManager

FLAGS = flags.FLAGS

flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_string("checkpoint_path", None, "Path to save/load checkpoints.")
flags.DEFINE_string("demo_path", None, "Directory containing demo .pkl files.")
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate (0 = train mode).")
flags.DEFINE_integer("train_steps", 100000, "Number of training steps.")
flags.DEFINE_boolean("save_video", False, "Save video of the evaluation.")

flags.DEFINE_integer("chunk_size", 32, "Action chunk size (horizon).")
flags.DEFINE_string("chunk_strategy", "fifo", "Chunk execution strategy: 'fifo' or 'receding'.")
flags.DEFINE_integer("replan_interval", 1, "For receding horizon: replan every N steps.")
flags.DEFINE_integer("exec_chunk_size", 16, "Number of actions to execute from each chunk.")

flags.DEFINE_integer("flow_steps", 10, "Number of Euler steps for flow inference.")
flags.DEFINE_string("velocity_net_type", "unet", "Velocity network type: 'unet' or 'mlp'.")
flags.DEFINE_list("down_dims", None, "UNet channel widths, e.g. '128,256,512'.")
flags.DEFINE_list("mlp_hidden_dims", None, "MLP hidden dims for velocity net.")
flags.DEFINE_string("encoder_type", "resnet10-spatial-softmax", "Encoder type.")
flags.DEFINE_boolean("use_pretrained_backbone", False, "Load ImageNet pretrained weights.")

flags.DEFINE_float("discount", 0.99, "Discount factor.")
flags.DEFINE_float("tau", 0.005, "Target network update rate.")
flags.DEFINE_float("bc_coeff", 1000.0, "BC flow loss coefficient.")
flags.DEFINE_float("q_v_guidance_coeff", 1.0, "Q_v guidance loss coefficient.")
flags.DEFINE_boolean("normalize_q_loss", False, "Whether to normalize Q loss.")
flags.DEFINE_string("q_agg", "mean", "Q aggregation: 'min' or 'mean'.")
flags.DEFINE_float("policy_noise", 0.0, "TD3-style target policy smoothing noise.")
flags.DEFINE_float("noise_clip", 0.0, "Target noise clipping range.")
flags.DEFINE_float("actor_lr", 3e-4, "Actor learning rate.")

flags.DEFINE_integer("policy_delay", 1, "Update actor every N training steps.")
flags.DEFINE_float("reward_bias", 0.0, "Constant added to rewards (e.g. -1.0 for sparse {0,1} -> {-1,0}).")
flags.DEFINE_string(
    "action_mode", "absolute",
    "Action space mode: 'absolute' or 'delta'."
)
flags.DEFINE_boolean("debug", False, "Debug mode (disables wandb logging).")
flags.DEFINE_boolean(
    "resume",
    False,
    "If True, load latest Flax checkpoint under --checkpoint_path and continue "
    "from the next step until --train_steps (same flags as original run).",
)

devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def _latest_offline_checkpoint_dir(ckpt_root: str):
    """Directory of the newest Flax step checkpoint, or None."""
    root = os.path.abspath(ckpt_root)
    latest = checkpoints.latest_checkpoint(root)
    if latest is not None:
        return latest
    candidates = glob.glob(os.path.join(root, "checkpoint_*"))
    if not candidates:
        return None

    def _step(p):
        try:
            return int(os.path.basename(os.path.normpath(p)).split("_", 1)[1])
        except (IndexError, ValueError):
            return -1

    return max(candidates, key=_step)


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def print_yellow(x):
    return print("\033[93m {}\033[00m".format(x))


##############################################################################


def eval(env, agent, sampling_rng, pipeline=None, chunk_manager=None):
    if pipeline is None:
        pipeline = DataPipeline()

    success_counter = 0
    time_list = []
    return_list = []

    sample_kwargs = {"num_inference_steps": FLAGS.flow_steps}

    for episode in range(FLAGS.eval_n_trajs):
        obs, _ = env.reset()
        pipeline.reset_actor_state()
        done = False
        start_time = time.time()
        step_count = 0
        episode_return = 0.0

        if chunk_manager is not None:
            chunk_manager.reset()

        while not done:
            sampling_rng, key = jax.random.split(sampling_rng)
            norm_obs = pipeline.normalize_obs(obs)

            if chunk_manager is not None:
                action = chunk_manager.get_action(
                    agent, jax.device_put(norm_obs), key, **sample_kwargs
                )
            else:
                actions = agent.sample_actions(
                    observations=jax.device_put(norm_obs),
                    seed=key,
                    **sample_kwargs,
                )
                action = jax.device_get(actions)[0]

            action_denorm = pipeline.denormalize_action(action, obs=obs)
            next_obs, reward, terminated, truncated, info = env.step(action_denorm)
            done = bool(terminated or truncated)

            obs = next_obs
            step_count += 1
            episode_return += reward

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
    config,
    wandb_logger=None,
    pipeline=None,
    start_step: int = 0,
):
    if pipeline is None:
        pipeline = DataPipeline()

    chunk_size = FLAGS.chunk_size
    print_green(f"Training ACVFRL offline with action chunks (chunk_size={chunk_size})")
    if start_step > 0:
        print_green(f"Resuming from step {start_step} (target {FLAGS.train_steps} total)")

    chunk_iterator = replay_buffer.get_chunk_iterator(
        batch_size=config.batch_size,
        chunk_size=chunk_size,
        device=sharding.replicate(),
        discount=FLAGS.discount,
        reward_bias=FLAGS.reward_bias,
    )

    timer = Timer()

    train_critic_networks = frozenset({"critic"})
    train_all_networks = frozenset({"critic", "actor"})

    for step in tqdm.tqdm(
        range(start_step, FLAGS.train_steps),
        dynamic_ncols=True,
        desc="acvfrl_offline",
        initial=start_step,
        total=FLAGS.train_steps,
    ):
        with timer.context("sample"):
            batch = next(chunk_iterator)
            batch = pipeline.normalize_batch(batch)

        with timer.context("train"):
            if FLAGS.policy_delay <= 1 or step % FLAGS.policy_delay == 0:
                agent, update_info = agent.update(
                    batch, networks_to_update=train_all_networks
                )
            else:
                agent, update_info = agent.update(
                    batch, networks_to_update=train_critic_networks
                )

        if step % config.log_period == 0:
            if wandb_logger:
                wandb_logger.log({"acvfrl_offline": update_info}, step=step)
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
    print_green("ACVFRL offline training done and saved checkpoint")
    return agent


##############################################################################


def main(_):
    assert FLAGS.exp_name is not None, "Must specify --exp_name"

    config: DefaultTrainingConfig = CONFIG_MAPPING[FLAGS.exp_name]()

    assert config.batch_size % num_devices == 0
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."

    eval_mode = FLAGS.eval_n_trajs > 0
    chunk_size = FLAGS.chunk_size

    print_green(f"ACVFRL Offline: chunk_size={chunk_size}, strategy={FLAGS.chunk_strategy}")

    if FLAGS.exp_name == 'pick_cube_sim' or FLAGS.exp_name == 'so101_pick_cube_sim':
        if eval_mode:
            env = config.get_environment(
                fake_env=False, save_video=FLAGS.save_video, classifier=True,
            )
        else:
            env = config.get_environment(
                fake_env=True, save_video=FLAGS.save_video,
                classifier=True, render_mode="rgb_array",
            )
    else:
        env = config.get_environment(
            fake_env=not eval_mode, save_video=FLAGS.save_video, classifier=True,
        )
    env = RecordEpisodeStatistics(env)

    action_mode = getattr(config, "action_mode", FLAGS.action_mode)
    pipeline = build_pipeline(env, config, action_mode=action_mode)

    if FLAGS.reward_bias != 0.0:
        # NOTE: ``reward_bias`` MUST be applied per-step *before* the chunk
        # cumulative reward is computed in the replay buffer. Applying it to
        # the already-accumulated chunk reward (via pipeline.RewardBias) is
        # semantically wrong for chunk-level TD and leads to an incorrect Q
        # fixed point. We therefore pass ``reward_bias`` straight into the
        # chunk iterator and do NOT add ``RewardBias`` to the pipeline.
        print_green(
            f"reward_bias={FLAGS.reward_bias} will be applied per-step in the "
            f"chunk iterator (before cumulative-reward computation)."
        )

    norm_action_space = pipeline.get_action_space(env.action_space)
    norm_obs_space = pipeline.get_obs_space(env.observation_space)

    down_dims = (
        tuple(int(d) for d in FLAGS.down_dims) if FLAGS.down_dims else (256, 512, 1024)
    )
    mlp_hidden_dims = (
        tuple(int(d) for d in FLAGS.mlp_hidden_dims)
        if FLAGS.mlp_hidden_dims else (512, 512, 512, 512)
    )

    agent = make_acvfrl_agent(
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
        bc_coeff=FLAGS.bc_coeff,
        q_v_guidance_coeff=FLAGS.q_v_guidance_coeff,
        normalize_q_loss=FLAGS.normalize_q_loss,
        q_agg=FLAGS.q_agg,
        flow_steps=FLAGS.flow_steps,
        policy_noise=FLAGS.policy_noise,
        noise_clip=FLAGS.noise_clip,
        actor_lr=FLAGS.actor_lr,
    )

    if FLAGS.use_pretrained_backbone:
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
            chunk_size=chunk_size, exec_chunk_size=FLAGS.exec_chunk_size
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
            description=f"{FLAGS.exp_name}_acvfrl_offline_{chunk_size}",
            debug=FLAGS.debug,
        )

        demo_dir = FLAGS.demo_path or os.path.join(os.getcwd(), "demo_data")
        demo_files = sorted(glob.glob(os.path.join(demo_dir, "*.pkl")))
        assert len(demo_files) > 0, f"No .pkl files found in {demo_dir}"

        from serl_launcher.data.data_store import populate_data_store as _populate

        print_green(f"Loading demos from: {demo_dir} ({len(demo_files)} files)")
        _populate(replay_buffer, demo_files, default_task_id=0)
        print_green(f"Replay buffer size: {len(replay_buffer)}")

        start_step = 0
        if FLAGS.resume:
            latest_dir = _latest_offline_checkpoint_dir(FLAGS.checkpoint_path)
            if latest_dir is None:
                print(
                    f"[resume] No checkpoint found under {FLAGS.checkpoint_path}; "
                    "starting from step 0."
                )
            else:
                ckpt = checkpoints.restore_checkpoint(
                    os.path.abspath(FLAGS.checkpoint_path),
                    agent.state,
                )
                agent = agent.replace(state=ckpt)
                name = os.path.basename(os.path.normpath(latest_dir))
                if name.startswith("checkpoint_"):
                    start_step = int(name.split("_", 1)[1]) + 1
                else:
                    start_step = 0
                print_green(
                    f"[resume] Loaded latest <= {latest_dir} — continuing from step {start_step}"
                )
        if start_step >= FLAGS.train_steps:
            print_green(
                f"Nothing to do: start_step={start_step} >= train_steps={FLAGS.train_steps}"
            )
        else:
            print_green("Starting ACVFRL offline training")
            train(
                agent=agent,
                replay_buffer=replay_buffer,
                config=config,
                wandb_logger=wandb_logger,
                pipeline=pipeline,
                start_step=start_step,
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
