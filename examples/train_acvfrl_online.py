#!/usr/bin/env python3
"""
ACVFRL Online Training Script.

Implements online RL training with ACVFRL using Actor-Learner architecture.
Can load a pretrained ACVFRL offline checkpoint.

Key features:
- Actor-Learner architecture for distributed training
- 50/50 sampling from demo buffer and online replay buffer (like RLPD)
- Human intervention support for data collection
- Can load pretrained ACVFRL offline checkpoint

Usage:
    # Learner (on GPU machine)
    python train_acvfrl_online.py --exp_name so101_pick_cube_real --learner \
        --demo_path /path/to/demo.pkl --checkpoint_path /path/to/save

    # Actor (can be on same or different machine)
    python train_acvfrl_online.py --exp_name so101_pick_cube_real --actor \
        --ip <learner_ip> --checkpoint_path /path/to/save

    # With pretrained offline checkpoint
    python train_acvfrl_online.py --exp_name so101_pick_cube_real --learner \
        --pretrain_checkpoint_path /path/to/offline_ckpt \
        --demo_path /path/to/demo.pkl --checkpoint_path /path/to/save
"""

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
import copy
import pickle as pkl

try:
    from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
except ModuleNotFoundError:
    from gymnasium.wrappers import RecordEpisodeStatistics
from natsort import natsorted

from serl_launcher.agents.continuous.acvfrl import ACVFRLAgent
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches

from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from serl_launcher.utils.launcher import (
    make_acvfrl_agent,
    make_trainer_config,
    make_wandb_logger,
)
from serl_launcher.utils.train_utils import load_resnet10_params, load_resnet18_params, load_mobilenetv2_params
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

from experiments.mappings import CONFIG_MAPPING
from data_pipeline import DataPipeline, ActionNormalizer, RewardBias
from chunk_manager import FIFOChunkManager, RecedingHorizonChunkManager

FLAGS = flags.FLAGS

flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_string("task", "default_task", "Task description string for this session.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.")
flags.DEFINE_string("checkpoint_path", None, "Path to save checkpoints.")
flags.DEFINE_integer("eval_checkpoint_step", 0, "Step to evaluate the checkpoint.")
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate.")
flags.DEFINE_boolean("save_video", False, "Save video.")

flags.DEFINE_integer("chunk_size", 32, "Action chunk size (horizon).")
flags.DEFINE_string("chunk_strategy", "fifo", "Chunk execution strategy: 'fifo' or 'receding'.")
flags.DEFINE_integer("replan_interval", 1, "For receding horizon: replan every N steps.")
flags.DEFINE_integer("exec_chunk_size", 16, "Number of actions to execute from each chunk.")

flags.DEFINE_integer("flow_steps", 10, "Number of Euler steps for flow inference.")
flags.DEFINE_string("velocity_net_type", "unet", "Velocity network type: 'unet' or 'mlp'.")
flags.DEFINE_list("down_dims", None, "UNet channel widths.")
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
flags.DEFINE_float("exploration_noise", 0.0, "Exploration noise std (default: off).")

flags.DEFINE_integer("policy_delay", 2, "Update actor every N learner steps.")

flags.DEFINE_string("pretrain_checkpoint_path", None,
    "Path to pretrained ACVFRL offline checkpoint.")

flags.DEFINE_float("reward_bias", 0.0, "Constant added to rewards (e.g. -1.0 for sparse {0,1} -> {-1,0}).")
flags.DEFINE_boolean("debug", False, "Debug mode (disables wandb logging).")

devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def print_yellow(x):
    return print("\033[93m {}\033[00m".format(x))


##############################################################################


def actor(agent, data_store, intvn_data_store, env, sampling_rng,
          config, pipeline=None, chunk_manager=None, task_id=0, task_map=None):
    """Actor loop for online data collection."""
    if pipeline is None:
        pipeline = DataPipeline()

    sample_kwargs = {"num_inference_steps": FLAGS.flow_steps}

    if FLAGS.eval_checkpoint_step:
        success_counter = 0
        time_list = []

        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
            step=FLAGS.eval_checkpoint_step,
        )
        agent = agent.replace(state=ckpt)

        for episode in range(FLAGS.eval_n_trajs):
            obs, _ = env.reset()
            done = False
            start_time = time.time()

            if chunk_manager is not None:
                chunk_manager.reset()

            while not done:
                sampling_rng, key = jax.random.split(sampling_rng)

                if chunk_manager is not None:
                    actions = chunk_manager.get_action(
                        agent, jax.device_put(obs), key, **sample_kwargs
                    )
                else:
                    actions = agent.sample_actions(
                        observations=jax.device_put(obs),
                        seed=key,
                        **sample_kwargs,
                    )
                    actions = jax.device_get(actions)

                actions = pipeline.denormalize_action(actions)
                next_obs, reward, done, truncated, info = env.step(actions)
                obs = next_obs

                if done:
                    if reward:
                        dt = time.time() - start_time
                        time_list.append(dt)
                        print(f'Delta time: {dt}')
                    success_counter += int(info.get('succeed', reward))
                    print(f"Reward: {reward}    Success: {success_counter}/{episode + 1}")

        print(f"Success rate: {success_counter / FLAGS.eval_n_trajs}")
        print(f"Average time: {np.mean(time_list) if time_list else 0}")
        return

    start_step = (
        int(os.path.basename(natsorted(glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")))[-1])[12:-4]) + 1
        if FLAGS.checkpoint_path and os.path.exists(os.path.join(FLAGS.checkpoint_path, "buffer"))
        else 0
    )

    datastore_dict = {
        "actor_env": data_store,
        "actor_env_intvn": intvn_data_store,
    }

    client = TrainerClient(
        "actor_env",
        FLAGS.ip,
        make_trainer_config(),
        data_stores=datastore_dict,
        wait_for_server=True,
        timeout_ms=3000,
    )

    def update_params(params):
        nonlocal agent
        agent = agent.replace(state=agent.state.replace(params=params))

    client.recv_network_callback(update_params)

    transitions = []
    demo_transitions = []

    obs, _ = env.reset()
    done = False

    if chunk_manager is not None:
        chunk_manager.reset()

    timer = Timer()
    running_return = 0.0
    already_intervened = False
    intervention_count = 0
    intervention_steps = 0

    pbar = tqdm.tqdm(range(start_step, config.max_steps), dynamic_ncols=True)
    for step in pbar:
        timer.tick("total")

        with timer.context("sample_actions"):
            if step < config.random_steps:
                actions = env.action_space.sample()
            else:
                sampling_rng, key = jax.random.split(sampling_rng)

                if chunk_manager is not None:
                    actions = chunk_manager.get_action(
                        agent, jax.device_put(obs), key, **sample_kwargs
                    )
                else:
                    actions = agent.sample_actions(
                        observations=jax.device_put(obs),
                        seed=key,
                        **sample_kwargs,
                    )
                    actions = jax.device_get(actions)

                if FLAGS.exploration_noise > 0:
                    noise = np.random.normal(0, FLAGS.exploration_noise, actions.shape)
                    actions = np.clip(actions + noise, -1, 1)

                actions = pipeline.denormalize_action(actions)

        with timer.context("step_env"):
            next_obs, reward, done, truncated, info = env.step(actions)
            if "left" in info:
                info.pop("left")
            if "right" in info:
                info.pop("right")

            if "intervene_action" in info:
                actions = info.pop("intervene_action")
                intervention_steps += 1
                if not already_intervened:
                    intervention_count += 1
                    if chunk_manager is not None:
                        chunk_manager.reset()
                already_intervened = True
            else:
                already_intervened = False

            running_return += reward
            transition = dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=reward,
                masks=1.0 - done,
                dones=done,
                task_id=task_id,
            )
            if 'grasp_penalty' in info:
                transition['grasp_penalty'] = info['grasp_penalty']

            data_store.insert(transition)
            transitions.append(copy.deepcopy(transition))

            if already_intervened:
                intvn_data_store.insert(transition)
                demo_transitions.append(copy.deepcopy(transition))

            obs = next_obs
            if done or truncated:
                info["episode"]["intervention_count"] = intervention_count
                info["episode"]["intervention_steps"] = intervention_steps
                stats = {"environment": info}
                client.request("send-stats", stats)
                pbar.set_description(f"last return: {running_return}")
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                client.update()
                obs, _ = env.reset()
                if chunk_manager is not None:
                    chunk_manager.reset()

        if step > 0 and config.buffer_period > 0 and step % config.buffer_period == 0:
            buffer_path = os.path.join(FLAGS.checkpoint_path, "buffer")
            demo_buffer_path = os.path.join(FLAGS.checkpoint_path, "demo_buffer")
            if not os.path.exists(buffer_path):
                os.makedirs(buffer_path)
            if not os.path.exists(demo_buffer_path):
                os.makedirs(demo_buffer_path)
            with open(os.path.join(buffer_path, f"transitions_{step}.pkl"), "wb") as f:
                pkl.dump(transitions, f)
                transitions = []
            with open(os.path.join(demo_buffer_path, f"transitions_{step}.pkl"), "wb") as f:
                pkl.dump(demo_transitions, f)
                demo_transitions = []
            if task_map:
                from serl_launcher.utils.task_token_utils import save_task_map as _save_tm
                _save_tm(task_map, os.path.join(buffer_path, "task_map.json"))
                _save_tm(task_map, os.path.join(demo_buffer_path, "task_map.json"))

        timer.tock("total")

        if step % config.log_period == 0:
            stats = {"timer": timer.get_average_times()}
            client.request("send-stats", stats)


##############################################################################


def learner(rng, agent, replay_buffer, demo_buffer, config,
            wandb_logger=None, pipeline=None):
    """Learner loop for ACVFRL online training."""
    if pipeline is None:
        pipeline = DataPipeline()

    start_step = (
        int(os.path.basename(checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path)))[11:])
        + 1
        if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path)
        else 0
    )
    step = start_step

    def stats_callback(type: str, payload: dict) -> dict:
        assert type == "send-stats", f"Invalid request type: {type}"
        if wandb_logger is not None:
            wandb_logger.log(payload, step=step)
        return {}

    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
    server.start(threaded=True)

    pbar = tqdm.tqdm(
        total=config.training_starts,
        initial=len(replay_buffer),
        desc="Filling up replay buffer",
        position=0,
        leave=True,
    )
    while len(replay_buffer) < config.training_starts:
        pbar.update(len(replay_buffer) - pbar.n)
        time.sleep(1)
    pbar.update(len(replay_buffer) - pbar.n)
    pbar.close()

    server.publish_network(agent.state.params)
    print_green("Sent initial network to actor")

    chunk_size = FLAGS.chunk_size

    replay_iterator = replay_buffer.get_chunk_iterator(
        batch_size=config.batch_size // 2,
        chunk_size=chunk_size,
        device=sharding.replicate(),
    )
    demo_iterator = demo_buffer.get_chunk_iterator(
        batch_size=config.batch_size // 2,
        chunk_size=chunk_size,
        device=sharding.replicate(),
    )

    timer = Timer()

    train_critic_networks = frozenset({"critic"})
    train_all_networks = frozenset({"critic", "actor"})

    for step in tqdm.tqdm(
        range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"
    ):
        for critic_step in range(config.cta_ratio - 1):
            with timer.context("sample_replay_buffer"):
                batch = next(replay_iterator)
                demo_batch = next(demo_iterator)
                batch = concat_batches(batch, demo_batch, axis=0)
                batch = pipeline.normalize_batch(batch)

            with timer.context("train_critics"):
                agent, critics_info = agent.update(
                    batch, networks_to_update=train_critic_networks,
                )

        with timer.context("train"):
            batch = next(replay_iterator)
            demo_batch = next(demo_iterator)
            batch = concat_batches(batch, demo_batch, axis=0)
            batch = pipeline.normalize_batch(batch)

            if step % FLAGS.policy_delay == 0:
                agent, update_info = agent.update(
                    batch, networks_to_update=train_all_networks,
                )
            else:
                agent, update_info = agent.update(
                    batch, networks_to_update=train_critic_networks,
                )

        if step > 0 and step % config.steps_per_update == 0:
            agent = jax.block_until_ready(agent)
            server.publish_network(agent.state.params)

        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)

        if step > 0 and config.checkpoint_period and step % config.checkpoint_period == 0:
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path), agent.state, step=step, keep=100
            )


##############################################################################


def main(_):
    global config
    config = CONFIG_MAPPING[FLAGS.exp_name]()

    assert config.batch_size % num_devices == 0
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, sampling_rng = jax.random.split(rng)

    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."

    chunk_size = FLAGS.chunk_size

    if FLAGS.exp_name == 'pick_cube_sim' or FLAGS.exp_name == 'so101_pick_cube_sim':
        if FLAGS.actor:
            env = config.get_environment(
                fake_env=FLAGS.learner, save_video=FLAGS.save_video, classifier=True,
            )
        else:
            env = config.get_environment(
                fake_env=FLAGS.learner, save_video=FLAGS.save_video,
                classifier=True, render_mode="rgb_array",
            )
    else:
        env = config.get_environment(
            fake_env=FLAGS.learner, save_video=FLAGS.save_video,
            classifier=True, render_mode="rgb_array",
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
                f"Auto-added ActionNormalizer: [{al.min():.2f}..{ah.max():.2f}] -> [-1, 1]"
            )

    if FLAGS.reward_bias != 0.0:
        pipeline.add(RewardBias(FLAGS.reward_bias))
        print_green(f"Added RewardBias({FLAGS.reward_bias}): reward' = reward + ({FLAGS.reward_bias})")

    norm_action_space = pipeline.get_action_space(env.action_space)
    norm_obs_space = pipeline.get_obs_space(env.observation_space)

    rng, sampling_rng = jax.random.split(rng)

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

    if FLAGS.pretrain_checkpoint_path:
        print_green(f"Loading pretrained ACVFRL checkpoint from {FLAGS.pretrain_checkpoint_path}")
        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.pretrain_checkpoint_path),
            agent.state,
        )
        agent = agent.replace(state=ckpt)
        print_green("Loaded pretrained checkpoint")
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
            chunk_size=chunk_size, exec_chunk_size=FLAGS.exec_chunk_size
        )
    elif FLAGS.chunk_strategy == "receding":
        chunk_manager = RecedingHorizonChunkManager(
            chunk_size=chunk_size,
            exec_chunk_size=FLAGS.exec_chunk_size,
            replan_interval=FLAGS.replan_interval,
        )

    if FLAGS.checkpoint_path is not None and os.path.exists(FLAGS.checkpoint_path):
        latest = checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
        if latest:
            input("Checkpoint path exists. Press Enter to resume training.")
            ckpt = checkpoints.restore_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path),
                agent.state,
            )
            agent = agent.replace(state=ckpt)
            ckpt_number = os.path.basename(latest)[11:]
            print_green(f"Loaded previous checkpoint at step {ckpt_number}.")

    def create_replay_buffer_and_wandb_logger():
        replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
        )
        wandb_logger = make_wandb_logger(
            project="hil-serl",
            description=FLAGS.exp_name + f"_acvfrl_online_{chunk_size}",
            debug=FLAGS.debug,
        )
        return replay_buffer, wandb_logger

    if FLAGS.learner:
        sampling_rng = jax.device_put(sampling_rng, device=sharding.replicate())
        replay_buffer, wandb_logger = create_replay_buffer_and_wandb_logger()
        demo_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
        )

        from serl_launcher.data.data_store import populate_data_store as _populate
        from serl_launcher.utils.task_token_utils import (
            collect_task_maps_from_demo_paths, resolve_task_id,
        )

        all_demo_sources = list(FLAGS.demo_path or [])
        if FLAGS.checkpoint_path:
            for sub in ("buffer", "demo_buffer"):
                sub_dir = os.path.join(FLAGS.checkpoint_path, sub)
                if os.path.isdir(sub_dir):
                    all_demo_sources.append(sub_dir)
        learner_task_map = collect_task_maps_from_demo_paths(all_demo_sources)
        if FLAGS.task:
            _, learner_task_map = resolve_task_id(FLAGS.task, learner_task_map)
        if learner_task_map:
            print_green(f"Learner task_map: {learner_task_map}")

        assert FLAGS.demo_path is not None, "Must provide --demo_path for learner"
        _populate(demo_buffer, list(FLAGS.demo_path), default_task_id=0)
        print_green(f"Demo buffer size: {len(demo_buffer)}")
        print_green(f"Online buffer size: {len(replay_buffer)}")

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "buffer")
        ):
            buffer_files = sorted(glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")))
            if buffer_files:
                _populate(replay_buffer, buffer_files, default_task_id=0)
            print_green(f"Loaded buffer data. Replay buffer size: {len(replay_buffer)}")

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "demo_buffer")
        ):
            demo_files = sorted(glob.glob(os.path.join(FLAGS.checkpoint_path, "demo_buffer/*.pkl")))
            if demo_files:
                _populate(demo_buffer, demo_files, default_task_id=0)
            print_green(f"Loaded demo buffer. Demo buffer size: {len(demo_buffer)}")

        print_green("Starting ACVFRL online learner loop")
        learner(
            sampling_rng,
            agent,
            replay_buffer,
            demo_buffer=demo_buffer,
            config=config,
            wandb_logger=wandb_logger,
            pipeline=pipeline,
        )

    elif FLAGS.actor:
        sampling_rng = jax.device_put(sampling_rng, sharding.replicate())
        data_store = QueuedDataStore(50000)
        intvn_data_store = QueuedDataStore(50000)

        from serl_launcher.utils.task_token_utils import (
            collect_task_maps_from_demo_paths, resolve_task_id,
        )
        existing_task_map = {}
        if FLAGS.demo_path:
            existing_task_map = collect_task_maps_from_demo_paths(list(FLAGS.demo_path))
        if FLAGS.checkpoint_path:
            for sub in ("buffer", "demo_buffer"):
                sub_dir = os.path.join(FLAGS.checkpoint_path, sub)
                if os.path.isdir(sub_dir):
                    more = collect_task_maps_from_demo_paths([sub_dir])
                    for tid, tstr in more.items():
                        if tstr not in existing_task_map.values():
                            existing_task_map[max(existing_task_map.keys(), default=-1) + 1] = tstr
        current_task_id, existing_task_map = resolve_task_id(FLAGS.task, existing_task_map)
        print_green(
            f"Task: '{FLAGS.task}' -> task_id={current_task_id}  "
            f"(task_map: {existing_task_map})"
        )

        print_green(f"Starting ACVFRL online actor loop (chunk_size={chunk_size})")
        actor(
            agent,
            data_store,
            intvn_data_store,
            env,
            sampling_rng,
            config=config,
            pipeline=pipeline,
            chunk_manager=chunk_manager,
            task_id=current_task_id,
            task_map=existing_task_map,
        )

    else:
        raise NotImplementedError("Must be either a learner or an actor")


if __name__ == "__main__":
    app.run(main)
