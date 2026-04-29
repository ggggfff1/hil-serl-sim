#!/usr/bin/env python3

import sys
sys.path.insert(0, '../../../')

import time
import jax
import jax.numpy as jnp
from natsort import natsorted
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
import os
import copy
import glob
import pickle as pkl
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from pynput import keyboard

from serl_launcher.agents.continuous.bc import BCAgent
from serl_launcher.agents.continuous.bc_chunk import BCChunkAgent
from serl_launcher.agents.continuous.flow_matching import FlowMatchingAgent
from serl_launcher.utils.timer_utils import Timer

from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from serl_launcher.utils.launcher import (
    make_bc_agent,
    make_bc_chunk_agent,
    make_flow_matching_agent,
    make_trainer_config,
    make_wandb_logger,
)
from serl_launcher.utils.train_utils import load_resnet10_params, load_resnet18_params
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

from experiments.mappings import CONFIG_MAPPING
from data_pipeline import DataPipeline, ActionNormalizer, build_pipeline
from chunk_manager import FIFOChunkManager, RecedingHorizonChunkManager

FLAGS = flags.FLAGS

flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_string("task", "default_task", "Task description string for this session.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.")
flags.DEFINE_string("demo_buffer_path", None, "Path to folder of demo buffers.")
flags.DEFINE_string("checkpoint_path", None, "Path to save checkpoints.")
flags.DEFINE_integer("eval_checkpoint_step", 0, "Step to evaluate the checkpoint.")
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate.")
flags.DEFINE_integer("pretrain_steps", 20_000, "Number of pretraining steps.")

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
    "For receding horizon: replan every N steps."
)
flags.DEFINE_integer(
    "exec_chunk_size", None,
    "Number of actions to actually execute from each chunk. If not set, defaults to chunk_size. Must be <= chunk_size."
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
    "MLP hidden layer widths when fm_velocity_net_type=mlp, e.g. '512,512,512,512'."
)
flags.DEFINE_string(
    "fm_encoder_type", "resnet18-spatial-softmax",
    "Encoder type: 'resnet18-spatial-softmax' (11M params) or 'resnet10-spatial-softmax' (5M, faster)."
)

# Pretrained checkpoint loading
flags.DEFINE_string(
    "pretrain_checkpoint_path", None,
    "Path to a pretrained checkpoint (bc_chunk or flow_matching) to load before HG-DAgger. "
    "If set, skips pretraining and loads this checkpoint directly."
)
flags.DEFINE_boolean(
    "resume_learner", False,
    "Learner only: load the latest Flax checkpoint under --checkpoint_path and continue "
    "training from that step. Use after an interrupted run; ignores --pretrain_checkpoint_path. "
    "Combine with --demo_buffer_path pointing at <run>/demo_buffer to reload periodic dumps."
)

flags.DEFINE_string(
    "action_mode", "absolute",
    "Action space mode: 'absolute' or 'delta'."
)
flags.DEFINE_boolean(
    "debug", False, "Debug mode."
)  # debug mode will disable wandb logging


devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def print_yellow(x):
    return print("\033[93m {}\033[00m".format(x))


def _expand_demo_paths_to_pkls(demo_paths):
    """Each entry may be a ``.pkl`` file or a directory of ``*.pkl`` (like ``train_acvfrl_online`` buffer dirs)."""
    if not demo_paths:
        return []
    resolved = []
    for p in demo_paths:
        p = os.path.abspath(os.path.expanduser(p))
        if os.path.isdir(p):
            resolved.extend(sorted(glob.glob(os.path.join(p, "*.pkl"))))
        else:
            resolved.append(p)
    return resolved


should_reset = False

def on_press(key):
    global should_reset
    if key == keyboard.Key.esc:
        should_reset = True
        print("ESC pressed. Resetting...")

# Start the keyboard listener in a non-blocking way


##############################################################################


def actor(agent, data_store, env, sampling_rng, pipeline=None, chunk_manager=None,
          policy_type="bc", task_id=0, task_map=None):
    """
    This is the actor loop, which runs when "--actor" is set to True.
    Supports standard BC, action chunking, and flow matching policies.
    
    Args:
        agent: BCAgent, BCChunkAgent, or FlowMatchingAgent.
        data_store: Data store for sending transitions to learner.
        env: Gym environment.
        sampling_rng: JAX random key.
        pipeline: Data pipeline for action denormalization.
        chunk_manager: Optional ChunkManager for chunked policies.
        policy_type: Policy type ('bc', 'bc_chunk', 'flow_matching').
    """
    if pipeline is None:
        pipeline = DataPipeline()
    
    use_chunking = policy_type in ("bc_chunk", "flow_matching")
    
    # Additional kwargs for sampling
    sample_kwargs = {"argmax": False}
    if policy_type == "flow_matching":
        sample_kwargs["num_inference_steps"] = FLAGS.fm_inference_steps

    if FLAGS.eval_checkpoint_step:
        global should_reset
        listener = keyboard.Listener(on_press=on_press)
        listener.start()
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
            pipeline.reset_actor_state()
            done = False
            start_time = time.time()
            
            # Reset chunk manager at episode start
            if chunk_manager is not None:
                chunk_manager.reset()
            
            while not done:
                sampling_rng, key = jax.random.split(sampling_rng)
                norm_obs = pipeline.normalize_obs(obs)
                
                if chunk_manager is not None:
                    # Get single action from chunk manager
                    actions = chunk_manager.get_action(
                        agent, jax.device_put(norm_obs), key, **sample_kwargs
                    )
                else:
                    actions = agent.sample_actions(
                        observations=jax.device_put(norm_obs),
                        seed=key,
                        **sample_kwargs,
                    )
                    actions = jax.device_get(actions)
                
                actions = pipeline.denormalize_action(actions, obs=obs)

                next_obs, reward, terminated, truncated, info = env.step(actions)
                done = bool(terminated or truncated)
                obs = next_obs

                if done or should_reset:
                    should_reset = False
                    if reward:
                        dt = time.time() - start_time
                        time_list.append(dt)
                        print(dt)

                    success_counter += reward
                    print(reward)
                    print(f"{success_counter}/{episode + 1}")
                    break

        print(f"success rate: {success_counter / FLAGS.eval_n_trajs}")
        print(f"average time: {np.mean(time_list)}")
        return  # after done eval, return and exit

    start_step = (
        int(os.path.basename(natsorted(glob.glob(os.path.join(FLAGS.checkpoint_path, "demo_buffer/*.pkl")))[-1])[12:-4]) + 1
        if FLAGS.checkpoint_path and os.path.exists(os.path.join(FLAGS.checkpoint_path, "demo_buffer"))
        else 0
    )

    # Load pretrained checkpoint for actor (avoid random weights at startup)
    if FLAGS.pretrain_checkpoint_path:
        print_green(f"Actor: Loading pretrained checkpoint from {FLAGS.pretrain_checkpoint_path}")
        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.pretrain_checkpoint_path),
            agent.state,
        )
        agent = agent.replace(state=ckpt)
        print_green("Actor: Pretrained checkpoint loaded successfully")

    client = TrainerClient(
        "actor_env",
        FLAGS.ip,
        make_trainer_config(),
        data_store,
        wait_for_server=True,
        timeout_ms=3000,
    )

    # Function to update the agent with new params
    # NOTE: callback is invoked from BroadcastClient's background thread.
    # ``_recv_count`` is a mutable container so the nonlocal increment is
    # visible from the main loop without needing a second ``nonlocal``.
    _recv_count = {"n": 0}

    def update_params(params):
        nonlocal agent
        agent = agent.replace(state=agent.state.replace(params=params))
        _recv_count["n"] += 1
        if _recv_count["n"] == 1 or _recv_count["n"] % 5 == 0:
            print_green(
                f"[actor] received {_recv_count['n']} network update(s) from learner"
            )

    client.recv_network_callback(update_params)

    demo_transitions = []

    obs, _ = env.reset()
    pipeline.reset_actor_state()
    done = False
    
    # Reset chunk manager at start
    if chunk_manager is not None:
        chunk_manager.reset()

    # training loop
    timer = Timer()
    running_return = 0.0
    already_intervened = False
    intervention_count = 0
    intervention_steps = 0

    pbar = tqdm.tqdm(range(start_step, config.max_steps), dynamic_ncols=True)
    for step in pbar:
        timer.tick("total")

        with timer.context("sample_actions"):
            sampling_rng, key = jax.random.split(sampling_rng)
            norm_obs = pipeline.normalize_obs(obs)
            
            if chunk_manager is not None:
                # Get single action from chunk manager
                actions = chunk_manager.get_action(
                    agent, jax.device_put(norm_obs), key, **sample_kwargs
                )
            else:
                actions = agent.sample_actions(
                    observations=jax.device_put(norm_obs),
                    seed=key,
                    **sample_kwargs,
                )
                actions = jax.device_get(actions)
            
            actions = pipeline.denormalize_action(actions, obs=obs)

        # Step environment
        with timer.context("step_env"):

            next_obs, reward, terminated, truncated, info = env.step(actions)
            done = bool(terminated or truncated)
            if "left" in info:
                info.pop('left')
            if "right" in info:
                info.pop('right')

            # override the action with the intervention action
            if "intervene_action" in info:
                actions = info.pop("intervene_action")
                intervention_steps += 1
                if not already_intervened:
                    intervention_count += 1
                    # Clear chunk manager queue when intervention starts
                    # to ensure agent re-plans from current observation
                    if chunk_manager is not None:
                        chunk_manager.reset()
                already_intervened = True
            else:
                # Human just released control: drop any chunk queued during the
                # intervention (those pops were discarded at env.step time).
                if already_intervened and chunk_manager is not None:
                    chunk_manager.reset()
                already_intervened = False

            reward = np.asarray(reward, dtype=np.float32)
            running_return += reward
            transition = dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=reward,
                masks=1.0 - float(terminated),
                dones=float(done),
                task_id=task_id,
            )
            if already_intervened:
                data_store.insert(transition)
                demo_transitions.append(copy.deepcopy(transition))

            obs = next_obs
            if done:
                info['episode']['intervention_count'] = intervention_count
                info['episode']['intervention_steps'] = intervention_steps
                stats = {"environment": info}  # send stats to the learner to log
                client.request("send-stats", stats)
                pbar.set_description(f"last return: {running_return}")
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                client.update()
                obs, _ = env.reset()
                pipeline.reset_actor_state()
                # Reset chunk manager at episode boundary
                if chunk_manager is not None:
                    chunk_manager.reset()

        if step > 0 and config.buffer_period > 0 and step % config.buffer_period == 0:
            demo_buffer_path = os.path.join(FLAGS.checkpoint_path, "demo_buffer")
            if not os.path.exists(demo_buffer_path):
                os.makedirs(demo_buffer_path)
            with open(os.path.join(demo_buffer_path, f"transitions_{step}.pkl"), "wb") as f:
                pkl.dump(demo_transitions, f)
                demo_transitions = []
            if task_map:
                from serl_launcher.utils.task_token_utils import save_task_map as _save_tm
                _save_tm(task_map, os.path.join(demo_buffer_path, "task_map.json"))

        timer.tock("total")

        if step % config.log_period == 0:
            stats = {"timer": timer.get_average_times()}
            client.request("send-stats", stats)


##############################################################################


def learner(rng, agent, demo_buffer, wandb_logger=None, pipeline=None, 
             policy_type="bc", chunk_size=1):
    """
    The learner loop, which runs when "--learner" is set to True.
    Supports standard BC, action chunking, and flow matching policies.
    
    Args:
        rng: JAX random key.
        agent: BCAgent, BCChunkAgent, or FlowMatchingAgent.
        demo_buffer: Replay buffer with demo data.
        wandb_logger: W&B logger.
        pipeline: Data pipeline for normalization.
        policy_type: Policy type ('bc', 'bc_chunk', 'flow_matching').
        chunk_size: Action chunk size (used for bc_chunk and flow_matching).
    """
    if pipeline is None:
        pipeline = DataPipeline()
    
    use_chunking = policy_type in ("bc_chunk", "flow_matching")
    log_key = "flow_matching" if policy_type == "flow_matching" else ("bc_chunk" if use_chunking else "bc")
    
    def stats_callback(type: str, payload: dict) -> dict:
        """Callback for when server receives stats request."""
        assert type == "send-stats", f"Invalid request type: {type}"
        if wandb_logger is not None:
            wandb_logger.log(payload, step=step)
        return {}  # not expecting a response

    # Create server
    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    server.register_data_store("actor_env", demo_buffer)
    server.start(threaded=True)

    # send the initial network to the actor
    server.publish_network(agent.state.params)
    print_green("sent initial network to actor")

    # Create appropriate iterator based on policy type
    if use_chunking:
        demo_iterator = demo_buffer.get_chunk_iterator(
            batch_size=config.batch_size,
            chunk_size=chunk_size,
            device=sharding.replicate(),
        )
    else:
        demo_iterator = demo_buffer.get_iterator(
            sample_args={
                "batch_size": config.batch_size,
                "pack_obs_and_next_obs": True,
            },
            device=sharding.replicate(),
        )

    # Pretrain BC policy to get started
    update_step = 0

    if FLAGS.resume_learner:
        if not FLAGS.checkpoint_path:
            raise app.UsageError(
                "--resume_learner requires --checkpoint_path to the run directory"
            )
        run_dir = os.path.abspath(FLAGS.checkpoint_path)
        if not os.path.isdir(run_dir):
            raise app.UsageError(f"--checkpoint_path is not a directory: {run_dir}")
        latest_in_run = checkpoints.latest_checkpoint(run_dir)
        if latest_in_run is None:
            raise app.UsageError(
                f"No Flax checkpoint found under {run_dir}; cannot resume. "
                f"Check that checkpoint_* folders exist."
            )
        try:
            ckpt_step = int(os.path.basename(latest_in_run).split("_")[-1])
        except ValueError as e:
            raise app.UsageError(
                f"Could not parse step from checkpoint dir {latest_in_run!r}"
            ) from e
        print_green(f"Resume: loading {latest_in_run} (learner step {ckpt_step})")
        ckpt = checkpoints.restore_checkpoint(run_dir, agent.state)
        agent = agent.replace(state=ckpt)
        update_step = ckpt_step
        print_green(
            f"Resumed train state; main loop will start at step {update_step + 1}."
        )
    # Check if we should load a pretrained checkpoint from a different path
    elif FLAGS.pretrain_checkpoint_path:
        print_green(f"Loading pretrained checkpoint from: {FLAGS.pretrain_checkpoint_path}")
        
        # Find the latest checkpoint and extract its step number
        latest_ckpt_path = checkpoints.latest_checkpoint(
            os.path.abspath(FLAGS.pretrain_checkpoint_path)
        )
        if latest_ckpt_path is not None:
            # Extract step number from checkpoint path (e.g., "checkpoint_149990" -> 149990)
            ckpt_step = int(os.path.basename(latest_ckpt_path).split("_")[-1])
            print_green(f"Found latest checkpoint at step {ckpt_step}")
        else:
            ckpt_step = 0
            print_yellow("No checkpoint found, starting from step 0")
        
        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.pretrain_checkpoint_path), 
            agent.state,
        )
        agent = agent.replace(state=ckpt)
        update_step = ckpt_step
        print_green(f"Loaded pretrained checkpoint successfully, starting from step {update_step}")
    elif FLAGS.pretrain_steps:
        if os.path.isdir(
            os.path.join(
                FLAGS.checkpoint_path, f"checkpoint_{FLAGS.pretrain_steps}"
            )
        ):
            print_green(
                f"Checkpoint at {FLAGS.pretrain_steps} steps found, restoring checkpoint"
            )
            ckpt = checkpoints.restore_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path), agent.state, step=FLAGS.pretrain_steps
            )
            agent = agent.replace(state=ckpt)
            update_step = FLAGS.pretrain_steps
        else:
            update_step = 0
            print_yellow(
                f"No checkpoint at {FLAGS.pretrain_steps} steps found, starting pretraining from scratch"
            )
            for step in tqdm.tqdm(
                range(FLAGS.pretrain_steps),
                dynamic_ncols=True,
                desc=f"{policy_type}_pretraining",
            ):
                update_step += 1
                batch = next(demo_iterator)
                batch = pipeline.normalize_batch(batch)
                agent, bc_update_info = agent.update(batch)
                if update_step % config.log_period == 0 and wandb_logger:
                    wandb_logger.log({log_key: bc_update_info}, step=update_step)
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path), agent.state, step=update_step, keep=20
            )
            print_green(f"{policy_type} pretraining done and saved checkpoint")

    agent = jax.block_until_ready(agent)
    server.publish_network(agent.state.params)

    # Main HG-DAgger training loop
    timer = Timer()
    start_step = update_step + 1
    for step in tqdm.tqdm(range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"):

        with timer.context("train"):
            batch = next(demo_iterator)
            batch = pipeline.normalize_batch(batch)
            agent, update_info = agent.update(
                batch,
            )
  
        # publish the updated network
        if step > 0 and step % (config.steps_per_update) == 0:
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
    # seed
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, sampling_rng = jax.random.split(rng)

    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'
    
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
    
    if FLAGS.exp_name == 'pick_cube_sim' or FLAGS.exp_name == 'so101_pick_cube_sim':
        if FLAGS.actor:
            env = config.get_environment(
                fake_env=FLAGS.learner,
                save_video=False,
                classifier=True,
            )
        else:
            env = config.get_environment(
                fake_env=FLAGS.learner,
                save_video=False,
                classifier=True,
                render_mode="rgb_array"
            )
    else:
        env = config.get_environment(
            fake_env=FLAGS.learner, 
            save_video=False, 
            classifier=FLAGS.actor
        )
    env = RecordEpisodeStatistics(env)

    # ---- Build data pipeline ----
    action_mode = getattr(config, "action_mode", FLAGS.action_mode)
    pipeline = build_pipeline(env, config, action_mode=action_mode)
    norm_action_space = pipeline.get_action_space(env.action_space)
    norm_obs_space = pipeline.get_obs_space(env.observation_space)

    # ---- Create agent based on policy type ----
    rng, sampling_rng = jax.random.split(rng)
    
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
        agent = make_flow_matching_agent(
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
            if "resnet18" in FLAGS.fm_encoder_type:
                agent = load_resnet18_params(agent, image_keys=config.image_keys)
            elif "resnet10" in FLAGS.fm_encoder_type:
                agent = load_resnet10_params(agent, image_keys=config.image_keys)
    elif policy_type == "bc_chunk":
        agent = make_bc_chunk_agent(
            seed=FLAGS.seed,
            sample_obs=norm_obs_space.sample(),
            sample_action=norm_action_space.sample(),
            chunk_size=chunk_size,
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
        )
    else:  # policy_type == "bc"
        agent = make_bc_agent(
            seed=FLAGS.seed,
            sample_obs=norm_obs_space.sample(),
            sample_action=norm_action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
        )

    # replicate agent across devices
    # need the jnp.array to avoid a bug where device_put doesn't recognize primitives
    agent = jax.device_put(
        jax.tree_util.tree_map(jnp.array, agent), sharding.replicate()
    )
    
    # ---- Create chunk manager for actor (if using chunking) ----
    chunk_manager = None
    if use_chunking:
        if FLAGS.chunk_strategy == "fifo":
            chunk_manager = FIFOChunkManager(chunk_size=chunk_size,exec_chunk_size=FLAGS.exec_chunk_size)
        elif FLAGS.chunk_strategy == "receding":
            chunk_manager = RecedingHorizonChunkManager(
                chunk_size=chunk_size,exec_chunk_size=FLAGS.exec_chunk_size,
                replan_interval=FLAGS.replan_interval,
            )
        else:
            raise ValueError(f"Unknown chunk strategy: {FLAGS.chunk_strategy}")

    if FLAGS.learner:
        sampling_rng = jax.device_put(sampling_rng, device=sharding.replicate())
        
        # Wandb description includes policy type info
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
        demo_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=50000,
            image_keys=config.image_keys,
        )

        assert FLAGS.demo_path is not None or FLAGS.demo_buffer_path is not None

        from serl_launcher.data.data_store import populate_data_store as _populate
        from serl_launcher.utils.task_token_utils import (
            collect_task_maps_from_demo_paths, resolve_task_id,
        )

        all_demo_sources = list(FLAGS.demo_path or [])
        if FLAGS.demo_buffer_path:
            all_demo_sources.append(FLAGS.demo_buffer_path)
        learner_task_map = collect_task_maps_from_demo_paths(all_demo_sources)
        if FLAGS.task:
            _, learner_task_map = resolve_task_id(FLAGS.task, learner_task_map)
        if learner_task_map:
            print_green(f"Learner task_map: {learner_task_map}")

        if FLAGS.demo_buffer_path:
            buffer_files = sorted(glob.glob(os.path.join(FLAGS.demo_buffer_path, "*.pkl")))
            if buffer_files:
                _populate(demo_buffer, buffer_files, default_task_id=0)
                print_green(
                    f"Loaded previous demo buffer data. Demo buffer size: {len(demo_buffer)}"
                )
        if FLAGS.demo_path:
            demo_pkls = _expand_demo_paths_to_pkls(list(FLAGS.demo_path))
            if not demo_pkls:
                print_yellow(
                    f"No .pkl files under --demo_path entries: {list(FLAGS.demo_path)}"
                )
            else:
                _populate(demo_buffer, demo_pkls, default_task_id=0)
        print(f"demo buffer size: {len(demo_buffer)}")
        
        # learner loop
        print_green(f"starting learner loop ({policy_type})")
        learner(
            sampling_rng,
            agent,
            demo_buffer=demo_buffer,
            wandb_logger=wandb_logger,
            pipeline=pipeline,
            policy_type=policy_type,
            chunk_size=chunk_size,
        )

    elif FLAGS.actor:
        sampling_rng = jax.device_put(sampling_rng, sharding.replicate())
        data_store = QueuedDataStore(50000)  # the queue size on the actor

        from serl_launcher.utils.task_token_utils import (
            collect_task_maps_from_demo_paths, resolve_task_id, save_task_map,
        )
        existing_task_map = {}
        all_demo_sources = list(FLAGS.demo_path or [])
        if FLAGS.demo_buffer_path:
            all_demo_sources.append(FLAGS.demo_buffer_path)
        if all_demo_sources:
            existing_task_map = collect_task_maps_from_demo_paths(all_demo_sources)
        current_task_id, existing_task_map = resolve_task_id(FLAGS.task, existing_task_map)
        print_green(
            f"Task: '{FLAGS.task}' → task_id={current_task_id}  "
            f"(task_map: {existing_task_map})"
        )

        print_green(f"starting actor loop ({policy_type}" + (f", chunk_size={chunk_size})" if use_chunking else ")"))
        actor(
            agent, 
            data_store,
            env, 
            sampling_rng,
            pipeline=pipeline,
            chunk_manager=chunk_manager,
            policy_type=policy_type,
            task_id=current_task_id,
            task_map=existing_task_map,
        )

    else:
        raise NotImplementedError("Must be either a learner or an actor")


if __name__ == "__main__":
    app.run(main)
