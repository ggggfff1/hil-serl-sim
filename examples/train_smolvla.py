#!/usr/bin/env python3

import sys
sys.path.insert(0, "../../../")

import glob
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import time
from collections import OrderedDict, deque

import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics

from serl_launcher.agents.continuous.smolvla import SmolVLAAgent
from serl_launcher.data.data_store import (
    MemoryEfficientReplayBufferDataStore,
    populate_data_store,
)
from serl_launcher.networks.smolvlm_flax import (
    SmolVLMConfig,
    TextConfig,
    VisionConfig,
)
from serl_launcher.utils.convert_smolvlm import load_params as load_smolvlm_params
from serl_launcher.utils.demo_utils import load_demo_dataset
from serl_launcher.utils.launcher import make_wandb_logger
from serl_launcher.utils.task_token_utils import (
    load_task_map,
    merge_task_maps,
    tokenize_task_map,
)

from experiments.config import DefaultTrainingConfig
from experiments.mappings import CONFIG_MAPPING
from data_pipeline import ActionNormalizer, DataPipeline

FLAGS = flags.FLAGS

flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_string("checkpoint_path", None, "Directory used to save or load checkpoints.")
flags.DEFINE_string(
    "demo_path",
    None,
    "Demo source. Can be a dataset dir, a .pkl file, or a parent directory containing multiple datasets.",
)
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate.")
flags.DEFINE_integer("train_steps", 20_000, "Number of SmolVLA update steps.")
flags.DEFINE_bool("save_video", False, "Save video during evaluation.")
flags.DEFINE_bool("debug", False, "Debug mode. Disables wandb logging.")
flags.DEFINE_integer(
    "batch_size",
    16,
    "If > 0, override experiment config.batch_size at runtime.",
)

flags.DEFINE_integer("chunk_size", 16, "Action chunk size used by SmolVLA.")
flags.DEFINE_string(
    "chunk_strategy",
    "fifo",
    "Chunk execution strategy during evaluation: 'fifo' or 'receding'.",
)
flags.DEFINE_integer(
    "replan_interval",
    1,
    "For receding horizon evaluation: replan every N steps.",
)
flags.DEFINE_integer(
    "exec_chunk_size",
    None,
    "How many actions to execute from each predicted chunk. Defaults to chunk_size.",
)

flags.DEFINE_string(
    "eval_task",
    None,
    "Optional raw task string used during evaluation. If unset, uses eval_task_id or the sole task in the dataset.",
)
flags.DEFINE_integer(
    "eval_task_id",
    None,
    "Optional task_id used during evaluation when training on multi-task data.",
)
flags.DEFINE_string(
    "default_task",
    None,
    "Fallback task string when a dataset is missing task_map.json and metadata.task.",
)

flags.DEFINE_string(
    "smolvla_variant",
    "256m",
    "Backbone size: '256m' or '500m'.",
)
flags.DEFINE_integer(
    "smolvla_image_size",
    0,
    "Input image size for SmolVLA. 0 means use the dataset image size.",
)
flags.DEFINE_integer(
    "smolvla_num_vlm_layers",
    16,
    "Number of VLM layers used by the SmolVLA backbone.",
)
flags.DEFINE_integer(
    "smolvla_num_expert_layers",
    -1,
    "Number of expert layers. -1 means follow the default SmolVLA setting.",
)
flags.DEFINE_float(
    "smolvla_expert_width_multiplier",
    0.75,
    "Width multiplier for expert FFN blocks.",
)
flags.DEFINE_string(
    "smolvla_attention_mode",
    "cross_attn",
    "Expert attention mode, e.g. 'cross_attn'.",
)
flags.DEFINE_integer(
    "smolvla_self_attn_every_n_layers",
    2,
    "Insert self attention into the expert every N layers.",
)
flags.DEFINE_bool(
    "smolvla_use_cache",
    True,
    "Use KV cache for SmolVLA inference.",
)
flags.DEFINE_integer(
    "smolvla_num_inference_steps",
    10,
    "Euler ODE steps used during SmolVLA inference.",
)

flags.DEFINE_string(
    "smolvla_pretrained_path",
    None,
    "Optional path to converted SmolVLM flax params (.pkl).",
)
flags.DEFINE_bool(
    "smolvla_train_expert_only",
    False,
    "Freeze VLM and only train the expert/action heads.",
)
flags.DEFINE_bool(
    "smolvla_freeze_vision_encoder",
    False,
    "Freeze the vision encoder. Useful when not fully fine-tuning the VLM.",
)
flags.DEFINE_bool(
    "smolvla_train_state_proj",
    True,
    "Whether the state projection MLP remains trainable.",
)

flags.DEFINE_string(
    "smolvla_tokenizer_name",
    "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
    "Tokenizer used to tokenize task strings.",
)
flags.DEFINE_integer(
    "smolvla_tokenizer_max_length",
    48,
    "Maximum token length for task strings.",
)

flags.DEFINE_float("smolvla_learning_rate", 1e-4, "Peak learning rate.")
flags.DEFINE_float("smolvla_weight_decay", 1e-10, "AdamW weight decay.")
flags.DEFINE_float("smolvla_grad_clip_norm", 10.0, "Gradient clipping norm.")
flags.DEFINE_float("smolvla_decay_lr", 2.5e-6, "Final cosine decay learning rate.")
flags.DEFINE_integer("smolvla_warmup_steps", 1_000, "Linear warmup steps.")
flags.DEFINE_integer("smolvla_decay_steps", 30_000, "Cosine decay steps.")
flags.DEFINE_float("smolvla_beta_concentration1", 1.5, "Beta distribution concentration1.")
flags.DEFINE_float("smolvla_beta_concentration0", 1.0, "Beta distribution concentration0.")
flags.DEFINE_float("smolvla_time_min", 0.001, "Minimum FM time.")
flags.DEFINE_float("smolvla_time_max", 1.0, "Maximum FM time.")
flags.DEFINE_float("smolvla_min_period", 4e-3, "Minimum sinusoidal period.")
flags.DEFINE_float("smolvla_max_period", 4.0, "Maximum sinusoidal period.")


devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices) if devices else None


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def print_yellow(x):
    return print("\033[93m {}\033[00m".format(x))


def _discover_demo_files(demo_path: str) -> list[str]:
    if os.path.isfile(demo_path):
        if not demo_path.endswith(".pkl"):
            raise ValueError(f"Expected a .pkl file, got: {demo_path}")
        return [os.path.abspath(demo_path)]

    if not os.path.isdir(demo_path):
        raise ValueError(f"Demo path does not exist: {demo_path}")

    direct_pkls = sorted(glob.glob(os.path.join(demo_path, "*.pkl")))
    if direct_pkls:
        return [os.path.abspath(p) for p in direct_pkls]

    discovered = []
    for root, _, files in os.walk(demo_path):
        pkl_files = sorted(f for f in files if f.endswith(".pkl"))
        if not pkl_files:
            continue
        if "transitions.pkl" in pkl_files:
            discovered.append(os.path.abspath(os.path.join(root, "transitions.pkl")))
        elif len(pkl_files) == 1:
            discovered.append(os.path.abspath(os.path.join(root, pkl_files[0])))

    if not discovered:
        raise ValueError(f"No .pkl files found under {demo_path}")
    return sorted(set(discovered))


def _load_task_map_for_demo(demo_file: str) -> dict[int, str]:
    demo_dir = os.path.dirname(demo_file)
    task_map_path = os.path.join(demo_dir, "task_map.json")
    if os.path.isfile(task_map_path):
        return load_task_map(task_map_path)

    ds = load_demo_dataset(demo_file)
    task = ds.get("metadata", {}).get("task")
    if task:
        return {0: task}

    if FLAGS.default_task:
        return {0: FLAGS.default_task}

    raise ValueError(
        f"Could not determine task string for dataset {demo_file}. "
        "Please add task_map.json or pass --default_task."
    )


def _build_merged_task_map(demo_files: list[str]) -> tuple[dict[int, str], dict[str, dict[int, int]]]:
    dir_to_task_map = OrderedDict()
    for demo_file in demo_files:
        demo_dir = os.path.dirname(demo_file)
        if demo_dir not in dir_to_task_map:
            dir_to_task_map[demo_dir] = _load_task_map_for_demo(demo_file)

    merged_task_map, remap_list = merge_task_maps(list(dir_to_task_map.values()))
    remap_by_dir = {
        demo_dir: remap
        for demo_dir, remap in zip(dir_to_task_map.keys(), remap_list)
    }
    return merged_task_map, remap_by_dir


def _image_to_float01(image):
    image = jnp.asarray(image)
    if jnp.issubdtype(image.dtype, jnp.integer):
        return image.astype(jnp.float32) / 255.0
    image = image.astype(jnp.float32)
    if float(jnp.max(image)) > 1.0:
        return image / 255.0
    return image


def _resize_image_batch(image, target_size: int):
    if target_size <= 0:
        return image
    if tuple(image.shape[-3:-1]) == (target_size, target_size):
        return image
    return jax.image.resize(
        image,
        (*image.shape[:-3], target_size, target_size, image.shape[-1]),
        method="bilinear",
        antialias=True,
    )


def _prepare_smolvla_prefix_inputs(obs_dict, image_keys, image_size: int):
    state = jnp.asarray(obs_dict["state"], dtype=jnp.float32)
    if state.ndim == 1:
        state = state[None, :]
    elif state.ndim == 3 and state.shape[1] == 1:
        state = state[:, 0]

    images = []
    img_masks = []
    for key in image_keys:
        image = obs_dict[key]
        image = jnp.asarray(image)
        if image.ndim == 3:
            image = image[None, ...]
        elif image.ndim == 5 and image.shape[1] == 1:
            image = image[:, 0]
        image = _resize_image_batch(_image_to_float01(image), image_size)
        images.append(image)
        img_masks.append(jnp.ones((image.shape[0],), dtype=jnp.bool_))
    return images, img_masks, state


def _prepare_smolvla_batch(batch, image_keys, image_size: int):
    images, img_masks, state = _prepare_smolvla_prefix_inputs(
        batch["observations"], image_keys, image_size
    )
    prepared = {
        "images": images,
        "img_masks": img_masks,
        "state": state,
        "action_chunks": jnp.asarray(batch["action_chunks"], dtype=jnp.float32),
    }
    if "chunk_valid" in batch:
        prepared["chunk_valid"] = jnp.asarray(batch["chunk_valid"], dtype=jnp.float32)
    if "task_id" in batch:
        prepared["task_id"] = jnp.asarray(batch["task_id"], dtype=jnp.int32)
    return prepared


def _get_smolvlm_text_config():
    if FLAGS.smolvla_variant == "500m":
        return TextConfig(
            hidden_size=960,
            num_attention_heads=15,
            num_key_value_heads=5,
            head_dim=64,
            num_hidden_layers=28,
            intermediate_size=2560,
        )
    if FLAGS.smolvla_variant != "256m":
        raise ValueError(f"Unsupported smolvla_variant: {FLAGS.smolvla_variant}")
    return TextConfig()


def _build_vlm_config(image_size: int) -> SmolVLMConfig:
    return SmolVLMConfig(
        vision_config=VisionConfig(image_size=image_size),
        text_config=_get_smolvlm_text_config(),
        num_vlm_layers=FLAGS.smolvla_num_vlm_layers,
        num_expert_layers=FLAGS.smolvla_num_expert_layers,
        expert_width_multiplier=FLAGS.smolvla_expert_width_multiplier,
        attention_mode=FLAGS.smolvla_attention_mode,
        self_attn_every_n_layers=FLAGS.smolvla_self_attn_every_n_layers,
    )


def _select_eval_task_kwargs(task_map: dict[int, str]) -> dict:
    if FLAGS.eval_task is not None:
        return {"task": FLAGS.eval_task}
    if FLAGS.eval_task_id is not None:
        return {"task_id": FLAGS.eval_task_id}
    if len(task_map) == 1:
        return {"task_id": next(iter(task_map.keys()))}
    raise ValueError(
        "Evaluation on multi-task SmolVLA requires --eval_task or --eval_task_id."
    )


def eval_smolvla(
    env,
    agent,
    sampling_rng,
    pipeline,
    image_keys,
    image_size: int,
    task_kwargs: dict,
):
    success_counter = 0
    success_times = []
    exec_chunk_size = FLAGS.exec_chunk_size or FLAGS.chunk_size

    for episode in range(FLAGS.eval_n_trajs):
        obs, _ = env.reset()
        done = False
        step_count = 0
        episode_start = time.time()
        queued_actions = deque()
        steps_since_replan = 0

        while not done:
            need_replan = False
            if FLAGS.chunk_strategy == "fifo":
                need_replan = len(queued_actions) == 0
            elif FLAGS.chunk_strategy == "receding":
                need_replan = len(queued_actions) == 0 or steps_since_replan >= FLAGS.replan_interval
            else:
                raise ValueError(f"Unknown chunk_strategy: {FLAGS.chunk_strategy}")

            if need_replan:
                queued_actions.clear()
                steps_since_replan = 0
                images, img_masks, state = _prepare_smolvla_prefix_inputs(
                    obs, image_keys, image_size
                )
                sampling_rng, key = jax.random.split(sampling_rng)
                action_chunk = agent.sample_actions(
                    images=images,
                    img_masks=img_masks,
                    state=state,
                    seed=key,
                    num_inference_steps=FLAGS.smolvla_num_inference_steps,
                    **task_kwargs,
                )
                action_chunk = np.asarray(jax.device_get(action_chunk))
                if action_chunk.ndim == 3:
                    action_chunk = action_chunk[0]
                for action in action_chunk[:exec_chunk_size]:
                    queued_actions.append(action)

            action = queued_actions.popleft()
            steps_since_replan += 1
            action_denorm = pipeline.denormalize_action(action)
            obs, reward, done, truncated, info = env.step(action_denorm)
            step_count += 1

            if done:
                if reward:
                    dt = time.time() - episode_start
                    success_times.append(dt)
                    print(f"Episode {episode}: time={dt:.2f}s, steps={step_count}")
                success_counter += reward
                print(f"Reward: {reward}, Success: {success_counter}/{episode + 1}")

    print("\n=== Evaluation Summary ===")
    print(f"Success rate: {success_counter / FLAGS.eval_n_trajs:.2%}")
    if success_times:
        print(f"Average time (success): {np.mean(success_times):.2f}s")


def train_smolvla(
    agent,
    replay_buffer,
    config: DefaultTrainingConfig,
    image_keys,
    image_size: int,
    pipeline,
    wandb_logger=None,
):
    iterator = replay_buffer.get_chunk_iterator(
        batch_size=config.batch_size,
        chunk_size=FLAGS.chunk_size,
        device=sharding.replicate(),
    )

    checkpoint_period = getattr(config, "checkpoint_period", 5000)
    checkpoint_dir = os.path.abspath(FLAGS.checkpoint_path)

    for step in tqdm.tqdm(
        range(FLAGS.train_steps),
        dynamic_ncols=True,
        desc="smolvla_pretraining",
    ):
        batch = next(iterator)
        batch = pipeline.normalize_batch(batch)
        smolvla_batch = _prepare_smolvla_batch(batch, image_keys, image_size)
        agent, update_info = agent.update(smolvla_batch)

        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log({"smolvla": update_info}, step=step)

        should_save = ((step + 1) % checkpoint_period == 0) or (step == FLAGS.train_steps - 1)
        if should_save:
            checkpoints.save_checkpoint(
                checkpoint_dir,
                agent.state,
                step=step + 1,
                keep=5,
            )

    print_green("SmolVLA pretraining done and checkpoints saved.")
    return agent


def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    assert num_devices > 0, "No JAX devices found."

    config: DefaultTrainingConfig = CONFIG_MAPPING[FLAGS.exp_name]()
    if FLAGS.batch_size and FLAGS.batch_size > 0:
        config.batch_size = int(FLAGS.batch_size)
        print_green(f"Overriding batch_size -> {config.batch_size}")
    assert config.batch_size % num_devices == 0, (
        f"batch_size ({config.batch_size}) must be divisible by num_devices ({num_devices})."
    )

    eval_mode = FLAGS.eval_n_trajs > 0
    if not eval_mode:
        assert FLAGS.checkpoint_path, "--checkpoint_path is required for training."
    else:
        assert FLAGS.checkpoint_path, "--checkpoint_path is required for evaluation."

    if FLAGS.chunk_size < 1:
        raise ValueError("--chunk_size must be >= 1 for SmolVLA.")
    if FLAGS.exec_chunk_size is not None and FLAGS.exec_chunk_size > FLAGS.chunk_size:
        raise ValueError("--exec_chunk_size must be <= --chunk_size.")

    if FLAGS.exp_name in ("pick_cube_sim", "so101_pick_cube_sim"):
        env = config.get_environment(
            fake_env=not eval_mode,
            save_video=FLAGS.save_video,
            classifier=True,
            render_mode=None if eval_mode else "rgb_array",
        )
    else:
        env = config.get_environment(
            fake_env=not eval_mode,
            save_video=FLAGS.save_video,
            classifier=True,
        )
    env = RecordEpisodeStatistics(env)

    if hasattr(config, "get_data_pipeline"):
        pipeline = config.get_data_pipeline(env)
    else:
        pipeline = DataPipeline()
        al, ah = env.action_space.low, env.action_space.high
        if not (np.allclose(al, -1.0) and np.allclose(ah, 1.0)):
            pipeline.add(ActionNormalizer(env.action_space))
            print_green(
                f"Auto-added ActionNormalizer: [{al.min():.2f}..{ah.max():.2f}] -> [-1, 1]"
            )

    norm_obs_space = pipeline.get_obs_space(env.observation_space)
    norm_action_space = pipeline.get_action_space(env.action_space)

    demo_root = FLAGS.demo_path or os.path.join(os.getcwd(), "demo_data")
    demo_files = _discover_demo_files(demo_root)
    merged_task_map, remap_by_dir = _build_merged_task_map(demo_files)
    task_token_map = tokenize_task_map(
        merged_task_map,
        tokenizer_name=FLAGS.smolvla_tokenizer_name,
        max_length=FLAGS.smolvla_tokenizer_max_length,
    )

    sample_obs = norm_obs_space.sample()
    sample_image_size = int(sample_obs[config.image_keys[0]].shape[-2])
    image_size = FLAGS.smolvla_image_size or sample_image_size
    sample_images, _, sample_state = _prepare_smolvla_prefix_inputs(
        sample_obs, config.image_keys, image_size
    )

    first_task_id = next(iter(task_token_map.keys()))
    sample_lang_tokens = jnp.asarray(
        task_token_map[first_task_id]["lang_tokens"][None], dtype=jnp.int32
    )
    sample_lang_masks = jnp.asarray(
        task_token_map[first_task_id]["lang_masks"][None], dtype=jnp.bool_
    )
    sample_actions = jnp.zeros(
        (1, FLAGS.chunk_size, norm_action_space.shape[-1]),
        dtype=jnp.float32,
    )

    pretrained_params = None
    if FLAGS.smolvla_pretrained_path:
        print_green(f"Loading pretrained SmolVLA params from {FLAGS.smolvla_pretrained_path}")
        pretrained_params = load_smolvlm_params(FLAGS.smolvla_pretrained_path)

    agent = SmolVLAAgent.create(
        rng=jax.random.PRNGKey(FLAGS.seed),
        sample_image=sample_images[0],
        sample_lang_tokens=sample_lang_tokens,
        sample_lang_masks=sample_lang_masks,
        sample_state=sample_state[:1],
        sample_actions=sample_actions,
        vlm_config=_build_vlm_config(image_size),
        chunk_size=FLAGS.chunk_size,
        action_dim=norm_action_space.shape[-1],
        num_steps=FLAGS.smolvla_num_inference_steps,
        use_cache=FLAGS.smolvla_use_cache,
        train_expert_only=FLAGS.smolvla_train_expert_only,
        freeze_vision_encoder=FLAGS.smolvla_freeze_vision_encoder,
        train_state_proj=FLAGS.smolvla_train_state_proj,
        learning_rate=FLAGS.smolvla_learning_rate,
        weight_decay=FLAGS.smolvla_weight_decay,
        grad_clip_norm=FLAGS.smolvla_grad_clip_norm,
        warmup_steps=FLAGS.smolvla_warmup_steps,
        decay_steps=FLAGS.smolvla_decay_steps,
        decay_lr=FLAGS.smolvla_decay_lr,
        beta_concentration1=FLAGS.smolvla_beta_concentration1,
        beta_concentration0=FLAGS.smolvla_beta_concentration0,
        time_min=FLAGS.smolvla_time_min,
        time_max=FLAGS.smolvla_time_max,
        min_period=FLAGS.smolvla_min_period,
        max_period=FLAGS.smolvla_max_period,
        pretrained_params=pretrained_params,
        tokenizer_name=FLAGS.smolvla_tokenizer_name,
        tokenizer_max_length=FLAGS.smolvla_tokenizer_max_length,
        task_map=merged_task_map,
        task_token_map=task_token_map,
    )
    agent = jax.device_put(
        jax.tree_util.tree_map(jnp.array, agent), sharding.replicate()
    )

    if not eval_mode:
        replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_task_id=True,
        )

        for demo_file in demo_files:
            demo_dir = os.path.dirname(demo_file)
            populate_data_store(
                replay_buffer,
                demo_file,
                task_id_remap=remap_by_dir[demo_dir],
                default_task_id=0,
            )
        print_green(f"Loaded {len(replay_buffer)} transitions from {len(demo_files)} demo file(s).")
        print_green(f"Merged task map: {merged_task_map}")

        wandb_logger = make_wandb_logger(
            project="hil-serl",
            description=f"{FLAGS.exp_name}_smolvla_c{FLAGS.chunk_size}",
            debug=FLAGS.debug,
        )

        print_green("Starting SmolVLA learner loop")
        train_smolvla(
            agent=agent,
            replay_buffer=replay_buffer,
            config=config,
            image_keys=config.image_keys,
            image_size=image_size,
            pipeline=pipeline,
            wandb_logger=wandb_logger,
        )
    else:
        restored_state = checkpoints.restore_checkpoint(
            FLAGS.checkpoint_path,
            agent.state,
        )
        agent = agent.replace(state=restored_state)
        task_kwargs = _select_eval_task_kwargs(merged_task_map)
        print_green(
            f"Starting SmolVLA evaluation (chunk_size={FLAGS.chunk_size}, strategy={FLAGS.chunk_strategy})"
        )
        eval_smolvla(
            env=env,
            agent=agent,
            sampling_rng=jax.device_put(jax.random.PRNGKey(FLAGS.seed), sharding.replicate()),
            pipeline=pipeline,
            image_keys=config.image_keys,
            image_size=image_size,
            task_kwargs=task_kwargs,
        )


if __name__ == "__main__":
    app.run(main)
