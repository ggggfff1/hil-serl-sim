"""SmolVLA Agent — Flax/JAX agent wrapping VLAFlowMatching.

Provides ``create``, ``update``, and ``sample_actions`` following the same
pattern as ``FlowMatchingAgent`` and ``ACFQLAgent`` in this repo.

Key design decisions:
  - Single ``JaxRLTrainState`` holding all parameters (VLM + expert + heads).
  - VLM parameters are optionally frozen via ``optax.set_to_zero()`` so their
    gradients are zeroed out — no wasted memory for separate optimizer states.
  - Flow matching uses Beta(1.5, 1.0) time sampling (matching SmolVLA paper).
  - Euler ODE inference with KV cache (prefix computed once).
"""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Iterable, Optional, Tuple

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core import FrozenDict
from flax.traverse_util import flatten_dict, unflatten_dict
from transformers import AutoTokenizer

from serl_launcher.common.common import JaxRLTrainState, ModuleDict, nonpytree_field
from serl_launcher.common.typing import Batch, PRNGKey
from serl_launcher.networks.smolvlm_flax import (
    SmolVLMConfig,
    TextConfig,
    VisionConfig,
)
from serl_launcher.networks.smolvla_flow_matching import (
    VLAFlowMatching,
    VLAFlowMatchingConfig,
)
from serl_launcher.utils.task_token_utils import inject_language_tokens


_TOKENIZER_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Helper: Beta distribution sampling in JAX
# ---------------------------------------------------------------------------

def _sample_beta(rng: jnp.ndarray, a: float, b: float,
                 shape: tuple) -> jnp.ndarray:
    """Sample from Beta(a, b) using the Gamma trick.

    Beta(a, b) = Gamma(a) / (Gamma(a) + Gamma(b)).
    """
    rng1, rng2 = jax.random.split(rng)
    x = jax.random.gamma(rng1, a, shape=shape)
    y = jax.random.gamma(rng2, b, shape=shape)
    return x / (x + y)


def _get_tokenizer(tokenizer_name: str):
    tokenizer = _TOKENIZER_CACHE.get(tokenizer_name)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        _TOKENIZER_CACHE[tokenizer_name] = tokenizer
    return tokenizer


def _ensure_task_trailing_newline(task: str | list[str] | tuple[str, ...]):
    if isinstance(task, str):
        return task if task.endswith("\n") else f"{task}\n"
    if isinstance(task, (list, tuple)) and all(isinstance(t, str) for t in task):
        return [t if t.endswith("\n") else f"{t}\n" for t in task]
    raise TypeError(
        "`task` must be a string or a list/tuple of strings when language tokens are not provided."
    )


def _tokenize_task_batch(
    task: str | list[str] | tuple[str, ...],
    *,
    tokenizer_name: str,
    max_length: int,
    padding: str,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    tokenizer = _get_tokenizer(tokenizer_name)
    tasks = _ensure_task_trailing_newline(task)
    task_batch = [tasks] if isinstance(tasks, str) else list(tasks)

    old_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    try:
        encoded = tokenizer(
            task_batch,
            padding=padding,
            max_length=max_length,
            truncation=False,
            return_tensors="np",
        )
    finally:
        tokenizer.padding_side = old_padding_side

    input_ids = jnp.asarray(encoded["input_ids"], dtype=jnp.int32)
    attention_mask = jnp.asarray(encoded["attention_mask"].astype(np.bool_))
    return input_ids, attention_mask


def _normalize_image_to_smolvla_range(image: Any) -> jnp.ndarray:
    image_np = np.asarray(image)
    img_min = float(np.min(image_np))
    img_max = float(np.max(image_np))
    eps = 1e-6

    if -1.0 - eps <= img_min and img_max <= 1.0 + eps and img_min < -eps:
        return jnp.asarray(image, dtype=jnp.float32)
    if 0.0 - eps <= img_min and img_max <= 1.0 + eps:
        return jnp.asarray(image, dtype=jnp.float32) * 2.0 - 1.0

    raise ValueError(
        f"SmolVLA expects images in [0, 1] (will be normalized to [-1, 1]) "
        f"or already in [-1, 1]. Got range [{img_min:.4f}, {img_max:.4f}]."
    )


def _prepare_images(images: Any) -> list[jnp.ndarray]:
    image_list = list(images) if isinstance(images, (list, tuple)) else [images]
    return [_normalize_image_to_smolvla_range(image) for image in image_list]


def _prepare_language_inputs(
    *,
    lang_tokens: Optional[jnp.ndarray],
    lang_masks: Optional[jnp.ndarray],
    task: Optional[str | list[str] | tuple[str, ...]],
    tokenizer_name: Optional[str],
    tokenizer_max_length: int,
    pad_language_to: str,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    if lang_tokens is not None or lang_masks is not None:
        if lang_tokens is None or lang_masks is None:
            raise ValueError("`lang_tokens` and `lang_masks` must be provided together.")
        return (
            jnp.asarray(lang_tokens, dtype=jnp.int32),
            jnp.asarray(lang_masks, dtype=jnp.bool_),
        )

    if task is None:
        raise ValueError(
            "Provide either (`lang_tokens`, `lang_masks`) or raw `task` strings for SmolVLA."
        )
    if not tokenizer_name:
        raise ValueError(
            "Tokenizing raw `task` requires `tokenizer_name` to be set in `SmolVLAAgent.create()`."
        )
    return _tokenize_task_batch(
        task,
        tokenizer_name=tokenizer_name,
        max_length=tokenizer_max_length,
        padding=pad_language_to,
    )


def _summarize_keys(keys: list[str], *, limit: int = 8) -> str:
    shown = keys[:limit]
    suffix = "" if len(keys) <= limit else f" ... (+{len(keys) - limit} more)"
    return ", ".join(shown) + suffix


def _prepare_training_batch(
    batch: Batch,
    config: dict,
    *,
    task_token_map: Optional[dict] = None,
) -> Batch:
    processed = dict(batch)
    processed["images"] = _prepare_images(processed["images"])

    if (
        task_token_map is not None
        and "lang_tokens" not in processed
        and "task_id" in processed
    ):
        inject_language_tokens(processed, task_token_map)

    processed["lang_tokens"], processed["lang_masks"] = _prepare_language_inputs(
        lang_tokens=processed.get("lang_tokens"),
        lang_masks=processed.get("lang_masks"),
        task=processed.get("task"),
        tokenizer_name=config.get("tokenizer_name"),
        tokenizer_max_length=config.get("tokenizer_max_length", 48),
        pad_language_to=config.get("pad_language_to", "longest"),
    )
    return processed


def _prepare_inference_inputs(
    *,
    images: Any,
    img_masks: Any,
    lang_tokens: Optional[jnp.ndarray],
    lang_masks: Optional[jnp.ndarray],
    task: Optional[str | list[str] | tuple[str, ...]],
    state: jnp.ndarray,
    config: dict,
):
    processed_images = _prepare_images(images)
    batch_size = state.shape[0]

    if img_masks is None:
        processed_img_masks = [
            jnp.ones((batch_size,), dtype=jnp.bool_) for _ in processed_images
        ]
    elif isinstance(img_masks, (list, tuple)):
        processed_img_masks = [jnp.asarray(mask, dtype=jnp.bool_) for mask in img_masks]
    else:
        processed_img_masks = [jnp.asarray(img_masks, dtype=jnp.bool_)]

    processed_lang_tokens, processed_lang_masks = _prepare_language_inputs(
        lang_tokens=lang_tokens,
        lang_masks=lang_masks,
        task=task,
        tokenizer_name=config.get("tokenizer_name"),
        tokenizer_max_length=config.get("tokenizer_max_length", 48),
        pad_language_to=config.get("pad_language_to", "longest"),
    )
    return processed_images, processed_img_masks, processed_lang_tokens, processed_lang_masks


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class SmolVLAAgent(flax.struct.PyTreeNode):
    """SmolVLA Flow Matching Agent.

    Attributes:
        state: JaxRLTrainState with all model parameters.
        config: non-pytree dict with hyperparameters.
        task_map: ``{task_id: task_str}`` pure text mapping.
            Preserved across checkpoints so that a loaded agent still knows
            which tasks it was trained on.
        task_token_map: ``{task_id: {"lang_tokens": ..., "lang_masks": ...}}``
            pre-tokenized lookup table built at training startup.
    """
    state: JaxRLTrainState
    config: dict = nonpytree_field()
    task_map: Optional[dict] = nonpytree_field()
    task_token_map: Optional[dict] = nonpytree_field()

    # ── Update ─────────────────────────────────────────────────────────────

    def update(self, batch: Batch, pmap_axis: str = None):
        batch = _prepare_training_batch(batch, self.config,
                                        task_token_map=self.task_token_map)
        return self._update_jit(batch, pmap_axis=pmap_axis)

    @partial(jax.jit, static_argnames="pmap_axis")
    def _update_jit(self, batch: Batch, pmap_axis: str = None):
        """One training step with flow matching loss.

        Expected batch keys:
          - ``images``: list of (B, H, W, C) or single (B, H, W, C).
          - ``img_masks``: list of (B,) or single (B,).
          - ``lang_tokens``: (B, L) int32.
          - ``lang_masks``: (B, L) bool.
          - ``state``: (B, state_dim).
          - ``actions`` or ``action_chunks``: (B, chunk_size, action_dim).
          - ``chunk_valid`` (optional): (B, chunk_size) or
            (B, chunk_size, action_dim).
        """
        if "actions" in batch:
            actions = batch["actions"]
        elif "action_chunks" in batch:
            actions = batch["action_chunks"]
        else:
            raise KeyError(
                "SmolVLAAgent.update requires `actions` or `action_chunks` in batch."
            )

        def loss_fn(params, rng):
            rng, noise_key, time_key = jax.random.split(rng, 3)
            B = actions.shape[0]
            cfg = self.config

            noise = jax.random.normal(noise_key, actions.shape)

            time = _sample_beta(
                time_key,
                cfg["beta_concentration1"],
                cfg["beta_concentration0"],
                (B,),
            )
            time = time * (cfg["time_max"] - cfg["time_min"]) + cfg["time_min"]

            images = batch["images"]
            if not isinstance(images, (list, tuple)):
                images = [images]
            img_masks = batch.get("img_masks")
            if img_masks is None:
                img_masks = [jnp.ones((B,), dtype=jnp.bool_)
                             for _ in images]
            elif not isinstance(img_masks, (list, tuple)):
                img_masks = [img_masks]

            losses = self.state.apply_fn(
                {"params": params},
                images,
                img_masks,
                batch["lang_tokens"],
                batch["lang_masks"],
                batch["state"],
                actions,
                noise,
                time,
                deterministic=True,
                name="policy",
            )

            # Align with flow_matching/acfql: use chunk_valid masking.
            if "chunk_valid" in batch:
                mask = batch["chunk_valid"].astype(jnp.float32)
                if mask.ndim == 2:
                    mask = mask[:, :, None]
                losses = losses * mask

            fm_loss = losses.mean()
            return fm_loss, {
                "fm_loss": fm_loss,
                "loss_mean_per_step": losses.mean(axis=(0, 2)),
            }

        new_state, info = self.state.apply_loss_fns(
            loss_fn, pmap_axis=pmap_axis, has_aux=True)
        return self.replace(state=new_state), info

    # ── Image embedding extraction (for RLT) ─────────────────────────────

    def extract_image_embeddings(
        self,
        images,
        img_masks=None,
    ) -> jnp.ndarray:
        """Extract raw image embeddings from the frozen VLM vision encoder.

        Useful for RL Token encoder-decoder training where only the image
        embeddings are needed, without language or state tokens.

        Images should already be in [0, 1] float32 (e.g. from
        ``_prepare_images_from_batch``).  This method normalises them to
        [-1, 1] using pure JAX ops (no numpy value inspection) so that
        it works both inside and outside ``jax.jit``.

        Args:
            images: list of (B, H, W, C) or single (B, H, W, C), float32
                in [0, 1] or [-1, 1].
            img_masks: list of (B,) bool or None (all cameras assumed present).

        Returns:
            (B, N_total, D) float32 image embeddings.
        """
        image_list = list(images) if isinstance(images, (list, tuple)) else [images]
        processed = [img * 2.0 - 1.0 for img in image_list]
        return self.state.apply_fn(
            {"params": self.state.params},
            processed,
            img_masks,
            mode="embed_image",
            name="policy",
        )

    # ── Inference ──────────────────────────────────────────────────────────

    def sample_actions(
        self,
        images,
        img_masks,
        lang_tokens: Optional[jnp.ndarray] = None,
        lang_masks: Optional[jnp.ndarray] = None,
        state: Optional[jnp.ndarray] = None,
        *,
        task: Optional[str | list[str] | tuple[str, ...]] = None,
        task_id: Optional[int] = None,
        seed: Optional[PRNGKey] = None,
        num_inference_steps: Optional[int] = None,
    ) -> jnp.ndarray:
        """Generate action chunks via Euler ODE integration.

        Args:
            images: list of (B, H, W, C) or single array.
            img_masks: list of (B,) bool or single array.
            lang_tokens: (B, L) int32.
            lang_masks: (B, L) bool.
            state: (B, state_dim) float.
            task: raw task string(s) for on-the-fly tokenization.
            task_id: integer task id to look up in task_token_map.
            seed: PRNG key.
            num_inference_steps: override default steps.

        Returns:
            (B, chunk_size, action_dim)
        """
        if state is None:
            raise ValueError("`state` must be provided for SmolVLA inference.")
        if seed is None:
            seed = self.state.rng

        # Resolve task_id → lang_tokens/lang_masks via task_token_map
        if lang_tokens is None and task is None and task_id is not None:
            if self.task_token_map is not None and task_id in self.task_token_map:
                entry = self.task_token_map[task_id]
                lang_tokens = jnp.asarray(entry["lang_tokens"][None], dtype=jnp.int32)
                lang_masks = jnp.asarray(entry["lang_masks"][None], dtype=jnp.bool_)

        images, img_masks, lang_tokens, lang_masks = _prepare_inference_inputs(
            images=images,
            img_masks=img_masks,
            lang_tokens=lang_tokens,
            lang_masks=lang_masks,
            task=task,
            state=state,
            config=self.config,
        )
        return self._sample_actions_jit(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            seed=seed,
            num_inference_steps=num_inference_steps,
        )

    @partial(jax.jit, static_argnames=("num_inference_steps",))
    def _sample_actions_jit(
        self,
        images,
        img_masks,
        lang_tokens: jnp.ndarray,
        lang_masks: jnp.ndarray,
        state: jnp.ndarray,
        *,
        seed: PRNGKey,
        num_inference_steps: Optional[int] = None,
    ) -> jnp.ndarray:
        params = self.state.params
        steps = num_inference_steps or self.config.get("num_inference_steps", 10)

        return self.state.apply_fn(
            {"params": params},
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            mode="sample",
            rng=seed,
            num_steps=steps,
            name="policy",
        )

    # ── Factory ────────────────────────────────────────────────────────────

    @classmethod
    def create(
        cls,
        rng: PRNGKey,
        # Sample inputs for shape inference
        sample_image: jnp.ndarray,
        sample_lang_tokens: jnp.ndarray,
        sample_lang_masks: jnp.ndarray,
        sample_state: jnp.ndarray,
        sample_actions: jnp.ndarray,
        # VLM architecture
        vlm_config: SmolVLMConfig = None,
        # Flow matching config
        chunk_size: int = 50,
        action_dim: int = None,
        num_steps: int = 10,
        use_cache: bool = True,
        # Freezing / fine-tuning control
        train_expert_only: bool = True,
        freeze_vision_encoder: bool = False,
        train_state_proj: bool = True,
        # Optimizer (defaults from SmolVLAConfig)
        learning_rate: float = 1e-4,
        optimizer_betas: tuple = (0.9, 0.95),
        optimizer_eps: float = 1e-8,
        weight_decay: float = 1e-10,
        grad_clip_norm: float = 10.0,
        # Scheduler
        warmup_steps: int = 1_000,
        decay_steps: int = 30_000,
        decay_lr: float = 2.5e-6,
        # Beta time distribution
        beta_concentration1: float = 1.5,
        beta_concentration0: float = 1.0,
        time_min: float = 0.001,
        time_max: float = 1.0,
        # Sinusoidal time embedding
        min_period: float = 4e-3,
        max_period: float = 4.0,
        # Flax params (pre-converted, load_vlm_weights=True)
        pretrained_params: dict = None,
        # Tokenization for raw task strings
        tokenizer_name: Optional[str] = None,
        tokenizer_max_length: int = 48,
        pad_language_to: str = "longest",
        # Task management: pure text mapping and pre-tokenized lookup table
        task_map: Optional[dict] = None,
        task_token_map: Optional[dict] = None,
    ):
        """Create a SmolVLAAgent.

        Args:
            rng: PRNG key.
            sample_image: (B, H, W, C) for shape inference.
            sample_lang_tokens: (B, L) int32 for shape inference.
            sample_lang_masks: (B, L) bool.
            sample_state: (B, state_dim).
            sample_actions: (B, chunk_size, action_dim).
            vlm_config: SmolVLMConfig for the VLM backbone.
            chunk_size: action chunk size.
            action_dim: action dimension (inferred from sample_actions if None).
            num_steps: Euler ODE steps at inference.
            use_cache: use KV cache at inference.
            train_expert_only: when True, freeze text_model & connector.
            freeze_vision_encoder: when True, also freeze vision_model.
            train_state_proj: when True, keep state_proj trainable even if
                train_expert_only is set.
            learning_rate: peak learning rate.
            optimizer_betas: AdamW (beta1, beta2).
            optimizer_eps: AdamW epsilon.
            weight_decay: AdamW weight decay.
            grad_clip_norm: max gradient norm for clipping.
            warmup_steps: linear warmup steps.
            decay_steps: cosine decay steps after warmup.
            decay_lr: minimum learning rate after decay.
            pretrained_params: pre-converted Flax params from convert_smolvlm.
        """
        if vlm_config is None:
            vlm_config = SmolVLMConfig()

        if action_dim is None:
            action_dim = sample_actions.shape[-1]

        fm_config = VLAFlowMatchingConfig(
            vlm_config=vlm_config,
            chunk_size=chunk_size,
            action_dim=action_dim,
            num_steps=num_steps,
            use_cache=use_cache,
            beta_concentration1=beta_concentration1,
            beta_concentration0=beta_concentration0,
            time_min=time_min,
            time_max=time_max,
            min_period=min_period,
            max_period=max_period,
        )

        policy = VLAFlowMatching(fm_config)
        networks = {"policy": policy}
        model_def = ModuleDict(networks)

        # Initialize parameters
        rng, init_rng = jax.random.split(rng)
        B = sample_image.shape[0]
        dummy_noise = jnp.zeros_like(sample_actions)
        dummy_time = jnp.ones((B,), dtype=jnp.float32) * 0.5

        dummy_img_masks = [jnp.ones((B,), dtype=jnp.bool_)]

        params = model_def.init(
            init_rng,
            policy=[
                [sample_image],
                dummy_img_masks,
                sample_lang_tokens,
                sample_lang_masks,
                sample_state,
                sample_actions,
                dummy_noise,
                dummy_time,
            ],
        )["params"]

        # Override with pretrained VLM weights if provided
        if pretrained_params is not None:
            params = _merge_pretrained(params, pretrained_params, strict=True)

        # Build optimizer
        opt_kwargs = dict(
            lr=learning_rate,
            betas=optimizer_betas,
            eps=optimizer_eps,
            wd=weight_decay,
            grad_clip=grad_clip_norm,
            warmup=warmup_steps,
            decay_steps=decay_steps,
            decay_lr=decay_lr,
        )

        if train_expert_only:
            tx = _build_optimizer(
                params,
                train_expert_only=True,
                freeze_vision_encoder=freeze_vision_encoder,
                train_state_proj=train_state_proj,
                **opt_kwargs,
            )
        elif freeze_vision_encoder or not train_state_proj:
            tx = _build_optimizer(
                params,
                train_expert_only=False,
                freeze_vision_encoder=freeze_vision_encoder,
                train_state_proj=train_state_proj,
                **opt_kwargs,
            )
        else:
            schedule = _build_schedule(
                learning_rate, warmup_steps, decay_steps, decay_lr)
            tx = optax.chain(
                optax.clip_by_global_norm(grad_clip_norm),
                optax.adamw(schedule, b1=optimizer_betas[0],
                            b2=optimizer_betas[1], eps=optimizer_eps,
                            weight_decay=weight_decay),
            )

        rng, create_rng = jax.random.split(rng)
        state = JaxRLTrainState.create(
            apply_fn=model_def.apply,
            params=params,
            txs=tx,
            target_params=None,
            rng=create_rng,
        )

        config = dict(
            chunk_size=chunk_size,
            action_dim=action_dim,
            num_inference_steps=num_steps,
            use_cache=use_cache,
            train_expert_only=train_expert_only,
            freeze_vision_encoder=freeze_vision_encoder,
            train_state_proj=train_state_proj,
            beta_concentration1=beta_concentration1,
            beta_concentration0=beta_concentration0,
            time_min=time_min,
            time_max=time_max,
            min_period=min_period,
            max_period=max_period,
            learning_rate=learning_rate,
            tokenizer_name=tokenizer_name,
            tokenizer_max_length=tokenizer_max_length,
            pad_language_to=pad_language_to,
        )

        return cls(
            state=state,
            config=config,
            task_map=task_map,
            task_token_map=task_token_map,
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_schedule(lr: float, warmup: int, decay_steps: int,
                    decay_lr: float = 0.0):
    """Cosine decay with optional linear warmup.

    Matches ``CosineDecayWithWarmupSchedulerConfig`` from lerobot:
      - Linear warmup from 0 → lr over ``warmup`` steps.
      - Cosine decay from lr → decay_lr over ``decay_steps`` steps.
    """
    alpha = decay_lr / lr if lr > 0 else 0.0
    if warmup > 0:
        return optax.join_schedules(
            schedules=[
                optax.linear_schedule(0.0, lr, warmup),
                optax.cosine_decay_schedule(lr, decay_steps, alpha=alpha),
            ],
            boundaries=[warmup],
        )
    return optax.cosine_decay_schedule(lr, decay_steps, alpha=alpha)


def _build_optimizer(
    params,
    *,
    train_expert_only: bool = True,
    freeze_vision_encoder: bool,
    train_state_proj: bool,
    lr: float,
    betas: tuple,
    eps: float,
    wd: float,
    grad_clip: float,
    warmup: int,
    decay_steps: int,
    decay_lr: float,
):
    """AdamW with selective parameter freezing.

    Freezing logic (matches PyTorch SmolVLA ``set_requires_grad``):
      - When ``train_expert_only=True``: the entire VLM (vision_model,
        connector, text_model) is frozen.
      - When ``train_expert_only=False``: only ``freeze_vision_encoder``
        controls whether the vision encoder is frozen.
      - ``state_proj`` is frozen when ``train_state_proj=False``.
      - Expert layers and all action/time projection heads are always trainable.
    """
    schedule = _build_schedule(lr, warmup, decay_steps, decay_lr)

    frozen_prefixes = []
    if train_expert_only:
        frozen_prefixes.extend([
            "modules_policy/vlm_with_expert/connector",
            "modules_policy/vlm_with_expert/text_model",
            "modules_policy/vlm_with_expert/vision_model",
        ])
    elif freeze_vision_encoder:
        frozen_prefixes.append("modules_policy/vlm_with_expert/vision_model")

    state_proj_prefix = "modules_policy/state_proj"

    def label_fn(params):
        flat = flatten_dict(params, sep="/")
        labels = {}
        for k in flat:
            if any(k.startswith(p) for p in frozen_prefixes):
                labels[k] = "frozen"
            elif k.startswith(state_proj_prefix) and not train_state_proj:
                labels[k] = "frozen"
            else:
                labels[k] = "trainable"
        return unflatten_dict(labels, sep="/")

    tx = optax.multi_transform(
        {
            "trainable": optax.chain(
                optax.clip_by_global_norm(grad_clip),
                optax.adamw(schedule, b1=betas[0], b2=betas[1],
                            eps=eps, weight_decay=wd),
            ),
            "frozen": optax.set_to_zero(),
        },
        label_fn,
    )
    return tx


def _merge_pretrained(init_params: dict, pretrained: dict, *, strict: bool = True) -> dict:
    """Merge pre-converted VLM weights into randomly initialized params.

    ``pretrained`` should have the structure produced by
    ``convert_smolvlm.convert_smolvlm_with_expert`` (keys: vision_model,
    connector, text_model, expert).
    """
    flat_init = flatten_dict(init_params, sep="/")
    flat_pre = flatten_dict(pretrained, sep="/")
    loaded_keys = []
    missing_keys = []
    shape_mismatches = []

    for k, v in flat_pre.items():
        target_key = f"modules_policy/vlm_with_expert/{k}"
        if target_key not in flat_init:
            missing_keys.append(target_key)
            continue
        pretrained_value = jnp.asarray(v)
        if flat_init[target_key].shape != pretrained_value.shape:
            shape_mismatches.append(
                f"{target_key}: expected {flat_init[target_key].shape}, got {pretrained_value.shape}"
            )
            continue
        flat_init[target_key] = pretrained_value
        loaded_keys.append(target_key)

    if strict and (missing_keys or shape_mismatches):
        message_parts = [
            "Strict pretrained parameter loading failed.",
            f"Loaded {len(loaded_keys)} / {len(flat_pre)} pretrained tensors.",
        ]
        if missing_keys:
            message_parts.append(
                f"Missing target keys: {_summarize_keys(missing_keys)}"
            )
        if shape_mismatches:
            message_parts.append(
                f"Shape mismatches: {_summarize_keys(shape_mismatches)}"
            )
        raise ValueError(" ".join(message_parts))

    return unflatten_dict(flat_init, sep="/")
