"""VLAFlowMatching — Flax/JAX reimplementation of the SmolVLA flow-matching
policy from ``lerobot.policies.smolvla.modeling_smolvla``.

Architecture
~~~~~~~~~~~~
    ┌──────────────────────────────┐
    │                 actions      │
    │                    ▲         │
    │ ┌─────────┐      ┌─│────┐   │
    │ │         │────► │      │   │
    │ │         │ kv   │      │   │
    │ │         │────► │Action│   │
    │ │   VLM   │cache │Expert│   │
    │ │         │────► │      │   │
    │ │         │      │      │   │
    │ └▲──▲───▲─┘      └───▲──┘   │
    │  │  │   │            │      │
    │  │  │   │          noise    │
    │  │  │ state                 │
    │  │ language tokens          │
    │  image(s)                   │
    └──────────────────────────────┘

Training (Conditional Flow Matching):
    x_t = t * noise + (1 - t) * actions
    u_t = noise - actions
    loss = MSE(v_pred, u_t)

Inference (Euler ODE, t: 1 → 0):
    x_{t-dt} = x_t + dt * v_pred(x_t, t)
    with dt = -1/num_steps, and prefix KV cached.

Reference PyTorch source:
    third_party/lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from serl_launcher.networks.smolvlm_flax import SmolVLMConfig, SmolVLMWithExpert


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class VLAFlowMatchingConfig:
    """Mirrors the relevant subset of SmolVLAConfig."""
    vlm_config: SmolVLMConfig = field(default_factory=SmolVLMConfig)

    chunk_size: int = 50
    action_dim: int = 7

    num_steps: int = 10
    use_cache: bool = True

    # Beta distribution for time sampling
    beta_concentration1: float = 1.5
    beta_concentration0: float = 1.0
    time_min: float = 0.001
    time_max: float = 1.0

    # Sinusoidal time embedding periods (matching lerobot)
    min_period: float = 4e-3
    max_period: float = 4.0

    # Special token handling (default off — matches smolvla_base config)
    add_image_special_tokens: bool = False
    prefix_length: int = -1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def create_sinusoidal_pos_embedding(
    time: jnp.ndarray,
    dimension: int,
    min_period: float,
    max_period: float,
) -> jnp.ndarray:
    """Sine-cosine positional embedding for scalar time values.

    Frequency computation uses float64 (via numpy) to match the lerobot
    reference which calls ``get_safe_dtype(torch.float64, ...)``.  The
    resulting scaling vector is cast to float32 before the runtime
    multiply with ``time``.

    Args:
        time: (B,) float array.
        dimension: must be even.
    Returns:
        (B, dimension)
    """
    fraction = np.linspace(0.0, 1.0, dimension // 2, dtype=np.float64)
    period = min_period * (max_period / min_period) ** fraction
    scaling = (1.0 / period * 2.0 * math.pi).astype(np.float32)
    scaling = jnp.asarray(scaling)
    sin_input = scaling[None, :] * time[:, None]
    return jnp.concatenate([jnp.sin(sin_input), jnp.cos(sin_input)], axis=1)


def make_att_2d_masks(
    pad_masks: jnp.ndarray,
    att_masks: jnp.ndarray,
) -> jnp.ndarray:
    """Build 2-D boolean attention mask from 1-D segment descriptors.

    ``att_masks`` uses cumulative-sum semantics (big_vision style):
    - 0 → same attention block as previous token (bidirectional within block)
    - 1 → new block boundary (causal: can only attend to earlier blocks)

    Args:
        pad_masks: (B, L) bool — True for valid positions.
        att_masks: (B, L) int/bool — segment boundary indicators.
    Returns:
        (B, L, L) bool — True where query (row) may attend to key (col).
    """
    cumsum = jnp.cumsum(att_masks.astype(jnp.int32), axis=1)
    att_2d = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d = pad_masks[:, None, :] & pad_masks[:, :, None]
    return att_2d & pad_2d


# ---------------------------------------------------------------------------
# VLAFlowMatching Flax module
# ---------------------------------------------------------------------------

class VLAFlowMatching(nn.Module):
    """SmolVLA flow-matching policy in Flax.

    Wraps a ``SmolVLMWithExpert`` backbone and adds:
      - state / action / time projection layers
      - embed_prefix / embed_suffix for building the dual-stream inputs
      - training forward (flow matching loss)
      - inference sampling (Euler ODE with KV cache)
    """
    config: VLAFlowMatchingConfig

    def setup(self):
        cfg = self.config
        vcfg = cfg.vlm_config
        tcfg = vcfg.text_config
        text_hidden = tcfg.hidden_size

        self.vlm_with_expert = SmolVLMWithExpert(vcfg, name="vlm_with_expert")

        expert_hidden = int(text_hidden * vcfg.expert_width_multiplier)
        self._expert_hidden = expert_hidden
        self._text_hidden = text_hidden

        self.state_proj = nn.Dense(text_hidden, name="state_proj")
        self.action_in_proj = nn.Dense(expert_hidden, name="action_in_proj")
        self.action_out_proj = nn.Dense(cfg.action_dim,
                                        name="action_out_proj")
        self.action_time_mlp_in = nn.Dense(expert_hidden,
                                            name="action_time_mlp_in")
        self.action_time_mlp_out = nn.Dense(expert_hidden,
                                             name="action_time_mlp_out")

    # ----- Embedding helpers -----

    def embed_prefix(
        self,
        images: Sequence[jnp.ndarray],
        img_masks: Sequence[jnp.ndarray],
        lang_tokens: jnp.ndarray,
        lang_masks: jnp.ndarray,
        state: jnp.ndarray,
        deterministic: bool = True,
    ):
        """Build prefix (VLM-side) embeddings, pad masks, and attention masks.

        Args:
            images: list of (B, H, W, C) float arrays, one per camera.
            img_masks: list of (B,) bool arrays per camera (True = present).
            lang_tokens: (B, L_lang) int32 token IDs.
            lang_masks: (B, L_lang) bool validity masks.
            state: (B, state_dim) float proprioception.

        Returns:
            (prefix_embs, prefix_pad_masks, prefix_att_masks)
            where embs: (B, L_prefix, text_hidden), masks: (B, L_prefix).
        """
        embs = []
        pad_masks_list = []
        att_masks_list: list[int] = []

        for img, img_mask in zip(images, img_masks):
            img_emb = self.vlm_with_expert.embed_image(
                img, deterministic=deterministic)
            img_emb = img_emb * jnp.sqrt(
                jnp.float32(img_emb.shape[-1]))

            B, num_img_tokens = img_emb.shape[:2]
            expanded_mask = jnp.broadcast_to(
                img_mask[:, None], (B, num_img_tokens))

            embs.append(img_emb)
            pad_masks_list.append(expanded_mask)
            att_masks_list.extend([0] * num_img_tokens)

        # Language
        lang_emb = self.vlm_with_expert.embed_language_tokens(lang_tokens)
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        embs.append(lang_emb)
        pad_masks_list.append(lang_masks)
        att_masks_list.extend([0] * lang_emb.shape[1])

        # State → single token
        state_emb = self.state_proj(state)
        if state_emb.ndim == 2:
            state_emb = state_emb[:, None, :]
        embs.append(state_emb)
        B = state_emb.shape[0]
        state_mask = jnp.ones((B, state_emb.shape[1]), dtype=jnp.bool_)
        pad_masks_list.append(state_mask)
        att_masks_list.extend([1] * state_emb.shape[1])

        prefix_embs = jnp.concatenate(embs, axis=1)
        prefix_pad_masks = jnp.concatenate(pad_masks_list, axis=1)
        prefix_att_masks = jnp.array(att_masks_list, dtype=jnp.int32)
        prefix_att_masks = jnp.broadcast_to(
            prefix_att_masks[None, :], (B, len(att_masks_list)))

        return prefix_embs, prefix_pad_masks, prefix_att_masks

    def embed_suffix(
        self,
        noisy_actions: jnp.ndarray,
        timestep: jnp.ndarray,
    ):
        """Build suffix (expert-side) embeddings from noisy actions + time.

        Args:
            noisy_actions: (B, chunk_size, action_dim)
            timestep: (B,) scalar time values.

        Returns:
            (suffix_embs, suffix_pad_masks, suffix_att_masks)
        """
        action_emb = self.action_in_proj(noisy_actions)
        B = action_emb.shape[0]
        chunk_size = action_emb.shape[1]

        time_emb = create_sinusoidal_pos_embedding(
            timestep, self._expert_hidden,
            self.config.min_period, self.config.max_period)
        time_emb = jnp.broadcast_to(
            time_emb[:, None, :], action_emb.shape)

        fused = jnp.concatenate([action_emb, time_emb], axis=2)
        fused = self.action_time_mlp_in(fused)
        fused = jax.nn.silu(fused)
        suffix_embs = self.action_time_mlp_out(fused)

        suffix_pad_masks = jnp.ones((B, chunk_size), dtype=jnp.bool_)
        suffix_att_masks = jnp.ones((B, chunk_size), dtype=jnp.int32)

        return suffix_embs, suffix_pad_masks, suffix_att_masks

    # ----- Image embedding extraction (for RLT) -----

    def extract_image_embeddings(
        self,
        images: Sequence[jnp.ndarray],
        img_masks: Sequence[jnp.ndarray] = None,
        deterministic: bool = True,
    ) -> jnp.ndarray:
        """Extract raw image embeddings from the VLM vision encoder.

        Returns per-camera embeddings concatenated along the token axis.
        Unlike ``embed_prefix``, this does **not** multiply by sqrt(D)
        and does **not** include language or state tokens — giving the
        raw representation needed by the RLT encoder-decoder.

        Args:
            images: list of (B, H, W, C) float arrays, one per camera.
            img_masks: optional list of (B,) bool masks. If None, all cameras
                are assumed present.

        Returns:
            (B, N_total, D) float32 image embeddings.
        """
        all_embs = []
        for i, img in enumerate(images):
            emb = self.vlm_with_expert.embed_image(
                img, deterministic=deterministic)  # (B, N_cam, D)
            if img_masks is not None:
                mask = img_masks[i]
                emb = emb * mask[:, None, None].astype(jnp.float32)
            all_embs.append(emb)
        return jnp.concatenate(all_embs, axis=1)

    # ----- Forward (dispatches training vs inference vs embed_image) -----

    def __call__(
        self,
        images: Sequence[jnp.ndarray],
        img_masks: Sequence[jnp.ndarray] = None,
        lang_tokens: jnp.ndarray = None,
        lang_masks: jnp.ndarray = None,
        state: jnp.ndarray = None,
        # Training-only args (ignored when mode="sample"):
        actions: Optional[jnp.ndarray] = None,
        noise: Optional[jnp.ndarray] = None,
        time: Optional[jnp.ndarray] = None,
        deterministic: bool = True,
        # Inference-only args:
        rng: Optional[jnp.ndarray] = None,
        num_steps: Optional[int] = None,
        # Mode switch
        mode: str = "train",
    ):
        """Unified entry point.

        ``mode="train"``: compute per-element MSE losses.
        ``mode="sample"``: run Euler ODE inference and return actions.
        ``mode="embed_image"``: extract raw image embeddings for RLT.
        """
        if mode == "embed_image":
            return self.extract_image_embeddings(
                images, img_masks, deterministic=deterministic)
        if mode == "sample":
            return self.sample_actions(
                images, img_masks, lang_tokens, lang_masks,
                state, rng, num_steps)
        return self._forward_train(
            images, img_masks, lang_tokens, lang_masks,
            state, actions, noise, time, deterministic)

    def _forward_train(
        self,
        images, img_masks, lang_tokens, lang_masks,
        state, actions, noise, time, deterministic=True,
    ) -> jnp.ndarray:
        """Training forward: compute per-element MSE loss.

        Returns:
            losses: (B, chunk_size, action_dim) per-element MSE.
        """
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1.0 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state,
            deterministic=deterministic)
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(
            x_t, time)

        pad_masks = jnp.concatenate(
            [prefix_pad_masks, suffix_pad_masks], axis=1)
        att_masks = jnp.concatenate(
            [prefix_att_masks, suffix_att_masks], axis=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = jnp.cumsum(
            pad_masks.astype(jnp.int32), axis=1) - 1

        (_, suffix_out), _ = self.vlm_with_expert(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
        )

        suffix_out = suffix_out[:, -self.config.chunk_size:]
        suffix_out = suffix_out.astype(jnp.float32)
        v_t = self.action_out_proj(suffix_out)

        losses = (u_t - v_t) ** 2
        return losses

    # ----- Inference -----

    def embed_and_cache_prefix(
        self,
        images: Sequence[jnp.ndarray],
        img_masks: Sequence[jnp.ndarray],
        lang_tokens: jnp.ndarray,
        lang_masks: jnp.ndarray,
        state: jnp.ndarray,
        deterministic: bool = True,
    ):
        """Encode the prefix once and populate the KV cache.

        Returns:
            (prefix_pad_masks, past_key_values)

        Raises:
            ValueError: if ``use_cache`` is False — the iterative denoise
                loop requires a populated KV cache to provide prefix context.
        """
        if not self.config.use_cache:
            raise ValueError(
                "SmolVLA inference requires use_cache=True. With use_cache=False "
                "the prefix KV cache is never populated, so denoise_step has no "
                "prefix context and will crash on None key/value states."
            )

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state,
            deterministic=deterministic)

        prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_pos_ids = jnp.cumsum(
            prefix_pad_masks.astype(jnp.int32), axis=1) - 1

        _, past_key_values = self.vlm_with_expert(
            attention_mask=prefix_att_2d,
            position_ids=prefix_pos_ids,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
            fill_kv_cache=True,
        )
        return prefix_pad_masks, past_key_values

    def denoise_step(
        self,
        x_t: jnp.ndarray,
        timestep: jnp.ndarray,
        prefix_pad_masks: jnp.ndarray,
        past_key_values: dict,
    ) -> jnp.ndarray:
        """Single denoising step using cached prefix KV.

        Args:
            x_t: (B, chunk_size, action_dim) current noisy actions.
            timestep: (B,) current time value.
            prefix_pad_masks: (B, L_prefix) from embed_and_cache_prefix.
            past_key_values: KV cache dict.

        Returns:
            v_t: (B, chunk_size, action_dim) predicted velocity.
        """
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(
            x_t, timestep)

        B = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        suffix_len = suffix_pad_masks.shape[1]

        prefix_pad_2d = jnp.broadcast_to(
            prefix_pad_masks[:, None, :], (B, suffix_len, prefix_len))
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d = jnp.concatenate([prefix_pad_2d, suffix_att_2d], axis=2)

        prefix_offsets = jnp.sum(
            prefix_pad_masks.astype(jnp.int32), axis=-1, keepdims=True)
        position_ids = prefix_offsets + jnp.cumsum(
            suffix_pad_masks.astype(jnp.int32), axis=1) - 1

        outputs_embeds, _ = self.vlm_with_expert(
            attention_mask=full_att_2d,
            position_ids=position_ids,
            inputs_embeds=[None, suffix_embs],
            past_key_values=past_key_values,
            use_cache=True,
            fill_kv_cache=False,
        )
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.chunk_size:]
        suffix_out = suffix_out.astype(jnp.float32)
        v_t = self.action_out_proj(suffix_out)
        return v_t

    def sample_actions(
        self,
        images: Sequence[jnp.ndarray],
        img_masks: Sequence[jnp.ndarray],
        lang_tokens: jnp.ndarray,
        lang_masks: jnp.ndarray,
        state: jnp.ndarray,
        rng: jnp.ndarray,
        num_steps: Optional[int] = None,
    ) -> jnp.ndarray:
        """Generate actions via Euler ODE integration (t: 1 → 0).

        Args:
            images, img_masks, lang_tokens, lang_masks, state: prefix inputs.
            rng: PRNG key for noise sampling.
            num_steps: override config.num_steps if provided.

        Returns:
            actions: (B, chunk_size, action_dim).
        """
        cfg = self.config
        steps = num_steps if num_steps is not None else cfg.num_steps
        B = state.shape[0]

        prefix_pad_masks, past_kv = self.embed_and_cache_prefix(
            images, img_masks, lang_tokens, lang_masks, state,
            deterministic=True)

        x_t = jax.random.normal(
            rng, (B, cfg.chunk_size, cfg.action_dim))
        dt = -1.0 / steps

        def euler_body(carry, step_idx):
            x = carry
            t_val = 1.0 + step_idx * dt
            t_vec = jnp.full((B,), t_val)
            v_t = self.denoise_step(
                x, t_vec, prefix_pad_masks, past_kv)
            return x + dt * v_t, None

        x_t, _ = jax.lax.scan(
            euler_body, x_t, jnp.arange(steps, dtype=jnp.float32))
        return x_t
