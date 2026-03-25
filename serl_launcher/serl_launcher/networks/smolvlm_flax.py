"""
SmolVLM2 Flax/JAX implementation.

Reimplements the SmolVLM2 architecture (SigLIP vision encoder + Llama-style
text model + pixel-shuffle connector + action expert) in Flax so that the full
model can be JIT-compiled and trained inside the hil-serl-sim JAX stack.

Supports both SmolVLM2-256M and SmolVLM2-500M; defaults are for 256M.

Reference PyTorch sources
-------------------------
* transformers  – SmolVLMForConditionalGeneration / SmolVLMVisionTransformer /
  SmolVLMConnector
* lerobot – smolvlm_with_expert.py  (dual-stream forward with cross-attention)

SmolVLM2-256M-Video-Instruct config (default)
----------------------------------------------
Vision: hidden=768  heads=12  head_dim=64  layers=12  patch=16  image=512
        intermediate=3072  act=gelu  layer_norm_eps=1e-6
Connector: pixel_shuffle(factor=4) -> Linear(12288->576, no bias)
Text (Llama): hidden=576  heads=9  kv_heads=3  head_dim=64  layers=30
              intermediate=1536  act=silu  rope_theta=10000  rms_eps=1e-5
              vocab=49280  no attention bias  no mlp bias

SmolVLM2-500M-Video-Instruct config
------------------------------------
Vision: same as 256M
Connector: pixel_shuffle(factor=4) -> Linear(12288->960, no bias)
Text (Llama): hidden=960  heads=15  kv_heads=5  head_dim=64  layers=28
              intermediate=2560  act=silu  rope_theta=10000  rms_eps=1e-5
              vocab=49280  no attention bias  no mlp bias
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from functools import partial
from math import gcd
from typing import Any, Optional, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------
@dataclass
class VisionConfig:
    hidden_size: int = 768
    num_attention_heads: int = 12
    num_hidden_layers: int = 12
    intermediate_size: int = 3072
    patch_size: int = 16
    image_size: int = 512
    num_channels: int = 3
    layer_norm_eps: float = 1e-6
    hidden_act: str = "gelu"
    attention_dropout: float = 0.0


@dataclass
class TextConfig:
    hidden_size: int = 576
    num_attention_heads: int = 9
    num_key_value_heads: int = 3
    head_dim: int = 64
    num_hidden_layers: int = 30
    intermediate_size: int = 1536
    vocab_size: int = 49280
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10_000.0
    hidden_act: str = "silu"
    attention_bias: bool = False
    mlp_bias: bool = False
    max_position_embeddings: int = 8192


@dataclass
class SmolVLMConfig:
    vision_config: VisionConfig = field(default_factory=VisionConfig)
    text_config: TextConfig = field(default_factory=TextConfig)
    scale_factor: int = 4
    image_token_id: int = 49190
    num_vlm_layers: int = 16
    num_expert_layers: int = -1
    expert_width_multiplier: float = 0.75
    attention_mode: str = "cross_attn"
    self_attn_every_n_layers: int = 2


def get_intermediate_size(hidden_dim: int, ffn_dim_multiplier: int = 4,
                          multiple_of: int = 256) -> int:
    hidden_dim = int(2 * hidden_dim / 3)
    hidden_dim = int(ffn_dim_multiplier * hidden_dim)
    hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
    return hidden_dim


# ---------------------------------------------------------------------------
# Activation helpers
# ---------------------------------------------------------------------------
def gelu_pytorch_tanh(x):
    return jax.nn.gelu(x, approximate=True)


ACTIVATIONS = {
    "gelu": gelu_pytorch_tanh,
    "gelu_pytorch_tanh": gelu_pytorch_tanh,
    "silu": jax.nn.silu,
}


# ===================================================================
# 1.1  SigLIP Vision Encoder
# ===================================================================

def _compute_navit_position_ids(num_patches_per_side: int,
                                nb_patches_h: int,
                                nb_patches_w: int) -> np.ndarray:
    """Compute NaViT-style bucketed position IDs.

    Matches the PyTorch SmolVLMVisionEmbeddings position ID computation
    where fractional coordinates are bucketed into position bins.
    """
    boundaries = np.arange(
        1.0 / num_patches_per_side, 1.0, 1.0 / num_patches_per_side)

    h_indices = np.arange(nb_patches_h, dtype=np.float64)
    w_indices = np.arange(nb_patches_w, dtype=np.float64)

    fractional_h = h_indices / nb_patches_h * (1 - 1e-6)
    fractional_w = w_indices / nb_patches_w * (1 - 1e-6)

    bucket_h = np.searchsorted(boundaries, fractional_h, side='right')
    bucket_w = np.searchsorted(boundaries, fractional_w, side='right')

    pos_ids = (bucket_h[:, None] * num_patches_per_side + bucket_w).flatten()
    return pos_ids.astype(np.int32)


class SigLIPVisionEmbeddings(nn.Module):
    """Patch embedding (Conv2D stride=patch_size) + learned position embedding.

    Position IDs use NaViT-style bucketing to match the HuggingFace
    SmolVLM2 implementation exactly.
    """
    config: VisionConfig

    @nn.compact
    def __call__(self, pixel_values: jnp.ndarray) -> jnp.ndarray:
        """
        Args:
            pixel_values: (B, H, W, C)  — channels-last for JAX conv.
        Returns:
            (B, num_patches, hidden_size)
        """
        cfg = self.config
        patch_emb = nn.Conv(
            features=cfg.hidden_size,
            kernel_size=(cfg.patch_size, cfg.patch_size),
            strides=(cfg.patch_size, cfg.patch_size),
            padding="VALID",
            use_bias=True,
            name="patch_embedding",
        )(pixel_values)                          # (B, H', W', D)
        B, ph, pw, _ = patch_emb.shape
        embeddings = patch_emb.reshape(B, -1, cfg.hidden_size)  # (B, N, D)

        num_patches_per_side = cfg.image_size // cfg.patch_size
        num_patches = num_patches_per_side ** 2
        position_embedding = self.param(
            "position_embedding",
            nn.initializers.normal(stddev=0.02),
            (num_patches, cfg.hidden_size),
        )
        position_ids = jnp.array(
            _compute_navit_position_ids(num_patches_per_side, ph, pw))
        embeddings = embeddings + position_embedding[position_ids]
        return embeddings


class SigLIPAttention(nn.Module):
    """Standard multi-head self-attention for vision."""
    config: VisionConfig

    @nn.compact
    def __call__(self, hidden_states: jnp.ndarray,
                 deterministic: bool = True) -> jnp.ndarray:
        cfg = self.config
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        B, L, _ = hidden_states.shape

        q = nn.Dense(cfg.hidden_size, use_bias=True, name="q_proj")(hidden_states)
        k = nn.Dense(cfg.hidden_size, use_bias=True, name="k_proj")(hidden_states)
        v = nn.Dense(cfg.hidden_size, use_bias=True, name="v_proj")(hidden_states)

        q = q.reshape(B, L, cfg.num_attention_heads, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, L, cfg.num_attention_heads, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, cfg.num_attention_heads, head_dim).transpose(0, 2, 1, 3)

        scale = head_dim ** -0.5
        attn_weights = jnp.matmul(q, k.transpose(0, 1, 3, 2)) * scale
        attn_weights = jax.nn.softmax(attn_weights.astype(jnp.float32), axis=-1)
        attn_weights = attn_weights.astype(v.dtype)

        attn_output = jnp.matmul(attn_weights, v)  # (B, H, L, D)
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(B, L, cfg.hidden_size)
        attn_output = nn.Dense(cfg.hidden_size, use_bias=True, name="out_proj")(attn_output)
        return attn_output


class SigLIPMLP(nn.Module):
    config: VisionConfig

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        cfg = self.config
        act_fn = ACTIVATIONS[cfg.hidden_act]
        x = nn.Dense(cfg.intermediate_size, use_bias=True, name="fc1")(x)
        x = act_fn(x)
        x = nn.Dense(cfg.hidden_size, use_bias=True, name="fc2")(x)
        return x


class SigLIPEncoderLayer(nn.Module):
    config: VisionConfig

    @nn.compact
    def __call__(self, hidden_states: jnp.ndarray,
                 deterministic: bool = True) -> jnp.ndarray:
        cfg = self.config
        residual = hidden_states
        hidden_states = nn.LayerNorm(epsilon=cfg.layer_norm_eps,
                                     name="layer_norm1")(hidden_states)
        hidden_states = SigLIPAttention(cfg, name="self_attn")(
            hidden_states, deterministic=deterministic)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = nn.LayerNorm(epsilon=cfg.layer_norm_eps,
                                     name="layer_norm2")(hidden_states)
        hidden_states = SigLIPMLP(cfg, name="mlp")(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class SigLIPVisionModel(nn.Module):
    """Full SigLIP vision encoder: embeddings -> N layers -> post-layernorm."""
    config: VisionConfig

    @nn.compact
    def __call__(self, pixel_values: jnp.ndarray,
                 deterministic: bool = True) -> jnp.ndarray:
        """
        Args:
            pixel_values: (B, H, W, C)  channels-last.
        Returns:
            (B, num_patches, hidden_size)
        """
        cfg = self.config
        hidden_states = SigLIPVisionEmbeddings(cfg, name="embeddings")(pixel_values)
        for i in range(cfg.num_hidden_layers):
            hidden_states = SigLIPEncoderLayer(cfg, name=f"encoder_layers_{i}")(
                hidden_states, deterministic=deterministic)
        hidden_states = nn.LayerNorm(epsilon=cfg.layer_norm_eps,
                                     name="post_layernorm")(hidden_states)
        return hidden_states


# ===================================================================
# 1.2  Multimodal Connector
# ===================================================================

class SmolVLMConnector(nn.Module):
    """Pixel-shuffle → linear projection (vision → text hidden size)."""
    scale_factor: int = 4
    vision_hidden_size: int = 768
    text_hidden_size: int = 576

    @nn.compact
    def __call__(self, image_hidden_states: jnp.ndarray) -> jnp.ndarray:
        """
        Args:
            image_hidden_states: (B, num_patches, vision_hidden)
        Returns:
            (B, num_patches / scale_factor^2, text_hidden)
        """
        x = self._pixel_shuffle(image_hidden_states, self.scale_factor)
        x = nn.Dense(
            self.text_hidden_size,
            use_bias=False,
            name="modality_projection_proj",
        )(x)
        return x

    @staticmethod
    def _pixel_shuffle(x: jnp.ndarray, scale_factor: int) -> jnp.ndarray:
        bsz, seq, embed_dim = x.shape
        height = width = int(seq ** 0.5)
        x = x.reshape(bsz, height, width, embed_dim)
        x = x.reshape(bsz, height, width // scale_factor, embed_dim * scale_factor)
        x = x.transpose(0, 2, 1, 3)
        x = x.reshape(bsz, width // scale_factor, height // scale_factor,
                       embed_dim * (scale_factor ** 2))
        x = x.transpose(0, 2, 1, 3)
        x = x.reshape(bsz, seq // (scale_factor ** 2),
                       embed_dim * (scale_factor ** 2))
        return x


# ===================================================================
# 1.3  Gemma2 / Llama-style Text Model
# ===================================================================

class RMSNorm(nn.Module):
    """RMS normalization with a learnable scale, matching Gemma2/Llama."""
    dim: int
    eps: float = 1e-5

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        weight = self.param("weight", nn.initializers.ones, (self.dim,))
        variance = jnp.mean(x.astype(jnp.float32) ** 2, axis=-1, keepdims=True)
        x_normed = x * jax.lax.rsqrt(variance + self.eps)
        return (x_normed * weight).astype(x.dtype)


def apply_rope(x: jnp.ndarray, positions: jnp.ndarray,
               max_wavelength: float = 10_000.0) -> jnp.ndarray:
    """
    Apply Rotary Position Embedding.

    Args:
        x: (B, L, H, D)   — queries or keys before RoPE
        positions: (B, L)  — position indices
    Returns:
        (B, L, H, D) with RoPE applied, same dtype as input.
    """
    orig_dtype = x.dtype
    x = x.astype(jnp.float32)
    d_half = x.shape[-1] // 2

    freq_exponents = (2.0 / x.shape[-1]) * jnp.arange(d_half, dtype=jnp.float32)
    timescale = max_wavelength ** freq_exponents  # (d_half,)

    # positions: (B, L) -> (B, L, 1)   timescale: (d_half,) -> (1, 1, d_half)
    radians = positions[..., None].astype(jnp.float32) / timescale[None, None, :]
    radians = radians[..., None, :]  # (B, L, 1, d_half)

    sin_val = jnp.sin(radians)
    cos_val = jnp.cos(radians)

    x1 = x[..., :d_half]
    x2 = x[..., d_half:]
    out = jnp.concatenate([x1 * cos_val - x2 * sin_val,
                           x2 * cos_val + x1 * sin_val], axis=-1)
    return out.astype(orig_dtype)


class LlamaAttention(nn.Module):
    """Grouped-Query Attention (GQA) with RoPE, matching Llama/Gemma2 text layers.

    NOTE: __call__ is intentionally not defined. Q/K/V projections are used
    directly by SmolVLMWithExpert's dual-stream forward; o_proj is applied
    in the residual loop.  Do NOT add @nn.compact here — setup() is used.
    """
    hidden_size: int = 576
    num_attention_heads: int = 9
    num_key_value_heads: int = 3
    head_dim: int = 64
    attention_bias: bool = False

    def setup(self):
        self.q_proj = nn.Dense(
            self.num_attention_heads * self.head_dim,
            use_bias=self.attention_bias,
            name="q_proj",
        )
        self.k_proj = nn.Dense(
            self.num_key_value_heads * self.head_dim,
            use_bias=self.attention_bias,
            name="k_proj",
        )
        self.v_proj = nn.Dense(
            self.num_key_value_heads * self.head_dim,
            use_bias=self.attention_bias,
            name="v_proj",
        )
        self.o_proj = nn.Dense(
            self.hidden_size,
            use_bias=self.attention_bias,
            name="o_proj",
        )


class LlamaMLP(nn.Module):
    """GeGLU-style MLP: gate_proj(x) * up_proj(x) -> down_proj."""
    hidden_size: int = 576
    intermediate_size: int = 1536
    mlp_bias: bool = False

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        gate = nn.Dense(self.intermediate_size, use_bias=self.mlp_bias,
                        name="gate_proj")(x)
        up = nn.Dense(self.intermediate_size, use_bias=self.mlp_bias,
                      name="up_proj")(x)
        x = jax.nn.silu(gate) * up
        x = nn.Dense(self.hidden_size, use_bias=self.mlp_bias,
                     name="down_proj")(x)
        return x


class LlamaDecoderLayer(nn.Module):
    """One transformer decoder layer: RMSNorm -> Attn -> residual -> RMSNorm -> MLP -> residual.

    NOTE: Actual attention computation is done externally; this layer only
    exposes the sub-modules (input_layernorm, self_attn, post_attention_layernorm, mlp).
    """
    hidden_size: int = 576
    num_attention_heads: int = 9
    num_key_value_heads: int = 3
    head_dim: int = 64
    intermediate_size: int = 1536
    rms_norm_eps: float = 1e-5
    attention_bias: bool = False
    mlp_bias: bool = False

    def setup(self):
        self.input_layernorm = RMSNorm(
            dim=self.hidden_size, eps=self.rms_norm_eps,
            name="input_layernorm")
        self.self_attn = LlamaAttention(
            hidden_size=self.hidden_size,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            attention_bias=self.attention_bias,
            name="self_attn")
        self.post_attention_layernorm = RMSNorm(
            dim=self.hidden_size, eps=self.rms_norm_eps,
            name="post_attention_layernorm")
        self.mlp = LlamaMLP(
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            mlp_bias=self.mlp_bias,
            name="mlp")


class LlamaTextModel(nn.Module):
    """Llama-style text model: embedding + N decoder layers + final RMSNorm."""
    config: TextConfig

    def setup(self):
        cfg = self.config
        self.embed_tokens = nn.Embed(
            num_embeddings=cfg.vocab_size,
            features=cfg.hidden_size,
            name="embed_tokens",
        )
        self.layers = [
            LlamaDecoderLayer(
                hidden_size=cfg.hidden_size,
                num_attention_heads=cfg.num_attention_heads,
                num_key_value_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                intermediate_size=cfg.intermediate_size,
                rms_norm_eps=cfg.rms_norm_eps,
                attention_bias=cfg.attention_bias,
                mlp_bias=cfg.mlp_bias,
                name=f"layers_{i}",
            )
            for i in range(cfg.num_hidden_layers)
        ]
        self.norm = RMSNorm(dim=cfg.hidden_size, eps=cfg.rms_norm_eps, name="norm")

    def get_input_embeddings(self, tokens: jnp.ndarray) -> jnp.ndarray:
        return self.embed_tokens(tokens)


# ===================================================================
# 1.4  Action Expert (smaller Llama model, no embed_tokens)
# ===================================================================

class ActionExpertModel(nn.Module):
    """Smaller Llama-like model serving as the action expert.

    * No ``embed_tokens`` — inputs are always pre-computed embeddings.
    * In cross-attention mode, selected layers have k_proj/v_proj whose
      input dimension comes from the VLM's KV dimension.
    """
    hidden_size: int = 432
    num_attention_heads: int = 9
    num_key_value_heads: int = 3
    head_dim: int = 64
    intermediate_size: int = 1280
    num_layers: int = 16
    rms_norm_eps: float = 1e-5
    attention_bias: bool = False
    mlp_bias: bool = False
    # Cross-attn config
    vlm_kv_dim: int = 192          # VLM num_kv_heads * head_dim
    self_attn_every_n_layers: int = 2
    use_cross_attn: bool = True

    def setup(self):
        self.layers = [
            LlamaDecoderLayer(
                hidden_size=self.hidden_size,
                num_attention_heads=self.num_attention_heads,
                num_key_value_heads=self.num_key_value_heads,
                head_dim=self.head_dim,
                intermediate_size=self.intermediate_size,
                rms_norm_eps=self.rms_norm_eps,
                attention_bias=self.attention_bias,
                mlp_bias=self.mlp_bias,
                name=f"layers_{i}",
            )
            for i in range(self.num_layers)
        ]
        self.norm = RMSNorm(dim=self.hidden_size, eps=self.rms_norm_eps,
                            name="norm")

        if self.use_cross_attn:
            # Use setattr so parameter paths are "cross_k_proj_{i}/kernel"
            # (directly under expert/), matching convert_smolvlm.py output.
            # A dict attribute would add an extra "cross_k_projs/" nesting level
            # and break pretrained weight loading.
            for i in range(self.num_layers):
                if self.self_attn_every_n_layers > 0 and i % self.self_attn_every_n_layers == 0:
                    continue
                setattr(self, f"cross_k_proj_{i}", nn.Dense(
                    self.num_key_value_heads * self.head_dim,
                    use_bias=self.attention_bias,
                    name=f"cross_k_proj_{i}",
                ))
                setattr(self, f"cross_v_proj_{i}", nn.Dense(
                    self.num_key_value_heads * self.head_dim,
                    use_bias=self.attention_bias,
                    name=f"cross_v_proj_{i}",
                ))


# ===================================================================
# 1.5  SmolVLMWithExpert  –  dual-stream forward
# ===================================================================

_logger = logging.getLogger(__name__)


def _validate_expert_config(
    num_vlm_layers: int,
    num_expert_layers: int,
    self_attn_every_n_layers: int,
    attention_mode: str,
) -> None:
    """Validate expert layer configuration, matching the PyTorch assertion
    in ``SmolVLMWithExpertModel.__init__`` and catching silent misalignment.

    Raises:
        ValueError: if num_expert_layers > num_vlm_layers or
            num_vlm_layers is not a multiple of num_expert_layers.
    Warns:
        When the combination of layer down-sampling (multiple_of > 1)
        and self_attn_every_n_layers causes cross-attention to be
        partially or fully unused for active expert layers.
    """
    if num_expert_layers > num_vlm_layers:
        raise ValueError(
            f"num_expert_layers ({num_expert_layers}) must be "
            f"<= num_vlm_layers ({num_vlm_layers})."
        )
    if num_vlm_layers % num_expert_layers != 0:
        raise ValueError(
            f"num_vlm_layers ({num_vlm_layers}) must be a multiple of "
            f"num_expert_layers ({num_expert_layers}). "
            f"Got {num_vlm_layers} % {num_expert_layers} = "
            f"{num_vlm_layers % num_expert_layers}."
        )

    if "cross" not in attention_mode:
        return

    multiple_of = num_vlm_layers // num_expert_layers
    s = self_attn_every_n_layers
    if multiple_of <= 1 or s <= 0:
        return

    # Count how many expert layers have cross projections but will
    # never be dispatched to cross-attention (silent waste).
    wasted = 0
    total_cross = 0
    for e in range(num_expert_layers):
        has_cross_proj = (e % s != 0)
        vlm_idx = e * multiple_of
        dispatched_to_cross = (vlm_idx % s != 0)
        if has_cross_proj:
            total_cross += 1
            if not dispatched_to_cross:
                wasted += 1

    if wasted > 0:
        _logger.warning(
            "Cross-attention dispatch misalignment: %d / %d expert cross-attn "
            "layers will NEVER be used because their VLM layer indices "
            "(expert_idx * %d) are all multiples of self_attn_every_n_layers=%d. "
            "This happens because gcd(multiple_of=%d, self_attn_every_n_layers=%d) "
            "= %d > 1.  Set num_expert_layers == num_vlm_layers (default) or "
            "choose self_attn_every_n_layers coprime to multiple_of to avoid this.",
            wasted, total_cross, multiple_of, s, multiple_of, s,
            math.gcd(multiple_of, s),
        )
        if wasted == total_cross:
            _logger.warning(
                "ALL expert cross-attn projections are unused — the expert "
                "participates only via self-attention in this configuration."
            )


def eager_attention_forward(
    attention_mask: jnp.ndarray,
    batch_size: int,
    head_dim: int,
    query_states: jnp.ndarray,
    key_states: jnp.ndarray,
    value_states: jnp.ndarray,
    num_attention_heads: int,
    num_key_value_heads: int,
) -> jnp.ndarray:
    """GQA eager attention: upcast Q/K to float32, mask, softmax.

    Shapes (all BLHD layout):
        query_states:  (B, L_q, num_attention_heads, head_dim)
        key_states:    (B, L_k, num_key_value_heads, head_dim)
        value_states:  (B, L_k, num_key_value_heads, head_dim)
        attention_mask: (B, L_q, L_k)  boolean — True = attend.
    Returns:
        (B, L_q, num_attention_heads * head_dim)
    """
    num_kv_groups = num_attention_heads // num_key_value_heads
    seq_len_k = key_states.shape[1]

    # Repeat KV heads to match Q heads
    key_states = jnp.repeat(key_states, num_kv_groups, axis=2)
    value_states = jnp.repeat(value_states, num_kv_groups, axis=2)

    # Transpose to (B, H, L, D)
    q = query_states.astype(jnp.float32).transpose(0, 2, 1, 3)
    k = key_states.astype(jnp.float32).transpose(0, 2, 1, 3)

    attn_weights = jnp.matmul(q, k.transpose(0, 1, 3, 2))
    attn_weights = attn_weights * (head_dim ** -0.5)

    big_neg = jnp.finfo(jnp.float32).min
    # attention_mask: (B, L_q, L_k) -> (B, 1, L_q, L_k)
    mask = attention_mask[:, None, :, :]
    attn_weights = jnp.where(mask, attn_weights, big_neg)
    probs = jax.nn.softmax(attn_weights, axis=-1).astype(value_states.dtype)

    # (B, H, L_q, D)
    v = value_states.transpose(0, 2, 1, 3)
    attn_output = jnp.matmul(probs, v)

    # (B, L_q, H, D) -> (B, L_q, H*D)
    attn_output = attn_output.transpose(0, 2, 1, 3)
    attn_output = attn_output.reshape(batch_size, -1,
                                       num_attention_heads * head_dim)
    return attn_output


class SmolVLMWithExpert(nn.Module):
    """Dual-stream transformer: VLM text model + action expert.

    Supports self-attention (both streams share one attention) and
    cross-attention (expert queries attend to VLM keys/values) modes,
    with KV caching for efficient iterative inference.
    """
    config: SmolVLMConfig

    def setup(self):
        cfg = self.config
        tcfg = cfg.text_config

        self.vision_model = SigLIPVisionModel(cfg.vision_config,
                                               name="vision_model")
        self.connector = SmolVLMConnector(
            scale_factor=cfg.scale_factor,
            vision_hidden_size=cfg.vision_config.hidden_size,
            text_hidden_size=tcfg.hidden_size,
            name="connector",
        )
        self.text_model = LlamaTextModel(tcfg, name="text_model")

        # Action expert
        expert_hidden = int(tcfg.hidden_size * cfg.expert_width_multiplier)
        expert_intermediate = get_intermediate_size(expert_hidden)
        num_expert_layers = cfg.num_expert_layers if cfg.num_expert_layers > 0 else cfg.num_vlm_layers

        _validate_expert_config(
            cfg.num_vlm_layers, num_expert_layers,
            cfg.self_attn_every_n_layers, cfg.attention_mode)

        self.expert = ActionExpertModel(
            hidden_size=expert_hidden,
            num_attention_heads=tcfg.num_attention_heads,
            num_key_value_heads=tcfg.num_key_value_heads,
            head_dim=tcfg.head_dim,
            intermediate_size=expert_intermediate,
            num_layers=num_expert_layers,
            rms_norm_eps=tcfg.rms_norm_eps,
            attention_bias=tcfg.attention_bias,
            mlp_bias=tcfg.mlp_bias,
            vlm_kv_dim=tcfg.num_key_value_heads * tcfg.head_dim,
            self_attn_every_n_layers=cfg.self_attn_every_n_layers,
            use_cross_attn="cross" in cfg.attention_mode,
            name="expert",
        )

        self.num_vlm_layers = cfg.num_vlm_layers
        self.num_expert_layers = num_expert_layers
        self.num_attention_heads = tcfg.num_attention_heads
        self.num_key_value_heads = tcfg.num_key_value_heads
        self.head_dim = tcfg.head_dim
        self.expert_hidden_size = expert_hidden

    # ----- Embedding helpers -----

    def embed_image(self, pixel_values: jnp.ndarray,
                    deterministic: bool = True) -> jnp.ndarray:
        """(B, H, W, C) -> (B, num_tokens, text_hidden)"""
        vis_out = self.vision_model(pixel_values, deterministic=deterministic)
        return self.connector(vis_out)

    def embed_language_tokens(self, tokens: jnp.ndarray) -> jnp.ndarray:
        return self.text_model.get_input_embeddings(tokens)

    # ----- Layer alignment -----

    def _get_layer_pairs(self):
        """Align VLM layers with (possibly fewer) expert layers.

        Returns list of (vlm_layer, expert_layer_or_None, expert_idx_or_None)
        of length num_vlm_layers.
        """
        multiple_of = self.num_vlm_layers // self.num_expert_layers
        vlm_layers = self.text_model.layers[:self.num_vlm_layers]
        pairs = []
        for i in range(self.num_vlm_layers):
            if multiple_of > 0 and i > 0 and i % multiple_of != 0:
                pairs.append((vlm_layers[i], None, None))
            else:
                expert_idx = i // multiple_of if multiple_of > 0 else i
                expert_layer = self.expert.layers[expert_idx]
                pairs.append((vlm_layers[i], expert_layer, expert_idx))
        return pairs

    # ----- Self-attention layer (both streams share attention) -----

    def _forward_attn_layer(
        self,
        vlm_layer,
        expert_layer,
        inputs_embeds: list,  # [prefix_emb or None, suffix_emb or None]
        layer_idx: int,
        position_ids: jnp.ndarray,
        attention_mask: jnp.ndarray,
        batch_size: int,
        past_key_values: dict | None,
        use_cache: bool,
        fill_kv_cache: bool,
    ):
        """Self-attention path: both streams' Q/K/V concatenated."""
        layers = [vlm_layer, expert_layer]
        query_parts = []
        key_parts = []
        value_parts = []

        for i, hidden_states in enumerate(inputs_embeds):
            layer = layers[i]
            if hidden_states is None or layer is None:
                continue
            normed = layer.input_layernorm(hidden_states)
            hidden_shape = (*normed.shape[:-1], -1, layer.self_attn.head_dim)

            q = layer.self_attn.q_proj(normed).reshape(hidden_shape)
            k = layer.self_attn.k_proj(normed).reshape(hidden_shape)
            v = layer.self_attn.v_proj(normed).reshape(hidden_shape)
            query_parts.append(q)
            key_parts.append(k)
            value_parts.append(v)

        query_states = jnp.concatenate(query_parts, axis=1)
        key_states = jnp.concatenate(key_parts, axis=1)
        value_states = jnp.concatenate(value_parts, axis=1)

        seq_len = query_states.shape[1]
        if seq_len < position_ids.shape[1]:
            _position_ids = position_ids[:, :seq_len]
            _attention_mask = attention_mask[:, :seq_len, :seq_len]
        else:
            _position_ids = position_ids
            _attention_mask = attention_mask

        query_states = apply_rope(query_states, _position_ids,
                                  self.config.text_config.rope_theta)
        key_states = apply_rope(key_states, _position_ids,
                                self.config.text_config.rope_theta)

        if use_cache:
            if past_key_values is None:
                past_key_values = {}
            if fill_kv_cache:
                past_key_values[layer_idx] = {
                    "key_states": key_states,
                    "value_states": value_states,
                }
            else:
                key_states = jnp.concatenate(
                    [past_key_values[layer_idx]["key_states"], key_states], axis=1)
                value_states = jnp.concatenate(
                    [past_key_values[layer_idx]["value_states"], value_states], axis=1)

        att_output = eager_attention_forward(
            _attention_mask, batch_size, self.head_dim,
            query_states, key_states, value_states,
            self.num_attention_heads, self.num_key_value_heads,
        )
        return [att_output], past_key_values

    # ----- Cross-attention layer -----

    def _forward_cross_attn_layer(
        self,
        vlm_layer,
        expert_layer,
        inputs_embeds: list,
        layer_idx: int,
        expert_layer_idx: int | None,
        position_ids: jnp.ndarray,
        attention_mask: jnp.ndarray,
        batch_size: int,
        past_key_values: dict | None,
        use_cache: bool,
        fill_kv_cache: bool,
    ):
        att_outputs = []

        has_prefix = (
            len(inputs_embeds) == 2
            and inputs_embeds[0] is not None
            and (past_key_values is None or len(past_key_values) == 0)
        )

        if has_prefix:
            # Prefix self-attention
            prefix_seq_len = inputs_embeds[0].shape[1]
            position_id = position_ids[:, :prefix_seq_len]
            expert_position_id = position_ids[:, prefix_seq_len:]
            prefix_attention_mask = attention_mask[:, :prefix_seq_len, :prefix_seq_len]

            normed = vlm_layer.input_layernorm(inputs_embeds[0])
            hidden_shape = (*normed.shape[:-1], -1, vlm_layer.self_attn.head_dim)

            q = vlm_layer.self_attn.q_proj(normed).reshape(hidden_shape)
            k = vlm_layer.self_attn.k_proj(normed).reshape(hidden_shape)
            v = vlm_layer.self_attn.v_proj(normed).reshape(hidden_shape)

            query_states = apply_rope(q, position_id, self.config.text_config.rope_theta)
            key_states = apply_rope(k, position_id, self.config.text_config.rope_theta)
            value_states = v

            att_output = eager_attention_forward(
                prefix_attention_mask, batch_size, self.head_dim,
                query_states, key_states, value_states,
                self.num_attention_heads, self.num_key_value_heads,
            )
            att_outputs.append(att_output)
        else:
            assert use_cache and past_key_values is not None and not fill_kv_cache, (
                f"_forward_cross_attn_layer: else branch requires "
                f"use_cache=True, past_key_values populated, fill_kv_cache=False. "
                f"Got use_cache={use_cache}, past_key_values={'None' if past_key_values is None else f'len={len(past_key_values)}'}, "
                f"fill_kv_cache={fill_kv_cache}"
            )
            expert_position_id = position_ids

        if use_cache:
            if past_key_values is None:
                past_key_values = {}
            if fill_kv_cache:
                past_key_values[layer_idx] = {
                    "key_states": key_states,
                    "value_states": value_states,
                }
            else:
                key_states = past_key_values[layer_idx]["key_states"]
                value_states = past_key_values[layer_idx]["value_states"]

        # Expert cross-attention
        if expert_layer is not None:
            expert_normed = expert_layer.input_layernorm(inputs_embeds[1] if len(inputs_embeds) == 2 else inputs_embeds[0])
            expert_hidden_shape = (*expert_normed.shape[:-1], -1,
                                   expert_layer.self_attn.head_dim)

            expert_q = expert_layer.self_attn.q_proj(expert_normed).reshape(
                expert_hidden_shape)

            # Cross-attention: project VLM K/V through expert's cross projections.
            # Use expert_layer_idx to look up the correct projection.
            # Projections are stored as direct attributes (cross_k_proj_{i}) so
            # that param paths match convert_smolvlm.py (no extra nesting level).
            kv_flat = key_states.reshape(*key_states.shape[:2], -1)
            expert_k = getattr(self.expert, f"cross_k_proj_{expert_layer_idx}")(
                kv_flat).reshape(
                *kv_flat.shape[:-1], -1, expert_layer.self_attn.head_dim)

            vv_flat = value_states.reshape(*value_states.shape[:2], -1)
            expert_v = getattr(self.expert, f"cross_v_proj_{expert_layer_idx}")(
                vv_flat).reshape(
                *vv_flat.shape[:-1], -1, expert_layer.self_attn.head_dim)

            expert_position_id = (
                expert_position_id
                - jnp.min(expert_position_id, axis=1, keepdims=True)
            )
            suffix_len = (inputs_embeds[1] if len(inputs_embeds) == 2
                          else inputs_embeds[0]).shape[1]
            expert_attention_mask = attention_mask[
                :, -suffix_len:, :expert_k.shape[1]]

            expert_query_states = apply_rope(expert_q, expert_position_id,
                                             self.config.text_config.rope_theta)

            expert_num_heads = expert_layer.self_attn.num_attention_heads
            expert_num_kv_heads = expert_layer.self_attn.num_key_value_heads

            att_output = eager_attention_forward(
                expert_attention_mask, batch_size, self.head_dim,
                expert_query_states, expert_k, expert_v,
                expert_num_heads, expert_num_kv_heads,
            )
            att_outputs.append(att_output)
        else:
            att_outputs.append(None)

        return att_outputs, past_key_values

    # ----- Main forward -----

    def __call__(
        self,
        attention_mask: jnp.ndarray,
        position_ids: jnp.ndarray,
        inputs_embeds: list,          # [prefix_embs_or_None, suffix_embs_or_None]
        past_key_values: dict | None = None,
        use_cache: bool = False,
        fill_kv_cache: bool = False,
    ):
        """Dual-stream forward through aligned VLM + expert layers.

        Returns:
            outputs_embeds: list of [prefix_out, suffix_out]
            past_key_values: updated KV cache dict
        """
        batch_size = None
        for h in inputs_embeds:
            if h is not None:
                batch_size = h.shape[0]
                break

        layer_pairs = self._get_layer_pairs()
        use_cross = "cross" in self.config.attention_mode

        for layer_idx in range(self.num_vlm_layers):
            vlm_layer, expert_layer, expert_layer_idx = layer_pairs[layer_idx]

            if (fill_kv_cache
                    or not use_cross
                    or (self.config.self_attn_every_n_layers > 0
                        and layer_idx % self.config.self_attn_every_n_layers == 0)):
                att_outputs, past_key_values = self._forward_attn_layer(
                    vlm_layer, expert_layer, inputs_embeds, layer_idx,
                    position_ids, attention_mask, batch_size,
                    past_key_values, use_cache, fill_kv_cache)
            else:
                att_outputs, past_key_values = self._forward_cross_attn_layer(
                    vlm_layer, expert_layer, inputs_embeds, layer_idx,
                    expert_layer_idx,
                    position_ids, attention_mask, batch_size,
                    past_key_values, use_cache, fill_kv_cache)

            # Apply o_proj, residual, MLP for each stream
            outputs_embeds = []
            start = 0
            for i, hidden_states in enumerate(inputs_embeds):
                layer = [vlm_layer, expert_layer][i]
                att_output = (att_outputs[i] if i < len(att_outputs)
                              else att_outputs[0])
                if hidden_states is not None:
                    if layer is None:
                        outputs_embeds.append(hidden_states)
                        continue
                    end = start + hidden_states.shape[1]
                    att_out = att_output[:, start:end]
                    out_emb = layer.self_attn.o_proj(att_out)
                    out_emb = out_emb + hidden_states
                    after_first_residual = out_emb
                    out_emb = layer.post_attention_layernorm(out_emb)
                    out_emb = layer.mlp(out_emb)
                    out_emb = out_emb + after_first_residual
                    outputs_embeds.append(out_emb)
                    start = end if len(att_outputs) == 1 else 0
                else:
                    outputs_embeds.append(None)

            inputs_embeds = outputs_embeds

        # Final norm
        models_norms = [self.text_model.norm, self.expert.norm]
        final_outputs = []
        for i, hidden_states in enumerate(inputs_embeds):
            if hidden_states is not None:
                final_outputs.append(models_norms[i](hidden_states))
            else:
                final_outputs.append(None)
        return final_outputs, past_key_values
