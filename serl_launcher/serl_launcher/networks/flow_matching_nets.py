"""Flow Matching Networks for velocity field prediction.

Implements 1D UNet architecture for predicting velocity field v(x_t, t, cond)
in Conditional Flow Matching. Architecture follows lerobot's FM implementation.

Tensor layout: (B, T, C) channels-last throughout (Flax-native NWC format).
This is equivalent to lerobot's (B, C, T) channels-first PyTorch implementation
after transposing — the learned weights and computation are identical.
"""

import math
from typing import Optional, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from serl_launcher.common.common import default_init
from serl_launcher.vision.resnet_v1 import SpatialSoftmax


def mish(x):
    """Mish activation: x * tanh(softplus(x))"""
    return x * jnp.tanh(jax.nn.softplus(x))


class FMRgbEncoder(nn.Module):
    """ResNet18 + SpatialSoftmax encoder (lerobot-compatible).

    backbone: ResNetEncoder with pre_pooling=False, pooling_method='none'
    1×1 conv → SpatialSoftmax → Dense + ReLU, matching lerobot FMRgbEncoder.
    """
    backbone: nn.Module
    num_keypoints: int = 32
    softmax_temperature: float = 1.0

    @nn.compact
    def __call__(self, x: jnp.ndarray, train: bool = True) -> jnp.ndarray:
        feats = self.backbone(x, train=train)  # (B, H, W, C) or (H, W, C)
        height = feats.shape[-3]
        width = feats.shape[-2]

        # 1×1 conv to num_keypoints channels (same as lerobot SpatialSoftmax.nets)
        feats = nn.Conv(
            features=self.num_keypoints,
            kernel_size=(1, 1),
            kernel_init=default_init(),
            name="keypoint_conv",
        )(feats)

        # Spatial softmax → (B, 2*num_keypoints) or (2*num_keypoints,)
        pos_x, pos_y = jnp.meshgrid(
            jnp.linspace(-1.0, 1.0, height), jnp.linspace(-1.0, 1.0, width)
        )
        pos_x = pos_x.reshape(height * width)
        pos_y = pos_y.reshape(height * width)
        keypoints = SpatialSoftmax(
            height, width, self.num_keypoints, pos_x, pos_y, self.softmax_temperature
        )(feats)

        # Dense + ReLU (lerobot FMRgbEncoder.out + relu)
        out = nn.Dense(self.num_keypoints * 2, kernel_init=default_init())(keypoints)
        return nn.relu(out)


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for continuous time t ∈ [0, 1]."""
    dim: int

    @nn.compact
    def __call__(self, t: jnp.ndarray) -> jnp.ndarray:
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = jnp.exp(jnp.arange(half_dim) * -emb)
        emb = t[:, None] * emb[None, :] * 1000.0
        return jnp.concatenate([jnp.sin(emb), jnp.cos(emb)], axis=-1)


class Conv1dBlock(nn.Module):
    """Conv1d → GroupNorm → Mish.  Input/output: (B, T, C) channels-last."""
    out_channels: int
    kernel_size: int = 3
    n_groups: int = 8

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # x: (B, T, C_in)
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size,),
            padding="SAME",
            kernel_init=default_init(),
        )(x)
        # GroupNorm: default reduction_axes covers T within each group
        x = nn.GroupNorm(num_groups=self.n_groups)(x)
        return mish(x)


class ConditionalResidualBlock1d(nn.Module):
    """ResNet-style 1D conv block with FiLM conditioning.

    Input/output: (B, T, C) channels-last.
    Matches lerobot's FMConditionalResidualBlock1d.
    """
    out_channels: int
    cond_dim: int
    kernel_size: int = 3
    n_groups: int = 8
    use_film_scale_modulation: bool = False

    @nn.compact
    def __call__(self, x: jnp.ndarray, cond: jnp.ndarray) -> jnp.ndarray:
        # x: (B, T, C_in),  cond: (B, cond_dim)
        in_channels = x.shape[-1]

        out = Conv1dBlock(
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            n_groups=self.n_groups,
        )(x)

        # FiLM: project cond → scale+bias or bias only
        cond_channels = self.out_channels * 2 if self.use_film_scale_modulation else self.out_channels
        cond_embed = mish(cond)
        cond_embed = nn.Dense(cond_channels, kernel_init=default_init())(cond_embed)
        cond_embed = cond_embed[:, None, :]  # (B, 1, cond_channels) — broadcast over T

        if self.use_film_scale_modulation:
            scale = cond_embed[:, :, :self.out_channels]
            bias = cond_embed[:, :, self.out_channels:]
            out = scale * out + bias
        else:
            out = out + cond_embed

        out = Conv1dBlock(
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            n_groups=self.n_groups,
        )(out)

        # Residual projection
        if in_channels != self.out_channels:
            residual = nn.Conv(
                features=self.out_channels,
                kernel_size=(1,),
                kernel_init=default_init(),
            )(x)
        else:
            residual = x

        return out + residual


class Downsample1d(nn.Module):
    """Stride-2 Conv1d for 2× downsampling. (B, T, C) → (B, T//2, out_channels)."""
    out_channels: int

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return nn.Conv(
            features=self.out_channels,
            kernel_size=(3,),
            strides=(2,),
            padding="SAME",
            kernel_init=default_init(),
        )(x)


class Upsample1d(nn.Module):
    """Stride-2 ConvTranspose1d for 2× upsampling. (B, T, C) → (B, 2T, out_channels)."""
    out_channels: int

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(4,),
            strides=(2,),
            padding="SAME",
            kernel_init=default_init(),
        )(x)


class FMConditionalUnet1d(nn.Module):
    """1D UNet for velocity field prediction in Flow Matching.

    Public interface: (B, T, action_dim) channels-last.
    Architecture follows lerobot's FMConditionalUnet1d exactly:
      SinusoidalPosEmb → MLP → concat with global_cond → FiLM conditioning
      Encoder: N × (2× ConditionalResidualBlock1d + Downsample1d)
      Middle:  2× ConditionalResidualBlock1d
      Decoder: N × (skip-cat + 2× ConditionalResidualBlock1d + Upsample1d)
      Final:   Conv1dBlock + Conv(action_dim)

    Args:
        action_dim: Dimension of action space.
        down_dims: Feature channels for each encoder stage.
        kernel_size: Conv kernel size.
        n_groups: Groups for GroupNorm.
        time_embed_dim: Time embedding dimension.
        use_film_scale_modulation: Whether to use scale+bias FiLM (default False).
    """
    action_dim: int
    down_dims: Tuple[int, ...] = (256, 512, 1024)
    kernel_size: int = 5
    n_groups: int = 8
    time_embed_dim: int = 256
    use_film_scale_modulation: bool = False

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        time: jnp.ndarray,
        global_cond: jnp.ndarray,
        train: bool = False,
    ) -> jnp.ndarray:
        """
        Args:
            x: (B, T, action_dim) noisy trajectory.
            time: (B,) t ∈ [0, 1].
            global_cond: (B, global_cond_dim) observation conditioning.
        Returns:
            (B, T, action_dim) predicted velocity.
        """
        # ── Time embedding ────────────────────────────────────────────────
        te = SinusoidalPosEmb(dim=self.time_embed_dim)(time)
        te = nn.Dense(self.time_embed_dim * 4, kernel_init=default_init())(te)
        te = mish(te)
        te = nn.Dense(self.time_embed_dim, kernel_init=default_init())(te)

        # Global conditioning = time_emb ‖ obs_features
        cond = jnp.concatenate([te, global_cond], axis=-1)  # (B, cond_dim)

        res_kwargs = dict(
            cond_dim=cond.shape[-1],
            kernel_size=self.kernel_size,
            n_groups=self.n_groups,
            use_film_scale_modulation=self.use_film_scale_modulation,
        )

        # in_out: channel plan for encoder stages
        in_out = [(self.action_dim, self.down_dims[0])] + list(
            zip(self.down_dims[:-1], self.down_dims[1:])
        )

        h = x  # (B, T, action_dim)

        # ── Encoder ───────────────────────────────────────────────────────
        skips = []
        for i, (dim_in, dim_out) in enumerate(in_out):
            is_last = i >= len(in_out) - 1
            h = ConditionalResidualBlock1d(out_channels=dim_out, **res_kwargs)(h, cond)
            h = ConditionalResidualBlock1d(out_channels=dim_out, **res_kwargs)(h, cond)
            skips.append(h)
            if not is_last:
                h = Downsample1d(out_channels=dim_out)(h)

        # ── Middle ────────────────────────────────────────────────────────
        h = ConditionalResidualBlock1d(out_channels=self.down_dims[-1], **res_kwargs)(h, cond)
        h = ConditionalResidualBlock1d(out_channels=self.down_dims[-1], **res_kwargs)(h, cond)

        # ── Decoder ───────────────────────────────────────────────────────
        for i, (dim_out, dim_in) in enumerate(reversed(in_out[1:])):
            is_last = i >= (len(in_out) - 1)
            skip = skips.pop()
            h = jnp.concatenate([h, skip], axis=-1)  # cat on channel dim (last)
            h = ConditionalResidualBlock1d(out_channels=dim_out, **res_kwargs)(h, cond)
            h = ConditionalResidualBlock1d(out_channels=dim_out, **res_kwargs)(h, cond)
            if not is_last:
                h = Upsample1d(out_channels=dim_out)(h)

        # ── Final conv ────────────────────────────────────────────────────
        h = Conv1dBlock(
            out_channels=self.down_dims[0],
            kernel_size=self.kernel_size,
            n_groups=self.n_groups,
        )(h)
        h = nn.Conv(
            features=self.action_dim,
            kernel_size=(1,),
            kernel_init=default_init(),
        )(h)

        return h  # (B, T, action_dim)


class FMMLPVelocityNet(nn.Module):
    """Lightweight MLP-based velocity field for Flow Matching.

    Inspired by QC's ActorVectorField:
      [flat_action, time_embed, global_cond] → MLP → (B, T, A)

    ~10x faster than UNet during training because there are no convolutions,
    GroupNorm, or up/down-sampling blocks — just Dense + LayerNorm + GELU.

    Args:
        action_dim: Per-step action dimension.
        horizon:    Number of action steps in each chunk (T).
        hidden_dims: MLP hidden layer widths. Default (512,512,512,512) matches QC.
        time_embed_dim: Sinusoidal time-embedding dimension.
        use_layer_norm: Apply LayerNorm after each hidden layer (like QC's layer_norm).
    """
    action_dim: int
    horizon: int
    hidden_dims: Tuple[int, ...] = (256, 256, 256)
    time_embed_dim: int = 256
    use_layer_norm: bool = True

    @nn.compact
    def __call__(
        self,
        x_t: jnp.ndarray,      # (B, T, A)
        time: jnp.ndarray,     # (B,)
        global_cond: jnp.ndarray,  # (B, D_cond)
        train: bool = False,
    ) -> jnp.ndarray:
        B = x_t.shape[0]

        # Flatten action chunk: (B, T, A) → (B, T*A)
        flat_action = x_t.reshape(B, -1)

        # Sinusoidal time embedding → 2-layer MLP (matches UNet's time embedding)
        t_emb = SinusoidalPosEmb(self.time_embed_dim)(time)   # (B, D_time)
        t_emb = nn.Dense(self.time_embed_dim * 2)(t_emb)
        t_emb = mish(t_emb)
        t_emb = nn.Dense(self.time_embed_dim)(t_emb)           # (B, D_time)

        # Concatenate all conditioning signals
        x = jnp.concatenate([flat_action, t_emb, global_cond], axis=-1)

        # MLP body
        for d in self.hidden_dims:
            x = nn.Dense(d)(x)
            if self.use_layer_norm:
                x = nn.LayerNorm()(x)
            x = nn.gelu(x)

        # Output projection → flat velocity
        x = nn.Dense(self.horizon * self.action_dim)(x)

        return x.reshape(B, self.horizon, self.action_dim)
