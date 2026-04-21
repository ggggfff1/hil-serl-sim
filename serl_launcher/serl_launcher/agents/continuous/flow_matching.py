"""Flow Matching Agent for continuous control.

Implements Conditional Flow Matching (CFM) for action chunk generation.
The agent learns a velocity field v(x_t, t, cond) that transports
a Gaussian noise distribution to the action distribution.

Training:
    x_t = t * noise + (1-t) * action  (interpolation, t ∈ [0, 1])
    u_t = noise - action              (target velocity)
    loss = MSE(v_pred, u_t)

Inference:
    Start from x_1 ~ N(0, I) and integrate v(x_t, t, cond) from t=1 to t=0.

References:
    - Lipman et al. "Flow Matching for Generative Modeling" (2023)
    - LeRobot FM Policy implementation
"""

from functools import partial
from typing import Any, Callable, Iterable, Optional, Tuple

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from einops import rearrange
from flax.core import FrozenDict

from serl_launcher.common.common import JaxRLTrainState, ModuleDict, nonpytree_field
from serl_launcher.common.typing import Batch, PRNGKey
from serl_launcher.networks.flow_matching_nets import FMConditionalUnet1d, FMMLPVelocityNet, FMRgbEncoder
from serl_launcher.utils.train_utils import _unpack
from serl_launcher.vision.data_augmentations import batched_random_crop


class FlowMatchingPolicy(nn.Module):
    """Flow Matching Policy Network.

    Encodes observations (images + state) end-to-end and predicts velocity field.
    Architecture matches lerobot FM:
      - Per-image FMRgbEncoder (ResNet18 + SpatialSoftmax), no stop_gradient
      - Raw state concatenation (no Dense projection, same as lerobot)
      - FMConditionalUnet1d velocity network

    Args:
        image_encoders: Dict[str, FMRgbEncoder] for each image key.
        velocity_net: FMConditionalUnet1d for velocity field prediction.
        action_dim: Dimension of action space.
        horizon: Number of actions in a chunk (chunk_size).
        image_keys: Ordered tuple of image observation keys.
        use_proprio: Whether to concatenate state observations.
        enable_stacking: Whether image observations have a stacking (T) dimension.
    """
    image_encoders: Any
    velocity_net: nn.Module
    action_dim: int
    horizon: int
    image_keys: tuple
    use_proprio: bool = True
    enable_stacking: bool = True
    freeze_encoder: bool = False  # stop_gradient after backbone, only train head

    @nn.compact
    def __call__(
        self,
        observations: FrozenDict,
        x_t: jnp.ndarray,
        time: jnp.ndarray,
        train: bool = False,
        global_cond: Optional[jnp.ndarray] = None,
        encode_only_mode: bool = False,
    ) -> jnp.ndarray:
        """Forward pass.

        Args:
            observations: dict with image keys and optionally "state".
            x_t: (B, horizon, action_dim) noisy trajectory.
            time: (B,) time values t ∈ [0, 1].
            train: Whether in training mode.
            global_cond: Optional pre-computed conditioning vector.  When
                provided, skips the (expensive) image encoding step.  Pass
                this together with encode_only_mode=False for fast Euler loops.
            encode_only_mode: If True, encode observations and return the
                global_cond vector directly — velocity_net is not called.
                Used to cache conditioning once before the Euler loop.

        Returns:
            If encode_only_mode=True: (B, D_cond) global conditioning vector.
            Otherwise: (B, horizon, action_dim) predicted velocity.
        """
        if global_cond is None:
            global_cond = self._encode_obs(observations, train=train)
        if encode_only_mode:
            return global_cond
        return self.velocity_net(x_t, time, global_cond, train=train)

    def _encode_obs(self, observations: FrozenDict, train: bool = False) -> jnp.ndarray:
        """Build global conditioning vector from observations (lerobot style).

        Concatenates [raw_state, img_feat_0, img_feat_1, ...] without any Dense
        projection on state, matching lerobot's _prepare_global_conditioning.
        No stop_gradient — backbone is trained end-to-end.
        """
        parts = []

        # Detect if observations have a batch dimension by looking at first image.
        # Single sample: (H, W, C) → 3D.  Batched: (B, H, W, C) or (B, T, H, W, C) → 4D+.
        first_img = observations[self.image_keys[0]]
        is_batched = len(first_img.shape) >= 4

        # State (proprio): raw concatenation like lerobot (no Dense projection)
        if self.use_proprio and "state" in observations:
            state = observations["state"]
            if self.enable_stacking:
                if len(state.shape) == 3:    # (B, T, state_dim) batched stacked
                    state = rearrange(state, "B T C -> B (T C)")
                elif len(state.shape) == 2 and not is_batched:
                    # (T, state_dim) single stacked sample — flatten only when single obs
                    state = rearrange(state, "T C -> (T C)")
                # (B, state_dim) batched flat → left as-is
            parts.append(state)

        # Image features
        for image_key in self.image_keys:
            img = observations[image_key]
            # Handle frame stacking in images
            if self.enable_stacking:
                if len(img.shape) == 5:      # (B, T, H, W, C) batched stacked
                    img = rearrange(img, "B T H W C -> B H W (T C)")
                elif len(img.shape) == 4 and not is_batched:
                    # (T, H, W, C) single stacked sample
                    img = rearrange(img, "T H W C -> H W (T C)")
                # (B, H, W, C) batched flat → left as-is
            feat = self.image_encoders[image_key](img, train=train)
            # Optionally freeze backbone: stop gradient so only UNet is updated
            if self.freeze_encoder:
                feat = jax.lax.stop_gradient(feat)
            parts.append(feat)

        return jnp.concatenate(parts, axis=-1)


class FlowMatchingAgent(flax.struct.PyTreeNode):
    """Flow Matching Agent for action chunk generation.
    
    Uses Conditional Flow Matching to learn a generative model over
    action trajectories conditioned on observations.
    """
    state: JaxRLTrainState
    config: dict = nonpytree_field()

    def data_augmentation_fn(self, rng, observations):
        for pixel_key in self.config["image_keys"]:
            observations = observations.copy(
                add_or_replace={
                    pixel_key: batched_random_crop(
                        observations[pixel_key], rng, padding=4, num_batch_dims=2
                    )
                }
            )
        return observations

    @partial(jax.jit, static_argnames="pmap_axis")
    def update(self, batch: Batch, pmap_axis: str = None):
        """Update the agent with Flow Matching loss.
        
        Expected batch keys:
        - observations: (batch, ...)
        - action_chunks: (batch, horizon, action_dim)
        - chunk_valid: (batch, horizon) - 1.0 if valid, 0.0 if padding
        """
        if self.config["image_keys"][0] not in batch["observations"]:
            batch = _unpack(batch)

        rng, aug_rng = jax.random.split(self.state.rng)
        if self.config.get("augmentation_function") is not None:
            batch = self.config["augmentation_function"](batch, aug_rng)

        def loss_fn(params, rng):
            rng, noise_key, time_key, dropout_key = jax.random.split(rng, 4)
            
            # Target action trajectory
            trajectory = batch["action_chunks"]  # (B, horizon, action_dim)
            batch_size = trajectory.shape[0]
            
            # Sample noise and time
            noise = jax.random.normal(noise_key, trajectory.shape)
            epsilon = 1e-5
            t = jax.random.uniform(time_key, (batch_size,), minval=epsilon, maxval=1.0)
            
            # Flow Matching interpolation (PI05-consistent)
            # x_t = t * noise + (1-t) * trajectory
            t_expanded = t[:, None, None]  # (B, 1, 1)
            x_t = t_expanded * noise + (1.0 - t_expanded) * trajectory
            
            # Target velocity: u_t = noise - trajectory
            u_t = noise - trajectory
            
            # Predict velocity
            v_pred = self.state.apply_fn(
                {"params": params},
                batch["observations"],
                x_t,
                t,
                train=True,
                rngs={"dropout": dropout_key},
                name="actor",
            )
            
            # MSE loss
            loss = (v_pred - u_t) ** 2  # (B, horizon, action_dim)
            
            # Apply valid mask if do_mask_loss_for_padding is True
            if self.config.get("do_mask_loss_for_padding", False):
                valid = batch["chunk_valid"]  # (B, horizon)
                loss = loss * valid[:, :, None]  # Broadcast to action_dim
            
            # Reduce: mean over all dimensions
            fm_loss = loss.mean()
            
            # Per-position loss for logging
            per_pos_loss = loss.mean(axis=(0, 2))  # (horizon,)
            
            return fm_loss, {
                "fm_loss": fm_loss,
                "loss_pos_0": per_pos_loss[0] if len(per_pos_loss) > 0 else 0.0,
                "loss_pos_mid": per_pos_loss[len(per_pos_loss)//2] if len(per_pos_loss) > 1 else 0.0,
                "loss_pos_last": per_pos_loss[-1] if len(per_pos_loss) > 0 else 0.0,
            }

        new_state, info = self.state.apply_loss_fns(
            loss_fn, pmap_axis=pmap_axis, has_aux=True
        )

        # EMA update (store EMA in target_params)
        if self.config.get("use_ema", False) and new_state.target_params is not None:
            ema_power = self.config.get("ema_power", 0.75)
            tau = 1.0 - ema_power
            new_state = new_state.target_update(tau=tau)

        return self.replace(state=new_state), info

    @partial(jax.jit, static_argnames=("num_inference_steps",))
    def sample_actions(
        self,
        observations: np.ndarray,
        *,
        seed: Optional[PRNGKey] = None,
        argmax: bool = True,  # Ignored - FM is stochastic by default
        num_inference_steps: int = None,
        **kwargs,  # Accept but ignore extra kwargs
    ) -> jnp.ndarray:
        """Generate action chunks via ODE integration.
        
        Args:
            observations: Current observation.
            seed: Random key for sampling.
            argmax: Ignored (FM inference is stochastic).
            num_inference_steps: Number of Euler steps (default from config).
            **kwargs: Additional kwargs (ignored).
            
        Returns:
            Action chunks of shape (horizon, action_dim) for single obs,
            or (batch, horizon, action_dim) for batched obs.
        """
        if seed is None:
            # Low-priority footgun: this falls back to self.state.rng, but the
            # key is not advanced or written back. Repeated calls can therefore
            # reuse the same PRNG key and become unintentionally deterministic
            # for identical inputs unless callers provide a fresh seed.
            seed = self.state.rng
        
        steps = (
            num_inference_steps
            if num_inference_steps is not None
            else self.config.get("num_inference_steps", 10)
        )
        return self._sample_euler(observations, seed, steps)

    def _sample_euler(
        self,
        observations: np.ndarray,
        rng: PRNGKey,
        num_steps: int,
    ) -> jnp.ndarray:
        """Euler integration from t=1 (noise) to t=0 (action).

        Two key optimisations over the naïve loop:
          1. Encode observations ONCE before the loop — the ResNet18 backbone
             runs only once instead of num_steps times.
          2. Use jax.lax.scan instead of a Python for-loop — the loop body is
             compiled once, producing a smaller XLA graph and lower JIT overhead.
        """
        horizon = self.config["horizon"]
        action_dim = self.config["action_dim"]

        first_key = self.config["image_keys"][0]
        first_img_shape = observations[first_key].shape
        single_obs = len(first_img_shape) <= 3  # (H, W, C) — no batch dim

        if single_obs:
            obs_batched = jax.tree_util.tree_map(
                lambda v: jnp.asarray(v)[None], observations
            )
            batch_size = 1
        else:
            obs_batched = observations
            batch_size = first_img_shape[0]

        # Sampling starts from Gaussian noise, so reusing the same fallback RNG
        # here can replay the full trajectory exactly for identical observations.
        x_t = jax.random.normal(rng, (batch_size, horizon, action_dim))

        params = (
            self.state.target_params
            if self.config.get("use_ema", False) and self.state.target_params is not None
            else self.state.params
        )

        # ── Optimisation 1: encode observations once ──────────────────────────
        # Pass dummy x_t / time — they are ignored when encode_only_mode=True.
        global_cond = self.state.apply_fn(
            {"params": params},
            obs_batched,
            jnp.zeros((batch_size, horizon, action_dim)),  # dummy, unused
            jnp.zeros((batch_size,)),                      # dummy, unused
            train=False,
            encode_only_mode=True,
            name="actor",
        )

        dt = -1.0 / num_steps

        # ── Optimisation 2: jax.lax.scan instead of Python for-loop ──────────
        # step_idx ∈ [0, num_steps-1] as float so t_val stays differentiable.
        def euler_step(x_carry, step_idx):
            t_val = 1.0 + step_idx * dt   # 1.0 → dt  (descending)
            time = jnp.full((batch_size,), t_val)
            v_t = self.state.apply_fn(
                {"params": params},
                obs_batched,        # passed but not re-encoded (global_cond given)
                x_carry,
                time,
                train=False,
                global_cond=global_cond,
                name="actor",
            )
            return x_carry + dt * v_t, None

        x_t, _ = jax.lax.scan(
            euler_step, x_t, jnp.arange(num_steps, dtype=jnp.float32)
        )

        if self.config.get("clip_sample", False):
            clip_range = self.config.get("clip_sample_range", 1.0)
            x_t = jnp.clip(x_t, -clip_range, clip_range)

        if single_obs:
            x_t = x_t[0]

        return x_t

    @jax.jit
    def get_debug_metrics(self, batch, **kwargs):
        """Get debug metrics for evaluation."""
        rng = self.state.rng
        rng, key = jax.random.split(rng)
        
        # Generate samples
        pred_chunks = self.sample_actions(
            batch["observations"],
            seed=key,
            num_inference_steps=self.config.get("num_inference_steps", 10),
        )
        
        target_chunks = batch["action_chunks"]
        valid = batch["chunk_valid"]
        
        # Compute MSE for evaluation
        sq_error = ((pred_chunks - target_chunks) ** 2).sum(axis=-1)
        masked_error = sq_error * valid
        
        return {
            "mse": masked_error.sum() / jnp.maximum(valid.sum(), 1.0),
            "pred_actions": pred_chunks[:, 0, :],  # First action of each chunk
        }

    @classmethod
    def create(
        cls,
        rng: PRNGKey,
        observations: FrozenDict,
        actions: jnp.ndarray,
        # Chunk settings
        horizon: int = 16,  # chunk_size
        # Model architecture
        encoder_type: str = "resnet18-spatial-softmax",
        image_keys: Iterable[str] = ("image",),
        use_proprio: bool = False,
        # Velocity network selection
        velocity_net_type: str = "unet",  # "unet" or "mlp"
        # UNet architecture (used when velocity_net_type="unet")
        down_dims: Tuple[int, ...] = (256, 512, 1024),
        kernel_size: int = 5,
        n_groups: int = 8,
        time_embed_dim: int = 256,
        use_film_scale_modulation: bool = False,
        # MLP architecture (used when velocity_net_type="mlp")
        mlp_hidden_dims: Tuple[int, ...] = (256, 256, 256),
        mlp_time_embed_dim: int = 256,
        # Training settings
        do_mask_loss_for_padding: bool = False,
        clip_sample: bool = True,
        clip_sample_range: float = 1.0,
        use_ema: bool = True,
        ema_power: float = 0.75,
        backbone_lr_scale: float = 0.1,
        freeze_encoder: bool = False,  # stop_gradient at encoder output (no backbone grads)
        # Inference settings
        num_inference_steps: int = 10,
        # Optimizer
        optimizer_lr: float = 3e-4,
        optimizer_betas: Tuple[float, float] = (0.95, 0.999),
        optimizer_eps: float = 1e-8,
        optimizer_weight_decay: float = 1e-4,
        augmentation_function: Optional[Callable] = None,
        # RTC interface (reserved for future extension)
        rtc_config: Optional[dict] = None,
    ):
        """Create a FlowMatchingAgent.
        
        Args:
            rng: Random key.
            observations: Sample observation for initialization.
            actions: Sample action for getting action_dim.
            horizon: Number of actions in each chunk (chunk_size).
            encoder_type: Type of visual encoder.
            image_keys: Keys for image observations.
            use_proprio: Whether to use proprioceptive features.
            down_dims: Feature dimensions for UNet downsampling stages.
            kernel_size: Convolutional kernel size.
            n_groups: Number of groups for GroupNorm.
            time_embed_dim: Dimension of time embedding.
            use_film_scale_modulation: Whether to use FiLM scale modulation.
            do_mask_loss_for_padding: Whether to mask loss for padded actions.
            num_inference_steps: Number of Euler integration steps.
            learning_rate: Learning rate for optimizer.
            augmentation_function: Optional data augmentation function.
            rtc_config: Reserved for Real-Time Chunking configuration.
        """
        action_dim = actions.shape[-1]

        # Build per-image encoders: ResNet18 (pre_pooling=False, no stop_gradient)
        # + SpatialSoftmax → Dense + ReLU, matching lerobot's FMRgbEncoder exactly.
        if encoder_type == "resnet18-spatial-softmax":
            from serl_launcher.vision.resnet_v1 import ResNetEncoder, ResNetBlock
            image_encoders = {
                image_key: FMRgbEncoder(
                    backbone=ResNetEncoder(
                        stage_sizes=(2, 2, 2, 2),
                        block_cls=ResNetBlock,
                        # pre_pooling=False: no stop_gradient, returns raw feature map
                        pre_pooling=False,
                        pooling_method="none",
                        name=f"backbone_{image_key}",
                    ),
                    num_keypoints=32,
                )
                for image_key in image_keys
            }
        elif encoder_type == "resnet10-spatial-softmax":
            from serl_launcher.vision.resnet_v1 import ResNetEncoder, ResNetBlock
            image_encoders = {
                image_key: FMRgbEncoder(
                    backbone=ResNetEncoder(
                        stage_sizes=(1, 1, 1, 1),  # ResNet10: 4 stages × 1 block
                        block_cls=ResNetBlock,
                        pre_pooling=False,
                        pooling_method="none",
                        name=f"backbone_{image_key}",
                    ),
                    num_keypoints=32,
                )
                for image_key in image_keys
            }
        elif encoder_type == "mobilenetv2-spatial-softmax":
            from serl_launcher.vision.mobilenet_v2 import MobileNetV2Encoder
            image_encoders = {
                image_key: FMRgbEncoder(
                    backbone=MobileNetV2Encoder(
                        name=f"backbone_{image_key}",
                    ),
                    num_keypoints=32,
                )
                for image_key in image_keys
            }
        else:
            raise NotImplementedError(f"Unknown encoder type: {encoder_type}")

        # Build velocity network (UNet or MLP)
        if velocity_net_type == "mlp":
            print("Using MLP")
            velocity_net = FMMLPVelocityNet(
                action_dim=action_dim,
                horizon=horizon,
                hidden_dims=mlp_hidden_dims,
                time_embed_dim=mlp_time_embed_dim,
                use_layer_norm=True,
            )
        else:  # "unet"
            velocity_net = FMConditionalUnet1d(
                action_dim=action_dim,
                down_dims=down_dims,
                kernel_size=kernel_size,
                n_groups=n_groups,
                time_embed_dim=time_embed_dim,
                use_film_scale_modulation=use_film_scale_modulation,
            )

        # Build policy: direct encoding (no EncodingWrapper), raw state concat
        networks = {
            "actor": FlowMatchingPolicy(
                image_encoders=image_encoders,
                velocity_net=velocity_net,
                action_dim=action_dim,
                horizon=horizon,
                image_keys=tuple(image_keys),
                use_proprio=use_proprio,
                enable_stacking=True,
                freeze_encoder=freeze_encoder,
            )
        }

        model_def = ModuleDict(networks)
        
        # Optimizer (match lerobot defaults)
        base_tx = optax.adamw(
            optimizer_lr,
            b1=optimizer_betas[0],
            b2=optimizer_betas[1],
            eps=optimizer_eps,
            weight_decay=optimizer_weight_decay,
        )

        if backbone_lr_scale != 1.0:
            from flax.traverse_util import flatten_dict, unflatten_dict

            def label_params(params):
                flat = flatten_dict(params, sep="/")
                labels = {}
                for k in flat:
                    labels[k] = "backbone" if "backbone_" in k else "default"
                return unflatten_dict(labels, sep="/")

            tx = optax.multi_transform(
                {
                    "default": base_tx,
                    "backbone": optax.adamw(
                        optimizer_lr * backbone_lr_scale,
                        b1=optimizer_betas[0],
                        b2=optimizer_betas[1],
                        eps=optimizer_eps,
                        weight_decay=optimizer_weight_decay,
                    ),
                },
                label_params,
            )
        else:
            tx = base_tx

        # Initialize with dummy inputs
        rng, init_rng, noise_rng = jax.random.split(rng, 3)
        
        # Create dummy inputs for initialization
        batch_size = 1
        dummy_x_t = jnp.zeros((batch_size, horizon, action_dim))
        dummy_time = jnp.zeros((batch_size,))
        
        params = model_def.init(
            init_rng,
            actor=[observations, dummy_x_t, dummy_time],
        )["params"]

        rng, create_rng = jax.random.split(rng)
        state = JaxRLTrainState.create(
            apply_fn=model_def.apply,
            params=params,
            txs=tx,
            target_params=params if use_ema else None,
            rng=create_rng,
        )
        
        config = dict(
            image_keys=image_keys,
            augmentation_function=augmentation_function,
            horizon=horizon,
            action_dim=action_dim,
            do_mask_loss_for_padding=do_mask_loss_for_padding,
            num_inference_steps=num_inference_steps,
            clip_sample=clip_sample,
            clip_sample_range=clip_sample_range,
            use_ema=use_ema,
            ema_power=ema_power,
            backbone_lr_scale=backbone_lr_scale,
            # Velocity net config for reference
            velocity_net_type=velocity_net_type,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            time_embed_dim=time_embed_dim,
            use_film_scale_modulation=use_film_scale_modulation,
            mlp_hidden_dims=mlp_hidden_dims,
            mlp_time_embed_dim=mlp_time_embed_dim,
            # RTC config (reserved)
            rtc_config=rtc_config,
        )

        agent = cls(state, config)

        return agent
