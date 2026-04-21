"""Action Chunking Flow Q-Learning (ACFQL) Agent.

Combines Flow Matching policy with Q-learning for action chunk generation.
Architecture:
- Shared encoder (ResNet10 + SpatialSoftmax) for all components
- actor_bc_flow: Multi-step flow matching velocity network (for BC loss)
- actor_onestep_flow: One-step flow network (distilled from bc_flow, used for fast inference)
- critic: Q-network with stop_gradient on encoder (to avoid gradient conflict)

Training losses:
- BC Flow Loss: Flow matching loss on demonstration data
- Distillation Loss: MSE between multi-step flow output and one-step output
- Q Loss: Maximize Q-value for one-step actor actions
- Critic Loss: TD learning for Q-network

Key design: Shared encoder with stop_gradient for critic
- Only one encoder (~200MB), encoder is updated ONLY by actor losses
- Critic receives stop_gradient features, avoiding gradient conflict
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
from serl_launcher.networks.flow_matching_nets import (
    FMConditionalUnet1d, 
    FMMLPVelocityNet, 
    FMRgbEncoder,
    SinusoidalPosEmb,
    mish,
)
from serl_launcher.networks.mlp import MLP
from serl_launcher.utils.train_utils import _unpack
from serl_launcher.vision.data_augmentations import batched_random_crop


class ACFQLEncoder(nn.Module):
    """Shared encoder for ACFQL agent.
    
    Encodes observations (images + state) into a global conditioning vector.
    Used by both actor (with gradients) and critic (with stop_gradient).
    """
    image_encoders: Any  # Dict[str, FMRgbEncoder]
    image_keys: tuple
    use_proprio: bool = True
    enable_stacking: bool = True

    @nn.compact
    def __call__(
        self, 
        observations: FrozenDict, 
        train: bool = False,
        stop_gradient: bool = False,
    ) -> jnp.ndarray:
        """Encode observations into global conditioning vector.
        
        Args:
            observations: Dict with image keys and optionally "state".
            train: Whether in training mode.
            stop_gradient: If True, stop gradient after encoding (for critic).
            
        Returns:
            (B, D_cond) global conditioning vector.
        """
        parts = []

        first_img = observations[self.image_keys[0]]
        is_batched = len(first_img.shape) >= 4

        if self.use_proprio and "state" in observations:
            state = observations["state"]
            if self.enable_stacking:
                if len(state.shape) == 3:
                    state = rearrange(state, "B T C -> B (T C)")
                elif len(state.shape) == 2 and not is_batched:
                    state = rearrange(state, "T C -> (T C)")
            parts.append(state)

        for image_key in self.image_keys:
            img = observations[image_key]
            if self.enable_stacking:
                if len(img.shape) == 5:
                    img = rearrange(img, "B T H W C -> B H W (T C)")
                elif len(img.shape) == 4 and not is_batched:
                    img = rearrange(img, "T H W C -> H W (T C)")
            feat = self.image_encoders[image_key](img, train=train)
            parts.append(feat)

        global_cond = jnp.concatenate(parts, axis=-1)
        
        if stop_gradient:
            global_cond = jax.lax.stop_gradient(global_cond)
            
        return global_cond


class ACFQLVelocityNet(nn.Module):
    """Velocity field network wrapper for ACFQL.
    
    Wraps the underlying velocity network (UNet or MLP) and handles
    the encoder output as conditioning.
    """
    velocity_net: nn.Module
    
    @nn.compact
    def __call__(
        self,
        global_cond: jnp.ndarray,
        x_t: jnp.ndarray,
        time: jnp.ndarray,
        train: bool = False,
    ) -> jnp.ndarray:
        """Predict velocity field.
        
        Args:
            global_cond: (B, D_cond) conditioning from encoder.
            x_t: (B, T, A) noisy action trajectory.
            time: (B,) time values t ∈ [0, 1].
            
        Returns:
            (B, T, A) predicted velocity.
        """
        return self.velocity_net(x_t, time, global_cond, train=train)


class ACFQLOnestepNet(nn.Module):
    """One-step flow network for fast inference.
    
    Takes noise and conditioning, directly outputs actions without iteration.
    Structure similar to velocity net but without time conditioning.
    """
    action_dim: int
    horizon: int
    hidden_dims: Tuple[int, ...] = (512, 512, 512, 512)
    use_layer_norm: bool = True

    @nn.compact
    def __call__(
        self,
        global_cond: jnp.ndarray,
        noise: jnp.ndarray,
        train: bool = False,
    ) -> jnp.ndarray:
        """Directly predict actions from noise and conditioning.
        
        Args:
            global_cond: (B, D_cond) conditioning from encoder.
            noise: (B, T, A) or (B, T*A) noise input.
            
        Returns:
            (B, T, A) predicted actions.
        """
        B = global_cond.shape[0]
        
        if len(noise.shape) == 3:
            flat_noise = noise.reshape(B, -1)
        else:
            flat_noise = noise
            
        x = jnp.concatenate([flat_noise, global_cond], axis=-1)
        
        for d in self.hidden_dims:
            x = nn.Dense(d)(x)
            if self.use_layer_norm:
                x = nn.LayerNorm()(x)
            x = nn.gelu(x)
        
        x = nn.Dense(self.horizon * self.action_dim)(x)
        return x.reshape(B, self.horizon, self.action_dim)


class ACFQLCritic(nn.Module):
    """Q-network for ACFQL.
    
    Takes encoder output (with stop_gradient) and flattened action chunk,
    outputs Q-value.
    """
    hidden_dims: Tuple[int, ...] = (512, 512, 512)
    num_qs: int = 2
    use_layer_norm: bool = True
    
    def setup(self):
        self.q_nets = [
            MLP(
                hidden_dims=(*self.hidden_dims, 1),
                activations=nn.gelu,
                activate_final=False,
                use_layer_norm=self.use_layer_norm,
            )
            for _ in range(self.num_qs)
        ]
    
    @nn.compact
    def __call__(
        self,
        global_cond: jnp.ndarray,
        actions: jnp.ndarray,
        train: bool = False,
    ) -> jnp.ndarray:
        """Compute Q-values.
        
        Args:
            global_cond: (B, D_cond) conditioning (should be stop_gradient).
            actions: (B, T, A) or (B, T*A) action chunk.
            
        Returns:
            (num_qs, B) Q-values from each ensemble member.
        """
        B = global_cond.shape[0]
        
        if len(actions.shape) == 3:
            flat_actions = actions.reshape(B, -1)
        else:
            flat_actions = actions
            
        inputs = jnp.concatenate([global_cond, flat_actions], axis=-1)
        
        qs = []
        for i, q_net in enumerate(self.q_nets):
            q = q_net(inputs, train=train)
            qs.append(q.squeeze(-1))
            
        return jnp.stack(qs, axis=0)


class ACFQLAgent(flax.struct.PyTreeNode):
    """Action Chunking Flow Q-Learning Agent.
    
    Combines Flow Matching with Q-learning for action chunk generation.
    Uses shared encoder with stop_gradient for critic.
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

    def _encode_obs(self, observations, params=None, train=False, stop_gradient=False):
        """Encode observations using the shared encoder."""
        if params is None:
            params = self.state.params
        return self.state.apply_fn(
            {"params": params},
            observations,
            train=train,
            stop_gradient=stop_gradient,
            name="encoder",
        )

    def _bc_flow_forward(self, global_cond, x_t, time, params=None, train=False):
        """Forward pass through BC flow velocity network."""
        if params is None:
            params = self.state.params
        return self.state.apply_fn(
            {"params": params},
            global_cond,
            x_t,
            time,
            train=train,
            name="actor_bc_flow",
        )

    def _onestep_forward(self, global_cond, noise, params=None, train=False):
        """Forward pass through one-step flow network."""
        if params is None:
            params = self.state.params
        return self.state.apply_fn(
            {"params": params},
            global_cond,
            noise,
            train=train,
            name="actor_onestep",
        )

    def _critic_forward(self, global_cond, actions, params=None, train=False):
        """Forward pass through critic network."""
        if params is None:
            params = self.state.params
        return self.state.apply_fn(
            {"params": params},
            global_cond,
            actions,
            train=train,
            name="critic",
        )

    def _target_critic_forward(self, global_cond, actions):
        """Forward pass through target critic network."""
        return self.state.apply_fn(
            {"params": self.state.target_params},
            global_cond,
            actions,
            train=False,
            name="critic",
        )

    def compute_flow_actions(
        self,
        global_cond: jnp.ndarray,
        noises: jnp.ndarray,
        params=None,
        num_steps: int = None,
    ) -> jnp.ndarray:
        """Compute actions using multi-step Euler integration of BC flow."""
        if num_steps is None:
            num_steps = self.config["flow_steps"]
            
        batch_size = global_cond.shape[0]
        actions = noises  # (B, T, A)
        dt = 1.0 / num_steps
        
        for i in range(num_steps):
            t = jnp.full((batch_size,), i * dt)
            vels = self._bc_flow_forward(global_cond, actions, t, params=params, train=False)
            actions = actions + vels * dt
            
        return jnp.clip(actions, -1, 1)

    def critic_loss_fn(self, batch, params, rng):
        """Compute critic TD loss."""
        batch_size = batch["rewards"].shape[0]
        
        rng, noise_rng, encode_rng = jax.random.split(rng, 3)
        
        actions = batch["action_chunks"]  # (B, T, A)
        
        global_cond = self._encode_obs(
            batch["observations"], params=params, train=True, stop_gradient=True
        )
        
        rng, next_encode_rng, next_noise_rng = jax.random.split(rng, 3)
        next_global_cond = self._encode_obs(
            batch["next_observations"], train=False, stop_gradient=True
        )
        
        next_noises = jax.random.normal(
            next_noise_rng, 
            (batch_size, self.config["horizon"], self.config["action_dim"])
        )
        next_actions = self._onestep_forward(next_global_cond, next_noises, train=False)
        next_actions = jnp.clip(next_actions, -1, 1)
        
        target_next_qs = self._target_critic_forward(next_global_cond, next_actions)
        
        if self.config["q_agg"] == "min":
            target_next_q = target_next_qs.min(axis=0)
        else:
            target_next_q = target_next_qs.mean(axis=0)
        
        rewards = batch["rewards"]
        if len(rewards.shape) > 1:
            rewards = rewards[..., -1]
        masks = batch["masks"]
        if len(masks.shape) > 1:
            masks = masks[..., -1]
            
        discount_factor = self.config["discount"] ** self.config["horizon"]
        target_q = rewards + discount_factor * masks * target_next_q
        
        predicted_qs = self._critic_forward(global_cond, actions, params=params, train=True)
        
        td_error = (predicted_qs - target_q[None]) ** 2
        
        if "chunk_valid" in batch:
            valid = batch["chunk_valid"]
            if len(valid.shape) > 1:
                valid = valid[..., -1]
            critic_loss = (td_error * valid[None]).sum() / jnp.maximum(valid.sum() * self.config.get("num_qs", 2), 1.0)
        else:
            critic_loss = jnp.mean(td_error)
        
        return critic_loss, {
            "critic_loss": critic_loss,
            "q_mean": predicted_qs.mean(),
            "q_max": predicted_qs.max(),
            "q_min": predicted_qs.min(),
            "target_q_mean": target_q.mean(),
        }

    def actor_loss_fn(self, batch, params, rng):
        """Compute combined actor loss: BC flow + distillation + Q."""
        batch_size = batch["action_chunks"].shape[0]
        actions = batch["action_chunks"]  # (B, T, A)
        
        rng, x_rng, t_rng, noise_rng, dropout_rng = jax.random.split(rng, 5)
        
        global_cond = self._encode_obs(
            batch["observations"], params=params, train=True, stop_gradient=False
        )
        
        x_0 = jax.random.normal(x_rng, actions.shape)
        x_1 = actions
        t = jax.random.uniform(t_rng, (batch_size,), minval=1e-5, maxval=1.0)
        t_expanded = t[:, None, None]
        x_t = (1 - t_expanded) * x_0 + t_expanded * x_1
        target_vel = x_1 - x_0
        
        pred_vel = self._bc_flow_forward(global_cond, x_t, t, params=params, train=True)
        
        vel_error = (pred_vel - target_vel) ** 2  # (B, T, A)
        if "chunk_valid" in batch:
            valid = batch["chunk_valid"]  # (B, T)
            bc_flow_loss = (vel_error * valid[:, :, None]).mean()
        else:
            bc_flow_loss = vel_error.mean()
        
        if self.config["actor_type"] == "distill-ddpg":
            noises = jax.random.normal(noise_rng, actions.shape)
            
            target_flow_actions = self.compute_flow_actions(
                jax.lax.stop_gradient(global_cond), 
                noises, 
                params=params
            )
            
            onestep_cond = jax.lax.stop_gradient(global_cond)
            onestep_actions = self._onestep_forward(onestep_cond, noises, params=params, train=True)
            
            distill_loss = jnp.mean((onestep_actions - jax.lax.stop_gradient(target_flow_actions)) ** 2)
            
            onestep_actions_clipped = jnp.clip(onestep_actions, -1, 1)
            
            qs = self._critic_forward(onestep_cond, onestep_actions_clipped, train=False)
            q_mean = qs.mean(axis=0)
            q_loss = -q_mean.mean()
        else:
            distill_loss = jnp.zeros(())
            q_loss = jnp.zeros(())
        
        actor_loss = (
            bc_flow_loss + 
            self.config["alpha"] * distill_loss + 
            self.config.get("q_loss_weight", 1.0) * q_loss
        )
        
        return actor_loss, {
            "actor_loss": actor_loss,
            "bc_flow_loss": bc_flow_loss,
            "distill_loss": distill_loss,
            "q_loss": q_loss,
        }

    def loss_fns(self, batch):
        """Return loss functions for each network component."""
        return {
            "critic": partial(self.critic_loss_fn, batch),
            "actor": partial(self.actor_loss_fn, batch),
        }

    @partial(jax.jit, static_argnames=("pmap_axis", "networks_to_update"))
    def update(
        self,
        batch: Batch,
        *,
        pmap_axis: Optional[str] = None,
        networks_to_update: frozenset = frozenset({"actor", "critic"}),
    ) -> Tuple["ACFQLAgent", dict]:
        """Update the agent."""
        if self.config["image_keys"][0] not in batch["observations"]:
            batch = _unpack(batch)

        rng, aug_rng = jax.random.split(self.state.rng)
        if self.config.get("augmentation_function") is not None:
            batch = self.config["augmentation_function"](batch, aug_rng)

        loss_fns = self.loss_fns(batch)

        for key in loss_fns.keys() - networks_to_update:
            loss_fns[key] = lambda params, rng: (0.0, {})

        new_state, info = self.state.apply_loss_fns(
            loss_fns, pmap_axis=pmap_axis, has_aux=True
        )

        if "critic" in networks_to_update:
            new_state = new_state.target_update(self.config["tau"])

        new_state = new_state.replace(rng=rng)

        return self.replace(state=new_state), info

    @partial(jax.jit, static_argnames=("num_inference_steps", "use_onestep"))
    def sample_actions(
        self,
        observations: np.ndarray,
        *,
        seed: Optional[PRNGKey] = None,
        argmax: bool = False,
        num_inference_steps: int = None,
        use_onestep: bool = True,
        **kwargs,
    ) -> jnp.ndarray:
        """Sample action chunks.
        
        Args:
            observations: Current observation.
            seed: Random key for sampling.
            argmax: Ignored (kept for API compatibility).
            num_inference_steps: Number of Euler steps for BC flow (if use_onestep=False).
            use_onestep: If True, use fast one-step network. If False, use multi-step BC flow.
            
        Returns:
            Action chunks of shape (horizon, action_dim) for single obs,
            or (batch, horizon, action_dim) for batched obs.
        """
        if seed is None:
            seed = self.state.rng

        horizon = self.config["horizon"]
        action_dim = self.config["action_dim"]

        first_key = self.config["image_keys"][0]
        first_img_shape = observations[first_key].shape
        single_obs = len(first_img_shape) <= 3

        if single_obs:
            obs_batched = jax.tree_util.tree_map(
                lambda v: jnp.asarray(v)[None], observations
            )
            batch_size = 1
        else:
            obs_batched = observations
            batch_size = first_img_shape[0]

        global_cond = self._encode_obs(obs_batched, train=False, stop_gradient=False)

        rng, noise_rng = jax.random.split(seed)
        noises = jax.random.normal(noise_rng, (batch_size, horizon, action_dim))

        if use_onestep:
            actions = self._onestep_forward(global_cond, noises, train=False)
        else:
            steps = num_inference_steps or self.config.get("flow_steps", 10)
            actions = self.compute_flow_actions(global_cond, noises, num_steps=steps)

        actions = jnp.clip(actions, -1, 1)

        if single_obs:
            actions = actions[0]

        return actions

    @classmethod
    def create(
        cls,
        rng: PRNGKey,
        observations: FrozenDict,
        actions: jnp.ndarray,
        # Chunk settings
        horizon: int = 16,
        # Encoder settings
        encoder_type: str = "resnet10-spatial-softmax",
        image_keys: Iterable[str] = ("image",),
        use_proprio: bool = True,
        # Velocity network settings
        velocity_net_type: str = "unet",
        down_dims: Tuple[int, ...] = (256, 512, 1024),
        kernel_size: int = 5,
        n_groups: int = 8,
        time_embed_dim: int = 256,
        mlp_hidden_dims: Tuple[int, ...] = (512, 512, 512, 512),
        # One-step network settings
        onestep_hidden_dims: Tuple[int, ...] = (512, 512, 512, 512),
        # Critic settings
        critic_hidden_dims: Tuple[int, ...] = (512, 512, 512),
        num_qs: int = 2,
        # Training settings
        discount: float = 0.99,
        tau: float = 0.005,
        alpha: float = 100.0,
        q_loss_weight: float = 1.0,
        q_agg: str = "min",
        flow_steps: int = 10,
        actor_type: str = "distill-ddpg",
        do_mask_loss_for_padding: bool = False,
        # Optimizer settings
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-4,
        backbone_lr_scale: float = 0.1,
        # Data augmentation
        augmentation_function: Optional[Callable] = None,
    ):
        """Create an ACFQL agent."""
        action_dim = actions.shape[-1]
        image_keys = tuple(image_keys)

        if encoder_type == "resnet18-spatial-softmax":
            from serl_launcher.vision.resnet_v1 import ResNetEncoder, ResNetBlock
            image_encoders = {
                image_key: FMRgbEncoder(
                    backbone=ResNetEncoder(
                        stage_sizes=(2, 2, 2, 2),
                        block_cls=ResNetBlock,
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
                        stage_sizes=(1, 1, 1, 1),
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

        encoder_def = ACFQLEncoder(
            image_encoders=image_encoders,
            image_keys=image_keys,
            use_proprio=use_proprio,
            enable_stacking=True,
        )

        if velocity_net_type == "mlp":
            velocity_net = FMMLPVelocityNet(
                action_dim=action_dim,
                horizon=horizon,
                hidden_dims=mlp_hidden_dims,
                time_embed_dim=time_embed_dim,
                use_layer_norm=True,
            )
        else:
            velocity_net = FMConditionalUnet1d(
                action_dim=action_dim,
                down_dims=down_dims,
                kernel_size=kernel_size,
                n_groups=n_groups,
                time_embed_dim=time_embed_dim,
            )

        bc_flow_def = ACFQLVelocityNet(velocity_net=velocity_net)

        onestep_def = ACFQLOnestepNet(
            action_dim=action_dim,
            horizon=horizon,
            hidden_dims=onestep_hidden_dims,
            use_layer_norm=True,
        )

        critic_def = ACFQLCritic(
            hidden_dims=critic_hidden_dims,
            num_qs=num_qs,
            use_layer_norm=True,
        )

        networks = {
            "encoder": encoder_def,
            "actor_bc_flow": bc_flow_def,
            "actor_onestep": onestep_def,
            "critic": critic_def,
        }

        model_def = ModuleDict(networks)

        rng, init_rng, cond_rng = jax.random.split(rng, 3)

        batch_size = 1
        dummy_x_t = jnp.zeros((batch_size, horizon, action_dim))
        dummy_time = jnp.zeros((batch_size,))
        dummy_noise = jnp.zeros((batch_size, horizon, action_dim))

        rng, encoder_init_rng = jax.random.split(rng)
        encoder_params = encoder_def.init(encoder_init_rng, observations, train=False, stop_gradient=False)
        dummy_global_cond = encoder_def.apply(encoder_params, observations, train=False, stop_gradient=False)
        cond_dim = dummy_global_cond.shape[-1] if len(dummy_global_cond.shape) > 1 else dummy_global_cond.shape[0]
        dummy_cond = jnp.zeros((batch_size, cond_dim))

        rng, init_rng2 = jax.random.split(rng)
        params = model_def.init(
            init_rng2,
            encoder=[observations],
            actor_bc_flow=[dummy_cond, dummy_x_t, dummy_time],
            actor_onestep=[dummy_cond, dummy_noise],
            critic=[dummy_cond, dummy_x_t],
        )["params"]

        base_tx = optax.adamw(learning_rate=learning_rate, weight_decay=weight_decay)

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
                        learning_rate * backbone_lr_scale,
                        weight_decay=weight_decay,
                    ),
                },
                label_params,
            )
        else:
            tx = base_tx

        txs = {
            "actor": tx,
            "critic": tx,
        }

        rng, create_rng = jax.random.split(rng)
        state = JaxRLTrainState.create(
            apply_fn=model_def.apply,
            params=params,
            txs=txs,
            target_params=params,
            rng=create_rng,
        )

        config = dict(
            image_keys=image_keys,
            horizon=horizon,
            action_dim=action_dim,
            num_qs=num_qs,
            discount=discount,
            tau=tau,
            alpha=alpha,
            q_loss_weight=q_loss_weight,
            q_agg=q_agg,
            flow_steps=flow_steps,
            actor_type=actor_type,
            do_mask_loss_for_padding=do_mask_loss_for_padding,
            augmentation_function=augmentation_function,
            velocity_net_type=velocity_net_type,
            encoder_type=encoder_type,
            backbone_lr_scale=backbone_lr_scale,
        )

        return cls(state=state, config=config)
