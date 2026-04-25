"""Action Chunking Velocity-Field RL (ACVFRL) Agent.

Extends flow matching with velocity-space Q-learning. Instead of distilling the
multi-step flow into a one-step network (ACFQL), ACVFRL distills the action-space
critic Q^A(s, a) into a velocity-space critic Q_v(s, x_t, t, v) and uses
DDPG-style gradient through the flow velocity network v_theta.

Architecture:
- Shared encoder (ResNet + SpatialSoftmax) for all components
- actor_bc_flow: Multi-step flow matching velocity network
- critic: Q^A(s, a) action-space critic (with stop_gradient on encoder)
- critic_v: Q_v(s, x_t, t, v) velocity-space critic (distilled from Q^A)

Training losses:
- Critic loss: Q^A TD learning + Q_v distillation from Q^A
- Actor loss: BC flow matching + Q_v guidance (maximize Q_v w.r.t. v_theta)

Key design: Only ONE velocity-network forward pass needed for the actor gradient
-- no recursive backprop through the ODE chain.
"""

from functools import partial
from typing import Any, Callable, Iterable, Optional, Tuple

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core import FrozenDict

from serl_launcher.common.common import JaxRLTrainState, ModuleDict, nonpytree_field
from serl_launcher.common.typing import Batch, PRNGKey
from serl_launcher.agents.continuous.acfql import (
    ACFQLEncoder,
    ACFQLVelocityNet,
    ACFQLCritic,
)
from serl_launcher.networks.flow_matching_nets import (
    FMConditionalUnet1d,
    FMMLPVelocityNet,
    FMRgbEncoder,
)
from serl_launcher.utils.train_utils import _unpack
from serl_launcher.vision.data_augmentations import batched_random_crop


class ACVFRLAgent(flax.struct.PyTreeNode):
    """Action Chunking Velocity-Field RL Agent."""

    state: JaxRLTrainState
    config: dict = nonpytree_field()

    # ------------------------------------------------------------------
    # Forward helpers
    # ------------------------------------------------------------------

    def _encode_obs(self, observations, params=None, train=False, stop_gradient=False):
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

    def _critic_forward(self, global_cond, actions, params=None, train=False):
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
        return self.state.apply_fn(
            {"params": self.state.target_params},
            global_cond,
            actions,
            train=False,
            name="critic",
        )

    def _critic_v_forward(self, global_cond, actions, params=None, train=False):
        if params is None:
            params = self.state.params
        return self.state.apply_fn(
            {"params": params},
            global_cond,
            actions,
            train=train,
            name="critic_v",
        )

    # ------------------------------------------------------------------
    # Flow integration
    # ------------------------------------------------------------------

    def compute_flow_actions(
        self,
        global_cond: jnp.ndarray,
        noises: jnp.ndarray,
        params=None,
        num_steps: int = None,
    ) -> jnp.ndarray:
        """Multi-step Euler integration of BC flow. (B, T, A) -> (B, T, A)."""
        if num_steps is None:
            num_steps = self.config["flow_steps"]
        batch_size = global_cond.shape[0]
        actions = noises
        dt = 1.0 / num_steps
        for i in range(num_steps):
            t = jnp.full((batch_size,), i * dt)
            vels = self._bc_flow_forward(global_cond, actions, t, params=params, train=False)
            actions = actions + vels * dt
            actions = jnp.clip(actions, -1, 1)
        return actions

    def compute_flow_at_step_k(
        self,
        global_cond: jnp.ndarray,
        noises: jnp.ndarray,
        k: jnp.ndarray,
    ):
        """Run full flow integration, record (x_k, v_k, t_k) at random step k.

        Args:
            global_cond: (B, D_cond)
            noises: (B, T, A) initial noise x_0
            k: (B,) int, randomly chosen step index per sample

        Returns:
            x_k: (B, T, A) state at step k
            v_k: (B, T, A) velocity at step k
            t_k: (B, 1) time at step k
            final_action: (B, T, A)
        """
        K = self.config["flow_steps"]
        batch_size = global_cond.shape[0]
        horizon = noises.shape[1]
        action_dim = noises.shape[2]

        x = noises
        x_k = jnp.zeros_like(noises)
        v_k = jnp.zeros_like(noises)
        t_k = jnp.zeros((batch_size, 1))
        dt = 1.0 / K

        for i in range(K):
            t_scalar = jnp.full((batch_size,), i * dt)
            v = self._bc_flow_forward(global_cond, x, t_scalar, train=False)
            mask = (i == k)[:, None, None]  # (B, 1, 1)
            t_mask = (i == k)[:, None]      # (B, 1)
            x_k = jnp.where(mask, x, x_k)
            v_k = jnp.where(mask, v, v_k)
            t_k = jnp.where(t_mask, t_scalar[:, None], t_k)
            x = x + v * dt
            x = jnp.clip(x, -1, 1)

        return x_k, v_k, t_k, x

    # ------------------------------------------------------------------
    # Loss functions
    # ------------------------------------------------------------------

    def critic_loss_fn(self, batch, params, rng):
        """Critic loss = Q^A TD loss + Q_v distillation loss.

        Both are grouped under 'critic' so that gradients flow through
        critic and critic_v but NOT through actor_bc_flow / encoder.
        """
        batch_size = batch["rewards"].shape[0]
        horizon = self.config["horizon"]
        action_dim = self.config["action_dim"]
        actions = batch["action_chunks"]  # (B, T, A)

        # ---------- Q^A TD loss ----------
        global_cond = self._encode_obs(
            batch["observations"], params=params, train=True, stop_gradient=True
        )

        rng, next_noise_rng = jax.random.split(rng)
        next_global_cond = self._encode_obs(
            batch["next_observations"], train=False, stop_gradient=True
        )
        next_noises = jax.random.normal(next_noise_rng, (batch_size, horizon, action_dim))
        next_actions = self.compute_flow_actions(next_global_cond, next_noises)

        if self.config["policy_noise"] > 0:
            rng, tn_rng = jax.random.split(rng)
            target_noise = jax.random.normal(tn_rng, next_actions.shape) * self.config["policy_noise"]
            target_noise = jnp.clip(target_noise, -self.config["noise_clip"], self.config["noise_clip"])
            next_actions = jnp.clip(next_actions + target_noise, -1, 1)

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

        # Chunk-level TD: rewards 是 chunk 内累积折扣奖励 sum_{i=0}^{T-1} γ^i * r_{t+i}，
        # masks 是 chunk 末尾的累乘 mask，next_observations 是 s_{t+T}（由
        # sample_action_chunks 产出，见 memory_efficient_replay_buffer.py）。
        discount_factor = self.config["discount"] ** self.config["horizon"]
        target_q = rewards + discount_factor * masks * target_next_q

        predicted_qs = self._critic_forward(global_cond, actions, params=params, train=True)
        td_error = (predicted_qs - target_q[None]) ** 2

        if "chunk_valid" in batch:
            valid = batch["chunk_valid"]
            if len(valid.shape) > 1:
                valid = valid[..., -1]
            critic_loss = (td_error * valid[None]).sum() / jnp.maximum(
                valid.sum() * self.config["num_qs"], 1.0
            )
        else:
            critic_loss = jnp.mean(td_error)

        # ---------- Q_v distillation loss ----------
        rng, dist_noise_rng, dist_k_rng = jax.random.split(rng, 3)
        dist_noises = jax.random.normal(dist_noise_rng, (batch_size, horizon, action_dim))
        K = self.config["flow_steps"]
        k = jax.random.randint(dist_k_rng, (batch_size,), 0, K)

        dist_cond = self._encode_obs(
            batch["observations"], train=False, stop_gradient=True
        )
        x_k, v_k, t_k, final_action = self.compute_flow_at_step_k(dist_cond, dist_noises, k)
        x_k = jax.lax.stop_gradient(x_k)
        v_k = jax.lax.stop_gradient(v_k)
        t_k = jax.lax.stop_gradient(t_k)
        final_action = jax.lax.stop_gradient(final_action)

        q_target = self._critic_forward(dist_cond, final_action, train=False)

        # Q_v input: concat(flatten(x_k), t_k, flatten(v_k)) -> (B, 2*T*A + 1)
        flat_x_k = x_k.reshape(batch_size, -1)
        flat_v_k = v_k.reshape(batch_size, -1)
        q_v_input = jnp.concatenate([flat_x_k, t_k, flat_v_k], axis=-1)
        # Wrap as (B, 1, D) to go through ACFQLCritic which flattens (B, T, A) -> (B, T*A)
        q_v_input_3d = q_v_input[:, None, :]

        q_v = self._critic_v_forward(dist_cond, q_v_input_3d, params=params, train=True)
        distill_loss = jnp.square(q_v - q_target).mean()

        total_critic_loss = critic_loss + distill_loss

        return total_critic_loss, {
            "critic_loss": critic_loss,
            "critic_v_distill_loss": distill_loss,
            "q_mean": predicted_qs.mean(),
            "q_max": predicted_qs.max(),
            "q_min": predicted_qs.min(),
            "target_q_mean": target_q.mean(),
            "q_v_mean": q_v.mean(),
        }

    def actor_loss_fn(self, batch, params, rng):
        """Actor loss = bc_coeff * BC_flow_loss + q_v_guidance_coeff * Q_v_loss.

        Uses shared (t, x_t, v) sampling: one forward pass of actor_bc_flow
        serves both the BC regression and the Q_v guidance.
        """
        batch_size = batch["action_chunks"].shape[0]
        actions = batch["action_chunks"]  # (B, T, A)
        horizon = self.config["horizon"]
        action_dim = self.config["action_dim"]

        rng, x_rng, t_rng = jax.random.split(rng, 3)

        global_cond = self._encode_obs(
            batch["observations"], params=params, train=True, stop_gradient=False
        )

        x_0 = jax.random.normal(x_rng, actions.shape)
        x_1 = actions
        t = jax.random.uniform(t_rng, (batch_size,), minval=1e-5, maxval=1.0)
        t_expanded = t[:, None, None]  # (B, 1, 1)
        x_t = (1 - t_expanded) * x_0 + t_expanded * x_1
        target_vel = x_1 - x_0

        v = self._bc_flow_forward(global_cond, x_t, t, params=params, train=True)

        # --- BC flow loss ---
        vel_error = (v - target_vel) ** 2  # (B, T, A)
        if "chunk_valid" in batch:
            valid = batch["chunk_valid"]  # (B, T)
            bc_loss = (vel_error * valid[:, :, None]).mean()
        else:
            bc_loss = vel_error.mean()

        # --- Q_v guidance loss ---
        flat_x_t = x_t.reshape(batch_size, -1)
        flat_v = v.reshape(batch_size, -1)
        t_col = t[:, None]  # (B, 1)
        q_v_input = jnp.concatenate([flat_x_t, t_col, flat_v], axis=-1)
        q_v_input_3d = q_v_input[:, None, :]

        cond_stopped = jax.lax.stop_gradient(global_cond)
        q_v = self._critic_v_forward(cond_stopped, q_v_input_3d, train=False)
        q_val = q_v.mean(axis=0)

        actor_q_loss = -q_val.mean()
        if self.config["normalize_q_loss"]:
            lam = jax.lax.stop_gradient(1.0 / jnp.maximum(jnp.abs(q_val).mean(), 1e-8))
            actor_q_loss = lam * actor_q_loss

        total_actor_loss = (
            self.config["bc_coeff"] * bc_loss
            + self.config["q_v_guidance_coeff"] * actor_q_loss
        )

        return total_actor_loss, {
            "actor_loss": total_actor_loss,
            "bc_flow_loss": bc_loss,
            "actor_q_v_loss": actor_q_loss,
            "actor_q_v_value": q_val.mean(),
        }

    # ------------------------------------------------------------------
    # Update interface (hil-serl style)
    # ------------------------------------------------------------------

    def loss_fns(self, batch):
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
    ) -> Tuple["ACVFRLAgent", dict]:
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

    # ------------------------------------------------------------------
    # Action sampling
    # ------------------------------------------------------------------

    @partial(jax.jit, static_argnames=("num_inference_steps",))
    def sample_actions(
        self,
        observations: np.ndarray,
        *,
        seed: Optional[PRNGKey] = None,
        argmax: bool = False,
        num_inference_steps: int = None,
        **kwargs,
    ) -> jnp.ndarray:
        """Sample action chunks via multi-step Euler integration.

        Returns (horizon, action_dim) for single obs or (B, horizon, action_dim).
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

        steps = num_inference_steps or self.config.get("flow_steps", 10)
        actions = self.compute_flow_actions(global_cond, noises, num_steps=steps)
        actions = jnp.clip(actions, -1, 1)

        if single_obs:
            actions = actions[0]
        return actions

    # ------------------------------------------------------------------
    # Agent creation
    # ------------------------------------------------------------------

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
        # Critic settings
        critic_hidden_dims: Tuple[int, ...] = (512, 512, 512),
        num_qs: int = 2,
        # Training settings
        discount: float = 0.99,
        tau: float = 0.005,
        bc_coeff: float = 1000.0,
        q_v_guidance_coeff: float = 1.0,
        normalize_q_loss: bool = False,
        q_agg: str = "mean",
        flow_steps: int = 10,
        policy_noise: float = 0.0,
        noise_clip: float = 0.0,
        # Optimizer settings
        learning_rate: float = 3e-4,
        actor_lr: float = 3e-4,
        weight_decay: float = 1e-4,
        backbone_lr_scale: float = 0.1,
        # Data augmentation
        augmentation_function: Optional[Callable] = None,
    ):
        """Create an ACVFRL agent."""
        action_dim = actions.shape[-1]
        image_keys = tuple(image_keys)

        # ---- Encoder ----
        if encoder_type == "resnet18-spatial-softmax":
            from serl_launcher.vision.resnet_v1 import ResNetEncoder, ResNetBlock
            image_encoders = {
                k: FMRgbEncoder(
                    backbone=ResNetEncoder(
                        stage_sizes=(2, 2, 2, 2),
                        block_cls=ResNetBlock,
                        pre_pooling=False,
                        pooling_method="none",
                        name=f"backbone_{k}",
                    ),
                    num_keypoints=32,
                )
                for k in image_keys
            }
        elif encoder_type == "resnet10-spatial-softmax":
            from serl_launcher.vision.resnet_v1 import ResNetEncoder, ResNetBlock
            image_encoders = {
                k: FMRgbEncoder(
                    backbone=ResNetEncoder(
                        stage_sizes=(1, 1, 1, 1),
                        block_cls=ResNetBlock,
                        pre_pooling=False,
                        pooling_method="none",
                        name=f"backbone_{k}",
                    ),
                    num_keypoints=32,
                )
                for k in image_keys
            }
        elif encoder_type == "mobilenetv2-spatial-softmax":
            from serl_launcher.vision.mobilenet_v2 import MobileNetV2Encoder
            image_encoders = {
                k: FMRgbEncoder(
                    backbone=MobileNetV2Encoder(
                        name=f"backbone_{k}",
                    ),
                    num_keypoints=32,
                )
                for k in image_keys
            }
        else:
            raise NotImplementedError(f"Unknown encoder type: {encoder_type}")

        encoder_def = ACFQLEncoder(
            image_encoders=image_encoders,
            image_keys=image_keys,
            use_proprio=use_proprio,
            enable_stacking=True,
        )

        # ---- Velocity network (actor_bc_flow) ----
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

        # ---- Q^A critic ----
        critic_def = ACFQLCritic(
            hidden_dims=critic_hidden_dims,
            num_qs=num_qs,
            use_layer_norm=True,
        )

        # ---- Q_v critic (velocity-space) ----
        # Input dim = flatten(x_t) + t + flatten(v) = horizon*action_dim + 1 + horizon*action_dim
        critic_v_def = ACFQLCritic(
            hidden_dims=critic_hidden_dims,
            num_qs=num_qs,
            use_layer_norm=True,
        )

        # ---- Assemble ModuleDict ----
        networks = {
            "encoder": encoder_def,
            "actor_bc_flow": bc_flow_def,
            "critic": critic_def,
            "critic_v": critic_v_def,
        }
        model_def = ModuleDict(networks)

        # ---- Dummy inputs for init ----
        batch_size = 1
        dummy_x_t = jnp.zeros((batch_size, horizon, action_dim))
        dummy_time = jnp.zeros((batch_size,))

        rng, encoder_init_rng = jax.random.split(rng)
        encoder_params = encoder_def.init(
            encoder_init_rng, observations, train=False, stop_gradient=False
        )
        dummy_global_cond = encoder_def.apply(
            encoder_params, observations, train=False, stop_gradient=False
        )
        cond_dim = (
            dummy_global_cond.shape[-1]
            if len(dummy_global_cond.shape) > 1
            else dummy_global_cond.shape[0]
        )
        dummy_cond = jnp.zeros((batch_size, cond_dim))

        critic_v_input_dim = 2 * horizon * action_dim + 1
        dummy_critic_v_input = jnp.zeros((batch_size, 1, critic_v_input_dim))

        rng, init_rng = jax.random.split(rng)
        params = model_def.init(
            init_rng,
            encoder=[observations],
            actor_bc_flow=[dummy_cond, dummy_x_t, dummy_time],
            critic=[dummy_cond, dummy_x_t],
            critic_v=[dummy_cond, dummy_critic_v_input],
        )["params"]

        # ---- Optimizers (actor_lr for actor, learning_rate for critics) ----
        actor_base_tx = optax.adamw(learning_rate=actor_lr, weight_decay=weight_decay)
        critic_base_tx = optax.adamw(learning_rate=learning_rate, weight_decay=weight_decay)

        if backbone_lr_scale != 1.0:
            from flax.traverse_util import flatten_dict, unflatten_dict

            def label_params(params):
                flat = flatten_dict(params, sep="/")
                labels = {}
                for k in flat:
                    labels[k] = "backbone" if "backbone_" in k else "default"
                return unflatten_dict(labels, sep="/")

            actor_tx = optax.multi_transform(
                {
                    "default": actor_base_tx,
                    "backbone": optax.adamw(
                        actor_lr * backbone_lr_scale, weight_decay=weight_decay
                    ),
                },
                label_params,
            )
            critic_tx = optax.multi_transform(
                {
                    "default": critic_base_tx,
                    "backbone": optax.adamw(
                        learning_rate * backbone_lr_scale, weight_decay=weight_decay
                    ),
                },
                label_params,
            )
        else:
            actor_tx = actor_base_tx
            critic_tx = critic_base_tx

        txs = {
            "actor": actor_tx,
            "critic": critic_tx,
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
            bc_coeff=bc_coeff,
            q_v_guidance_coeff=q_v_guidance_coeff,
            normalize_q_loss=normalize_q_loss,
            q_agg=q_agg,
            flow_steps=flow_steps,
            policy_noise=policy_noise,
            noise_clip=noise_clip,
            augmentation_function=augmentation_function,
            velocity_net_type=velocity_net_type,
            encoder_type=encoder_type,
            backbone_lr_scale=backbone_lr_scale,
        )

        return cls(state=state, config=config)
