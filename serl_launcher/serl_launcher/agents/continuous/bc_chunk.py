"""Behavior Cloning Agent with Action Chunking.

This agent outputs action chunks (sequence of actions) given a single observation,
enabling smoother control at lower decision frequencies.

The policy network outputs (chunk_size * action_dim) dimensions, which are
reshaped to (chunk_size, action_dim) for training and inference.
"""

from functools import partial
from typing import Any, Iterable, Optional

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core import FrozenDict

from serl_launcher.common.common import JaxRLTrainState, ModuleDict, nonpytree_field
from serl_launcher.common.encoding import EncodingWrapper
from serl_launcher.common.typing import Batch, PRNGKey
from serl_launcher.networks.mlp import MLP
from serl_launcher.utils.train_utils import _unpack
from serl_launcher.vision.data_augmentations import batched_random_crop


class ChunkPolicy(nn.Module):
    """Policy network that outputs action chunks.
    
    Given an observation, outputs a sequence of (chunk_size) actions.
    """
    encoder: Optional[nn.Module]
    network: nn.Module
    action_dim: int
    chunk_size: int
    init_final: Optional[float] = None

    @nn.compact
    def __call__(
        self, 
        observations: jnp.ndarray, 
        train: bool = False,
        **kwargs,  # Accept but ignore extra kwargs like temperature
    ) -> jnp.ndarray:
        if self.encoder is None:
            obs_enc = observations
        else:
            obs_enc = self.encoder(observations, train=train, stop_gradient=True)

        outputs = self.network(obs_enc, train=train)
        
        # Output chunk_size * action_dim values
        output_dim = self.chunk_size * self.action_dim
        if self.init_final is not None:
            action_flat = nn.Dense(
                output_dim,
                kernel_init=nn.initializers.uniform(-self.init_final, self.init_final),
            )(outputs)
        else:
            from serl_launcher.common.common import default_init
            action_flat = nn.Dense(output_dim, kernel_init=default_init())(outputs)
        
        # Reshape to (batch, chunk_size, action_dim)
        batch_shape = action_flat.shape[:-1]
        action_chunks = action_flat.reshape(*batch_shape, self.chunk_size, self.action_dim)
        
        return action_chunks


class BCChunkAgent(flax.struct.PyTreeNode):
    """Behavior Cloning Agent with Action Chunking.
    
    Outputs action chunks instead of single actions for smoother control.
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
        """Update the agent with a batch containing action chunks.
        
        Expected batch keys:
        - observations: (batch, ...)
        - action_chunks: (batch, chunk_size, action_dim)
        - chunk_valid: (batch, chunk_size) - 1.0 if valid, 0.0 if padding
        - chunk_masks: (batch, chunk_size) - for RL compatibility
        """
        if self.config["image_keys"][0] not in batch["observations"]:
            batch = _unpack(batch)

        rng, aug_rng = jax.random.split(self.state.rng)
        if self.config.get("augmentation_function") is not None:
            batch = self.config["augmentation_function"](batch, aug_rng)

        def loss_fn(params, rng):
            rng, key = jax.random.split(rng)
            
            # Forward pass: predict action chunks
            pred_chunks = self.state.apply_fn(
                {"params": params},
                batch["observations"],
                train=True,
                rngs={"dropout": key},
                name="actor",
            )  # (batch, chunk_size, action_dim)
            
            # Target action chunks
            target_chunks = batch["action_chunks"]  # (batch, chunk_size, action_dim)
            valid = batch["chunk_valid"]  # (batch, chunk_size)
            
            # MSE loss with valid masking
            sq_error = (pred_chunks - target_chunks) ** 2  # (batch, chunk_size, action_dim)
            sq_error = sq_error.sum(axis=-1)  # (batch, chunk_size)
            
            # Apply valid mask and normalize
            masked_error = sq_error * valid
            num_valid = jnp.maximum(valid.sum(), 1.0)
            mse_loss = masked_error.sum() / num_valid
            
            # Per-position MSE for logging
            per_pos_mse = masked_error.sum(axis=0) / jnp.maximum(valid.sum(axis=0), 1.0)
            
            return mse_loss, {
                "mse_loss": mse_loss,
                "mse_pos_0": per_pos_mse[0] if len(per_pos_mse) > 0 else 0.0,
                "mse_pos_mid": per_pos_mse[len(per_pos_mse)//2] if len(per_pos_mse) > 1 else 0.0,
                "mse_pos_last": per_pos_mse[-1] if len(per_pos_mse) > 0 else 0.0,
            }

        new_state, info = self.state.apply_loss_fns(
            loss_fn, pmap_axis=pmap_axis, has_aux=True
        )

        return self.replace(state=new_state), info

    @partial(jax.jit, static_argnames=("argmax",))
    def sample_actions(
        self,
        observations: np.ndarray,
        *,
        seed: Optional[PRNGKey] = None,
        argmax: bool = True,  # Ignored for deterministic chunk policy
    ) -> jnp.ndarray:
        """Sample action chunks from the policy.
        
        Args:
            observations: Current observation.
            seed: Random key (unused for deterministic policy).
            argmax: Ignored (chunk policy is deterministic).
            
        Returns:
            Action chunks of shape (chunk_size, action_dim) for single obs,
            or (batch, chunk_size, action_dim) for batched obs.
        """
        action_chunks = self.state.apply_fn(
            {"params": self.state.params},
            observations,
            train=False,
            name="actor",
        )
        return action_chunks

    @jax.jit
    def get_debug_metrics(self, batch, **kwargs):
        pred_chunks = self.state.apply_fn(
            {"params": self.state.params},
            batch["observations"],
            train=False,
            name="actor",
        )
        target_chunks = batch["action_chunks"]
        valid = batch["chunk_valid"]
        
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
        chunk_size: int = 10,
        # Model architecture
        encoder_type: str = "resnet-pretrained",
        image_keys: Iterable[str] = ("image",),
        use_proprio: bool = False,
        network_kwargs: dict = None,
        # Optimizer
        learning_rate: float = 3e-4,
        augmentation_function: Optional[callable] = None,
    ):
        """Create a BCChunkAgent.
        
        Args:
            rng: Random key.
            observations: Sample observation for initialization.
            actions: Sample action for getting action_dim.
            chunk_size: Number of actions in each chunk.
            encoder_type: Type of visual encoder.
            image_keys: Keys for image observations.
            use_proprio: Whether to use proprioceptive features.
            network_kwargs: MLP network configuration.
            learning_rate: Learning rate for optimizer.
            augmentation_function: Optional data augmentation function.
        """
        if network_kwargs is None:
            network_kwargs = {"hidden_dims": [256, 256]}
        
        action_dim = actions.shape[-1]
        
        # Build encoder
        if encoder_type == "resnet":
            from serl_launcher.vision.resnet_v1 import resnetv1_configs
            encoders = {
                image_key: resnetv1_configs["resnetv1-10"](
                    pooling_method="spatial_learned_embeddings",
                    num_spatial_blocks=8,
                    bottleneck_dim=256,
                    name=f"encoder_{image_key}",
                )
                for image_key in image_keys
            }
        elif encoder_type == "resnet-pretrained":
            from serl_launcher.vision.resnet_v1 import (
                PreTrainedResNetEncoder,
                resnetv1_configs,
            )
            pretrained_encoder = resnetv1_configs["resnetv1-10-frozen"](
                pre_pooling=True,
                name="pretrained_encoder",
            )
            encoders = {
                image_key: PreTrainedResNetEncoder(
                    pooling_method="spatial_learned_embeddings",
                    num_spatial_blocks=8,
                    bottleneck_dim=256,
                    pretrained_encoder=pretrained_encoder,
                    name=f"encoder_{image_key}",
                )
                for image_key in image_keys
            }
        else:
            raise NotImplementedError(f"Unknown encoder type: {encoder_type}")

        encoder_def = EncodingWrapper(
            encoder=encoders,
            use_proprio=use_proprio,
            enable_stacking=True,
            image_keys=image_keys,
        )

        network_kwargs["activate_final"] = True
        networks = {
            "actor": ChunkPolicy(
                encoder_def,
                MLP(**network_kwargs),
                action_dim=action_dim,
                chunk_size=chunk_size,
            )
        }

        model_def = ModuleDict(networks)
        tx = optax.adam(learning_rate)

        rng, init_rng = jax.random.split(rng)
        params = model_def.init(init_rng, actor=[observations])["params"]

        rng, create_rng = jax.random.split(rng)
        state = JaxRLTrainState.create(
            apply_fn=model_def.apply,
            params=params,
            txs=tx,
            target_params=params,
            rng=create_rng,
        )
        
        config = dict(
            image_keys=image_keys,
            augmentation_function=augmentation_function,
            chunk_size=chunk_size,
            action_dim=action_dim,
        )

        agent = cls(state, config)

        if encoder_type == "resnet-pretrained":
            from serl_launcher.utils.train_utils import load_resnet10_params
            agent = load_resnet10_params(agent, image_keys)

        return agent
