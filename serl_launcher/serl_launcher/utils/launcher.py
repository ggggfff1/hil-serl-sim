# !/usr/bin/env python3

import jax
from jax import nn
import jax.numpy as jnp

from agentlace.trainer import TrainerConfig

from serl_launcher.common.typing import Batch, PRNGKey
from serl_launcher.common.wandb import WandBLogger
from serl_launcher.agents.continuous.bc import BCAgent
from serl_launcher.agents.continuous.bc_chunk import BCChunkAgent
from serl_launcher.agents.continuous.flow_matching import FlowMatchingAgent
from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.agents.continuous.sac_hybrid_dual import SACAgentHybridDualArm
from serl_launcher.vision.data_augmentations import batched_random_crop

##############################################################################


def make_bc_agent(
    seed, 
    sample_obs, 
    sample_action, 
    image_keys=("image",), 
    encoder_type="resnet-pretrained"
):
    return BCAgent.create(
        jax.random.PRNGKey(seed),
        sample_obs,
        sample_action,
        network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [512, 512, 512],
            "dropout_rate": 0.25,
        },
        policy_kwargs={
            "tanh_squash_distribution": False,
            "std_parameterization": "exp",
            "std_min": 1e-5,
            "std_max": 5,
        },
        use_proprio=True,
        encoder_type=encoder_type,
        image_keys=image_keys,
        augmentation_function=make_batch_augmentation_func(image_keys),
    )


def make_bc_chunk_agent(
    seed,
    sample_obs,
    sample_action,
    chunk_size: int = 10,
    image_keys=("image",),
    encoder_type="resnet-pretrained",
):
    """Create a BC agent with action chunking.
    
    Args:
        seed: Random seed.
        sample_obs: Sample observation for initialization.
        sample_action: Sample action for getting action_dim.
        chunk_size: Number of actions in each output chunk.
        image_keys: Keys for image observations.
        encoder_type: Type of visual encoder.
        
    Returns:
        BCChunkAgent instance.
    """
    return BCChunkAgent.create(
        jax.random.PRNGKey(seed),
        sample_obs,
        sample_action,
        chunk_size=chunk_size,
        network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [512, 512, 512],
            "dropout_rate": 0.25,
        },
        use_proprio=True,
        encoder_type=encoder_type,
        image_keys=image_keys,
        augmentation_function=make_batch_augmentation_func(image_keys),
    )


def make_flow_matching_agent(
    seed,
    sample_obs,
    sample_action,
    horizon: int = 16,
    image_keys=("image",),
    encoder_type="resnet18-spatial-softmax",
    # Velocity network selection
    velocity_net_type="unet",   # "unet" or "mlp"
    # UNet architecture (used when velocity_net_type="unet")
    down_dims=(256, 512, 1024),
    kernel_size=5,
    n_groups=8,
    time_embed_dim=256,
    use_film_scale_modulation=False,
    # MLP architecture (used when velocity_net_type="mlp")
    mlp_hidden_dims=(256, 256, 256),
    mlp_time_embed_dim=256,
    # Training settings
    do_mask_loss_for_padding=False,
    clip_sample=True,
    clip_sample_range=1.0,
    use_ema=True,
    ema_power=0.75,
    backbone_lr_scale=0.1,
    freeze_encoder=False,
    # Inference settings
    num_inference_steps=10,
    # Optimizer
    optimizer_lr=3e-4,
    optimizer_betas=(0.95, 0.999),
    optimizer_eps=1e-8,
    optimizer_weight_decay=1e-4,
):
    """Create a Flow Matching agent for action chunk generation.
    
    Args:
        seed: Random seed.
        sample_obs: Sample observation for initialization.
        sample_action: Sample action for getting action_dim.
        horizon: Number of actions in each chunk (chunk_size).
        image_keys: Keys for image observations.
        encoder_type: Type of visual encoder.
        down_dims: Feature dimensions for UNet downsampling stages.
        kernel_size: Convolutional kernel size.
        n_groups: Number of groups for GroupNorm.
        time_embed_dim: Dimension of time embedding.
        use_film_scale_modulation: Whether to use FiLM scale modulation.
        do_mask_loss_for_padding: Whether to mask loss for padded actions.
        clip_sample: Whether to clip output actions.
        clip_sample_range: Clipping range for output actions.
        use_ema: Whether to use EMA for stabilization.
        ema_power: EMA power parameter.
        backbone_lr_scale: Scale factor for vision backbone LR.
        num_inference_steps: Number of Euler integration steps.
        optimizer_lr: Learning rate for optimizer.
        optimizer_betas: AdamW betas.
        optimizer_eps: AdamW epsilon.
        optimizer_weight_decay: AdamW weight decay.
        
    Returns:
        FlowMatchingAgent instance.
    """
    return FlowMatchingAgent.create(
        jax.random.PRNGKey(seed),
        sample_obs,
        sample_action,
        horizon=horizon,
        encoder_type=encoder_type,
        image_keys=image_keys,
        use_proprio=True,
        velocity_net_type=velocity_net_type,
        down_dims=down_dims,
        kernel_size=kernel_size,
        n_groups=n_groups,
        time_embed_dim=time_embed_dim,
        use_film_scale_modulation=use_film_scale_modulation,
        mlp_hidden_dims=mlp_hidden_dims,
        mlp_time_embed_dim=mlp_time_embed_dim,
        do_mask_loss_for_padding=do_mask_loss_for_padding,
        clip_sample=clip_sample,
        clip_sample_range=clip_sample_range,
        use_ema=use_ema,
        ema_power=ema_power,
        backbone_lr_scale=backbone_lr_scale,
        freeze_encoder=freeze_encoder,
        num_inference_steps=num_inference_steps,
        optimizer_lr=optimizer_lr,
        optimizer_betas=optimizer_betas,
        optimizer_eps=optimizer_eps,
        optimizer_weight_decay=optimizer_weight_decay,
        augmentation_function=make_batch_augmentation_func(image_keys),
    )


def make_sac_pixel_agent(
    seed,
    sample_obs,
    sample_action,
    image_keys=("image",),
    encoder_type="resnet-pretrained",
    reward_bias=0.0,
    target_entropy=None,
    discount=0.97,
):
    agent = SACAgent.create_pixels(
        jax.random.PRNGKey(seed),
        sample_obs,
        sample_action,
        encoder_type=encoder_type,
        use_proprio=True,
        image_keys=image_keys,
        policy_kwargs={
            "tanh_squash_distribution": True,
            "std_parameterization": "exp",
            "std_min": 1e-5,
            "std_max": 5,
        },
        critic_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        policy_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        temperature_init=1e-2,
        discount=discount,
        backup_entropy=False,
        critic_ensemble_size=2,
        critic_subsample_size=None,
        reward_bias=reward_bias,
        target_entropy=target_entropy,
        augmentation_function=make_batch_augmentation_func(image_keys),
    )
    return agent


def make_sac_pixel_agent_hybrid_single_arm(
    seed,
    sample_obs,
    sample_action,
    image_keys=("image",),
    encoder_type="resnet-pretrained",
    reward_bias=0.0,
    target_entropy=None,
    discount=0.97,
):
    agent = SACAgentHybridSingleArm.create_pixels(
        jax.random.PRNGKey(seed),
        sample_obs,
        sample_action,
        encoder_type=encoder_type,
        use_proprio=True,
        image_keys=image_keys,
        policy_kwargs={
            "tanh_squash_distribution": True,
            "std_parameterization": "exp",
            "std_min": 1e-5,
            "std_max": 5,
        },
        critic_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        grasp_critic_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        policy_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        temperature_init=1e-2,
        discount=discount,
        backup_entropy=False,
        critic_ensemble_size=2,
        critic_subsample_size=None,
        reward_bias=reward_bias,
        target_entropy=target_entropy,
        augmentation_function=make_batch_augmentation_func(image_keys),
    )
    return agent


def make_sac_pixel_agent_hybrid_dual_arm(
    seed,
    sample_obs,
    sample_action,
    image_keys=("image",),
    encoder_type="resnet-pretrained",
    reward_bias=0.0,
    target_entropy=None,
    discount=0.97,
):
    agent = SACAgentHybridDualArm.create_pixels(
        jax.random.PRNGKey(seed),
        sample_obs,
        sample_action,
        encoder_type=encoder_type,
        use_proprio=True,
        image_keys=image_keys,
        policy_kwargs={
            "tanh_squash_distribution": True,
            "std_parameterization": "exp",
            "std_min": 1e-5,
            "std_max": 5,
        },
        critic_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        grasp_critic_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        policy_network_kwargs={
            "activations": nn.tanh,
            "use_layer_norm": True,
            "hidden_dims": [256, 256],
        },
        temperature_init=1e-2,
        discount=discount,
        backup_entropy=False,
        critic_ensemble_size=2,
        critic_subsample_size=None,
        reward_bias=reward_bias,
        target_entropy=target_entropy,
        augmentation_function=make_batch_augmentation_func(image_keys),
    )
    return agent


def linear_schedule(step):
    init_value = 10.0
    end_value = 50.0
    decay_steps = 15_000


    linear_step = jnp.minimum(step, decay_steps)
    decayed_value = init_value + (end_value - init_value) * (linear_step / decay_steps)
    return decayed_value
    
def make_batch_augmentation_func(image_keys) -> callable:

    def data_augmentation_fn(rng, observations):
        for pixel_key in image_keys:
            observations = observations.copy(
                add_or_replace={
                    pixel_key: batched_random_crop(
                        observations[pixel_key], rng, padding=4, num_batch_dims=2
                    )
                }
            )
        return observations
    
    def augment_batch(batch: Batch, rng: PRNGKey) -> Batch:
        rng, obs_rng, next_obs_rng = jax.random.split(rng, 3)
        obs = data_augmentation_fn(obs_rng, batch["observations"])
        next_obs = data_augmentation_fn(next_obs_rng, batch["next_observations"])
        batch = batch.copy(
            add_or_replace={
                "observations": obs,
                "next_observations": next_obs,
            }
        )
        return batch
    
    return augment_batch


def make_trainer_config(port_number: int = 5588, broadcast_port: int = 5589):
    return TrainerConfig(
        port_number=port_number,
        broadcast_port=broadcast_port,
        request_types=["send-stats"],
    )


def make_wandb_logger(
    project: str = "hil-serl",
    description: str = "serl_launcher",
    debug: bool = False,
):
    wandb_config = WandBLogger.get_default_config()
    wandb_config.update(
        {
            "project": project,
            "exp_descriptor": description,
            "tag": description,
        }
    )
    wandb_logger = WandBLogger(
        wandb_config=wandb_config,
        variant={},
        debug=debug,
    )
    return wandb_logger
