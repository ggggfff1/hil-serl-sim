"""Extensible data pipeline for SERL training.

Design principle: the replay buffer always stores **raw** transitions exactly
as the environment produces them.  The pipeline is a *view layer* applied
at two points only:

1. **Learner** — when a batch is sampled from the buffer, ``normalize_batch``
   maps raw actions / observations into the space the agent was built for
   (e.g. actions → [-1, 1]).
2. **Actor**  — ``denormalize_action`` converts the agent's normalised output
   back to the environment's native action space before ``env.step()``.

Usage
-----
>>> pipeline = build_pipeline(env, config, action_mode="absolute")
>>>
>>> # Learner: sample → normalise → agent.update
>>> batch = pipeline.normalize_batch(next(replay_iterator))
>>>
>>> # Actor: agent output → denormalise → env.step
>>> env_action = pipeline.denormalize_action(policy_action, obs=obs)
"""

from __future__ import annotations

from abc import ABC
from typing import List, Optional

import gymnasium as gym
import jax.numpy as jnp
import numpy as np
from flax.core import frozen_dict
import flax.core as flax_core
import copy

# ======================================================================
#  Base class
# ======================================================================

class Transform(ABC):
    """Base class for a single reversible data transform.

    Subclasses override only the methods they need.  Every method has a
    default identity implementation so unused directions are no-ops.

    Context parameters (``obs``, ``observations``, ``batch``) are
    keyword-only and default to ``None`` so that existing subclasses
    (e.g. ``ActionNormalizer``) work without modification.
    """

    # --- numpy (single-sample, used in the actor) ---

    def forward_action(self, action: np.ndarray, *, obs=None) -> np.ndarray:
        """raw action → normalised action.  *obs* is optional context."""
        return action

    def inverse_action(self, action: np.ndarray, *, obs=None) -> np.ndarray:
        """normalised action → raw action.  *obs* is optional context."""
        return action

    def forward_obs(self, obs):
        """raw observation dict → normalised observation dict."""
        return obs

    def inverse_obs(self, obs):
        """normalised observation dict → raw observation dict."""
        return obs

    # --- jax (batched, used in the learner after sampling) ---

    def forward_action_jax(self, action: jnp.ndarray, *,
                           observations=None) -> jnp.ndarray:
        """Batched forward on JAX arrays.  *observations* is optional context."""
        return jnp.asarray(self.forward_action(np.asarray(action)))

    def forward_action_chunks_jax(self, chunks: jnp.ndarray, *,
                                  batch=None) -> jnp.ndarray:
        """Forward for action chunks ``(B, T, D)``.

        Default: flatten to ``(B*T, D)``, apply ``forward_action_jax``,
        reshape back.  Override for transforms that need per-timestep
        context (e.g. ``AbsoluteToDeltaTransform``).
        """
        orig_shape = chunks.shape
        flat = chunks.reshape(-1, orig_shape[-1])
        flat = self.forward_action_jax(flat)
        return flat.reshape(orig_shape)

    def inverse_action_jax(self, action: jnp.ndarray) -> jnp.ndarray:
        return jnp.asarray(self.inverse_action(np.asarray(action)))

    def forward_reward_jax(self, reward: jnp.ndarray) -> jnp.ndarray:
        """Batched reward transform.  Default is identity."""
        return reward

    # --- spaces ---

    def transform_action_space(self, space: gym.Space) -> gym.Space:
        return space

    def transform_obs_space(self, space: gym.Space) -> gym.Space:
        return space


# ======================================================================
#  Concrete transforms
# ======================================================================

class ActionNormalizer(Transform):
    """Linearly map actions between ``[low, high]`` ↔ ``[-1, 1]``.

    forward (for training) : [low, high] → [-1, 1]
    inverse (for env.step) : [-1, 1]    → [low, high]
    """

    def __init__(self, action_space: gym.spaces.Box):
        self.low = action_space.low.astype(np.float32)
        self.high = action_space.high.astype(np.float32)
        self._range = np.where(
            self.high - self.low < 1e-8, 1.0, self.high - self.low
        ).astype(np.float32)

        self._jlow = jnp.asarray(self.low)
        self._jrange = jnp.asarray(self._range)

    def forward_action(self, action, **_kw):
        return (2.0 * (action - self.low) / self._range - 1.0).astype(np.float32)

    def inverse_action(self, action, **_kw):
        return ((action + 1.0) / 2.0 * self._range + self.low).astype(np.float32)

    def forward_action_jax(self, action, **_kw):
        return 2.0 * (action - self._jlow) / self._jrange - 1.0

    def inverse_action_jax(self, action):
        return (action + 1.0) / 2.0 * self._jrange + self._jlow

    def transform_action_space(self, space):
        return gym.spaces.Box(
            low=-np.ones_like(space.low),
            high=np.ones_like(space.high),
            dtype=np.float32,
        )


class AbsoluteToDeltaTransform(Transform):
    """Convert absolute joint actions ↔ delta (relative to current joint_pos).

    Forward : absolute → clipped delta
    Inverse : delta + current_pos → absolute
    """

    def __init__(self, joint_dim: int, max_delta: np.ndarray,
                 joint_pos_slice: slice = slice(6, 12)):
        """
        Args:
            joint_dim: Number of joint dimensions (e.g. 6).
            max_delta: Per-joint maximum delta, shape ``(joint_dim,)``.
            joint_pos_slice: Slice into the flat state vector to extract
                joint_pos.  Default ``slice(6, 12)`` matches
                ``SERLObsWrapper`` with
                ``proprio_keys=["joint_pos", "joint_delta"]`` (Gymnasium
                alphabetical flatten order: joint_delta 0:6, joint_pos 6:12).
        """
        self.joint_dim = joint_dim
        self.max_delta = np.asarray(max_delta, dtype=np.float32)
        self.joint_pos_slice = joint_pos_slice
        self._jmax = jnp.asarray(self.max_delta)

    def _extract_joint_pos_np(self, obs) -> np.ndarray:
        """Extract joint_pos from a single observation (numpy)."""
        state = np.asarray(obs["state"]).flatten()
        return state[self.joint_pos_slice].astype(np.float32)

    def _extract_joint_pos_jax(self, observations) -> jnp.ndarray:
        """Extract joint_pos from batched observations (JAX).

        Handles shape ``(B, obs_horizon, state_dim)`` or ``(B, state_dim)``.
        """
        state = observations["state"]
        if state.ndim == 3:
            state = state[:, -1, :]
        return state[..., self.joint_pos_slice]

    # --- numpy (single-sample) ---

    def forward_action(self, action, *, obs=None):
        if obs is None:
            raise ValueError("AbsoluteToDeltaTransform.forward_action requires obs=...")
        joint_pos = self._extract_joint_pos_np(obs)
        delta = np.asarray(action, dtype=np.float32) - joint_pos
        return np.clip(delta, -self.max_delta, self.max_delta)

    def inverse_action(self, action, *, obs=None):
        if obs is None:
            raise ValueError("AbsoluteToDeltaTransform.inverse_action requires obs=...")
        joint_pos = self._extract_joint_pos_np(obs)
        return joint_pos + np.asarray(action, dtype=np.float32)

    # --- jax (batched) ---

    def forward_action_jax(self, action, *, observations=None):
        if observations is None:
            raise ValueError(
                "AbsoluteToDeltaTransform.forward_action_jax requires observations=..."
            )
        joint_pos = self._extract_joint_pos_jax(observations)
        delta = action - joint_pos
        return jnp.clip(delta, -self._jmax, self._jmax)

    def forward_action_chunks_jax(self, chunks, *, batch=None):
        """action_chunks ``(B, T, D)`` → delta chunks."""
        if batch is None or "state_chunks" not in batch:
            raise ValueError(
                "AbsoluteToDeltaTransform.forward_action_chunks_jax requires "
                "batch['state_chunks']. Ensure sample_action_chunks provides it."
            )
        state_chunks = batch["state_chunks"]  # (B, T, state_dim)
        joint_pos_chunks = state_chunks[..., self.joint_pos_slice]  # (B, T, joint_dim)
        delta = chunks - joint_pos_chunks
        return jnp.clip(delta, -self._jmax, self._jmax)

    # --- spaces ---

    def transform_action_space(self, space):
        return gym.spaces.Box(
            low=-self.max_delta, high=self.max_delta, dtype=np.float32
        )


class RewardBias(Transform):
    """Add a constant bias to rewards: r' = r + bias.

    Useful for shifting sparse {0, 1} rewards to {-1, 0}.
    """

    def __init__(self, bias: float = -1.0):
        self.bias = bias
        self._jbias = jnp.asarray(bias, dtype=jnp.float32)

    def forward_reward_jax(self, reward):
        return reward + self._jbias


class StateNormalizer(Transform):
    """Per-dimension affine normalisation of the ``state`` vector.

    forward : (state − mean) / std
    inverse : state × std + mean
    """

    def __init__(self, mean: np.ndarray, std: np.ndarray, key: str = "state"):
        self.mean = mean.astype(np.float32)
        self.std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
        self.key = key
        self._jmean = jnp.asarray(self.mean)
        self._jstd = jnp.asarray(self.std)

    @classmethod
    def from_transitions(cls, transitions: list, key: str = "state"):
        states = np.array([t["observations"][key].flatten() for t in transitions])
        return cls(states.mean(axis=0), states.std(axis=0), key=key)

    def forward_obs(self, obs):
        if self.key not in obs:
            return obs
        obs = obs.copy()
        s = obs[self.key]
        shape = s.shape
        obs[self.key] = ((s.reshape(-1, len(self.mean)) - self.mean) / self.std).reshape(shape).astype(np.float32)
        return obs

    def inverse_obs(self, obs):
        if self.key not in obs:
            return obs
        obs = obs.copy()
        s = obs[self.key]
        shape = s.shape
        obs[self.key] = (s.reshape(-1, len(self.mean)) * self.std + self.mean).reshape(shape).astype(np.float32)
        return obs


# ======================================================================
#  Pipeline
# ======================================================================

class DataPipeline:
    """Ordered chain of :class:`Transform` objects.

    ``normalize_*``  applies transforms **forward** (in order).
    ``denormalize_*`` applies transforms **inverse** (in reverse order).
    """

    def __init__(self, transforms: Optional[List[Transform]] = None):
        self.transforms: List[Transform] = list(transforms or [])

    def add(self, transform: Transform) -> "DataPipeline":
        self.transforms.append(transform)
        return self

    @property
    def is_identity(self) -> bool:
        return len(self.transforms) == 0

    # ------------------------------------------------------------------
    #  Numpy (single sample) — used in the **actor**
    # ------------------------------------------------------------------

    def normalize_action(self, action: np.ndarray, obs=None) -> np.ndarray:
        for t in self.transforms:
            action = t.forward_action(action, obs=obs)
        return action

    def denormalize_action(self, action, obs=None) -> np.ndarray:
        """Accepts both np.ndarray and jnp.ndarray (auto-converts)."""
        action = np.asarray(action)
        for t in reversed(self.transforms):
            action = t.inverse_action(action, obs=obs)
        return action

    # ------------------------------------------------------------------
    #  JAX batched — used in the **learner** after sampling
    # ------------------------------------------------------------------

    def normalize_batch(self, batch):
        """Normalise a sampled batch (FrozenDict of JAX arrays) **in-place safe**.

        Transforms ``batch["actions"]`` and ``batch["action_chunks"]`` (if present)
        through the pipeline's forward path.
        Returns a new FrozenDict with normalized actions.
        """
        if self.is_identity:
            return batch

        if isinstance(batch, frozen_dict.FrozenDict):
            mutable = flax_core.unfreeze(batch)
        else:
            mutable = copy.deepcopy(dict(batch))

        # --- single actions ---
        if "actions" in mutable:
            actions = mutable["actions"]
            for t in self.transforms:
                actions = t.forward_action_jax(
                    actions, observations=mutable.get("observations")
                )
            mutable["actions"] = actions

        # --- action chunks: (batch, chunk_size, action_dim) ---
        if "action_chunks" in mutable:
            chunks = mutable["action_chunks"]
            for t in self.transforms:
                chunks = t.forward_action_chunks_jax(chunks, batch=mutable)
            mutable["action_chunks"] = chunks

        # --- rewards ---
        if "rewards" in mutable:
            rewards = mutable["rewards"]
            for t in self.transforms:
                rewards = t.forward_reward_jax(rewards)
            mutable["rewards"] = rewards

        return frozen_dict.freeze(mutable)

    # ------------------------------------------------------------------
    #  Spaces — so the agent is built for the normalised range
    # ------------------------------------------------------------------

    def get_action_space(self, action_space: gym.Space) -> gym.Space:
        for t in self.transforms:
            action_space = t.transform_action_space(action_space)
        return action_space

    def get_obs_space(self, obs_space: gym.Space) -> gym.Space:
        for t in self.transforms:
            obs_space = t.transform_obs_space(obs_space)
        return obs_space


# ======================================================================
#  Pipeline factory
# ======================================================================

def build_pipeline(
    env,
    config,
    action_mode: str = "absolute",
) -> DataPipeline:
    """Construct a :class:`DataPipeline` based on the action mode.

    Args:
        env: Wrapped gym environment (after SERLObsWrapper / ChunkingWrapper).
        config: Experiment ``TrainConfig`` instance.
        action_mode: ``"absolute"`` or ``"delta"``.

    Returns:
        Configured :class:`DataPipeline`.
    """
    pipeline = DataPipeline()

    if action_mode == "delta":
        base_env = env
        while hasattr(base_env, "env"):
            base_env = base_env.env

        joint_pos_slice = getattr(config, "joint_pos_slice", slice(6, 12))
        joint_dim = getattr(config, "joint_dim", 6)

        max_delta = getattr(config, "max_delta", None)
        if max_delta is not None:
            max_delta = np.asarray(max_delta, dtype=np.float32)
        else:
            qpos_low = np.asarray(base_env._qpos_min, dtype=np.float32)
            qpos_high = np.asarray(base_env._qpos_max, dtype=np.float32)
            max_delta = (qpos_high - qpos_low) / 2.0

        pipeline.add(AbsoluteToDeltaTransform(
            joint_dim=joint_dim,
            max_delta=max_delta,
            joint_pos_slice=joint_pos_slice,
        ))
        print(f"[Pipeline] action_mode=delta, max_delta={max_delta}, "
              f"joint_pos_slice={joint_pos_slice}")
    elif action_mode != "absolute":
        raise ValueError(
            f"Unknown action_mode={action_mode!r}. Expected 'absolute' or 'delta'."
        )

    transformed_space = pipeline.get_action_space(env.action_space)
    al, ah = transformed_space.low, transformed_space.high
    if not (np.allclose(al, -1.0) and np.allclose(ah, 1.0)):
        pipeline.add(ActionNormalizer(transformed_space))
        print(f"[Pipeline] ActionNormalizer: [{al.min():.4f}..{ah.max():.4f}] -> [-1, 1]")
    else:
        print(f"[Pipeline] Action space already [-1, 1], skipping ActionNormalizer")

    return pipeline
