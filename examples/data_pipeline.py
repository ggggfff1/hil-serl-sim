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
>>> pipeline = DataPipeline()
>>> pipeline.add(ActionNormalizer(env.action_space))
>>>
>>> # Learner: sample → normalise → agent.update
>>> batch = pipeline.normalize_batch(next(replay_iterator))
>>>
>>> # Actor: agent output → denormalise → env.step
>>> env_action = pipeline.denormalize_action(policy_action)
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
    """

    # --- numpy (single-sample, used in the actor) ---

    def forward_action(self, action: np.ndarray) -> np.ndarray:
        """raw action → normalised action."""
        return action

    def inverse_action(self, action: np.ndarray) -> np.ndarray:
        """normalised action → raw action."""
        return action

    def forward_obs(self, obs):
        """raw observation dict → normalised observation dict."""
        return obs

    def inverse_obs(self, obs):
        """normalised observation dict → raw observation dict."""
        return obs

    # --- jax (batched, used in the learner after sampling) ---

    def forward_action_jax(self, action: jnp.ndarray) -> jnp.ndarray:
        """Batched forward on JAX arrays.  Default falls back to numpy impl."""
        return jnp.asarray(self.forward_action(np.asarray(action)))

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

        # Pre-compute JAX constants (placed on default device once)
        self._jlow = jnp.asarray(self.low)
        self._jrange = jnp.asarray(self._range)

    # numpy
    def forward_action(self, action):
        return (2.0 * (action - self.low) / self._range - 1.0).astype(np.float32)

    def inverse_action(self, action):
        return ((action + 1.0) / 2.0 * self._range + self.low).astype(np.float32)

    # jax (avoids device round-trips, supports arbitrary batch dims)
    def forward_action_jax(self, action):
        return 2.0 * (action - self._jlow) / self._jrange - 1.0

    def inverse_action_jax(self, action):
        return (action + 1.0) / 2.0 * self._jrange + self._jlow

    def transform_action_space(self, space):
        return gym.spaces.Box(
            low=-np.ones_like(space.low),
            high=np.ones_like(space.high),
            dtype=np.float32,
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

    def normalize_action(self, action: np.ndarray) -> np.ndarray:
        for t in self.transforms:
            action = t.forward_action(action)
        return action

    def denormalize_action(self, action) -> np.ndarray:
        """Accepts both np.ndarray and jnp.ndarray (auto-converts)."""
        action = np.asarray(action)
        for t in reversed(self.transforms):
            action = t.inverse_action(action)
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

        # Use flax.core.unfreeze for compatibility across Flax versions
        if isinstance(batch, frozen_dict.FrozenDict):
            mutable = flax_core.unfreeze(batch)
        else:
            mutable = copy.deepcopy(dict(batch))

        # --- single actions ---
        if "actions" in mutable:
            actions = mutable["actions"]
            for t in self.transforms:
                actions = t.forward_action_jax(actions)
            mutable["actions"] = actions

        # --- action chunks: (batch, chunk_size, action_dim) ---
        if "action_chunks" in mutable:
            chunks = mutable["action_chunks"]
            orig_shape = chunks.shape
            # Flatten to (batch * chunk_size, action_dim) for normalization
            flat = chunks.reshape(-1, orig_shape[-1])
            for t in self.transforms:
                flat = t.forward_action_jax(flat)
            mutable["action_chunks"] = flat.reshape(orig_shape)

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
