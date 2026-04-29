"""Extensible data pipeline for SERL training.

Design principle: the replay buffer always stores **raw** transitions exactly
as the environment produces them.  The pipeline is a *view layer* applied
at two points only:

1. **Learner** — when a batch is sampled from the buffer, ``normalize_batch``
   maps raw actions / observations into the space the agent was built for
   (e.g. actions → [-1, 1]).
2. **Actor**  — ``denormalize_action`` converts the agent's normalised output
   back to the environment's native action space before ``env.step()``.

EE-mode policy (``action_mode="ee_absolute"``)
----------------------------------------------
World-frame end-effector control is **not** implemented as a pipeline
transform here.  Doing FK/IK inside the learner doubled training time
because of the per-batch FK on every state and per-batch FK on every
action.  Instead:

* The *environment* exposes a 7-D EE action space directly via
  :class:`so101_env.envs.wrappers.EEActionWrapper`, which performs IK at
  actor frequency only.
* The *replay buffer* stores 24-D ``state`` (joint_pos + joint_delta +
  tcp_pose + tcp_delta, alphabetical flatten order) and 7-D EE actions
  produced at collection time (or by
  ``tools/migrate_transitions_to_eef.py`` for legacy joint-only data).

The pipeline therefore needs to do **only** action normalization for EE
mode, identical to the absolute-joint mode.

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

import copy
from abc import ABC
from typing import List, Optional

import gymnasium as gym
import jax.numpy as jnp
import numpy as np
import flax.core as flax_core
from flax.core import frozen_dict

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

    def forward_obs_jax(self, observations):
        """Batched forward on JAX observation dicts.

        ``observations`` is typically a (Frozen)Dict mapping keys
        (``"state"``, image keys) to JAX arrays of shape ``(B, ...)``.

        Default implementation is the identity; subclasses that need to
        rewrite ``state`` (e.g. :class:`StateNormalizer`) should
        override this.
        """
        return observations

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
        """Accepts both np.ndarray and jnp.ndarray (auto-converts).

        ``obs`` should be the **raw** environment observation (i.e. the
        same dict the env emits), not the post-``normalize_obs`` dict —
        transforms like :class:`AbsoluteToDeltaTransform` read joint state
        from it.
        """
        action = np.asarray(action)
        for t in reversed(self.transforms):
            action = t.inverse_action(action, obs=obs)
        return action

    def normalize_obs(self, obs):
        """Apply each transform's ``forward_obs`` in pipeline order.

        Call on the raw observation emitted by ``env.step()`` / ``reset()``
        before passing it to the agent (which is built for the normalised
        observation space).  Returns a *new* dict; ``obs`` is not mutated.
        """
        for t in self.transforms:
            obs = t.forward_obs(obs)
        return obs

    def denormalize_obs(self, obs):
        """Inverse of :meth:`normalize_obs` (each transform in reverse)."""
        for t in reversed(self.transforms):
            obs = t.inverse_obs(obs)
        return obs

    def reset_actor_state(self):
        """Forget any per-episode state cached by transforms.

        No transforms currently cache per-episode state, but this is kept
        as a stable hook in case future transforms add stateful actor-side
        caching.
        """
        for t in self.transforms:
            reset_fn = getattr(t, "reset", None)
            if callable(reset_fn):
                reset_fn()

    # ------------------------------------------------------------------
    #  JAX batched — used in the **learner** after sampling
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_forward_obs(transform, obs):
        """Run ``transform.forward_obs_jax`` on a (Frozen)Dict of obs."""
        if obs is None:
            return obs
        if isinstance(obs, frozen_dict.FrozenDict):
            obs = flax_core.unfreeze(obs)
        elif isinstance(obs, dict):
            obs = dict(obs)
        else:
            return obs
        return transform.forward_obs_jax(obs)

    def normalize_batch(self, batch):
        """Normalise a sampled batch (FrozenDict of JAX arrays) **in-place safe**.

        Each transform is applied **in pipeline order** to:
          - ``observations`` / ``next_observations`` via ``forward_obs_jax``
          - ``actions`` via ``forward_action_jax`` (with obs context)
          - ``action_chunks`` via ``forward_action_chunks_jax``
          - ``rewards`` via ``forward_reward_jax``

        Note that this means later transforms see the *post-transform*
        state in their ``observations`` argument.  This is consistent
        with the actor path where every transform applies forward in
        order on the same single observation.
        """
        if self.is_identity:
            return batch

        if isinstance(batch, frozen_dict.FrozenDict):
            mutable = flax_core.unfreeze(batch)
        else:
            mutable = copy.deepcopy(dict(batch))

        obs = mutable.get("observations")
        next_obs = mutable.get("next_observations")
        actions = mutable.get("actions")
        chunks = mutable.get("action_chunks")
        rewards = mutable.get("rewards")

        for t in self.transforms:
            if obs is not None:
                obs = self._apply_forward_obs(t, obs)
            if next_obs is not None:
                next_obs = self._apply_forward_obs(t, next_obs)
            if actions is not None:
                actions = t.forward_action_jax(actions, observations=obs)
            if chunks is not None:
                chunks = t.forward_action_chunks_jax(chunks, batch=mutable)
            if rewards is not None:
                rewards = t.forward_reward_jax(rewards)

        if obs is not None:
            mutable["observations"] = obs
        if next_obs is not None:
            mutable["next_observations"] = next_obs
        if actions is not None:
            mutable["actions"] = actions
        if chunks is not None:
            mutable["action_chunks"] = chunks
        if rewards is not None:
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
        action_mode: ``"absolute"``, ``"delta"`` or ``"ee_absolute"``.

    Notes
    -----
    * ``"absolute"`` and ``"ee_absolute"`` are pipeline-equivalent: in both
      cases the env exposes the right action space (joint-abs for
      ``"absolute"``, world-frame EE-abs for ``"ee_absolute"`` — the
      latter via :class:`so101_env.envs.wrappers.EEActionWrapper`) and
      the pipeline's only job is action normalization to ``[-1, 1]``.
    * ``"delta"`` adds a stateful :class:`AbsoluteToDeltaTransform` that
      converts absolute joint actions to deltas relative to the current
      ``joint_pos`` (read from ``observations["state"][joint_pos_slice]``).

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
    elif action_mode == "ee_absolute":
        # No in-pipeline FK/IK: the env is wrapped with
        # ``EEActionWrapper`` (so ``env.action_space`` is already 7-D
        # world-frame EE), and the replay buffer stores 7-D EE actions
        # produced at collection time / by ``migrate_transitions_to_eef.py``.
        # All this branch needs is action normalization (added below).
        print(
            "[Pipeline] action_mode=ee_absolute (env exposes 7-D EE action "
            "space via EEActionWrapper; pipeline normalises to [-1, 1] only)"
        )
    elif action_mode != "absolute":
        raise ValueError(
            f"Unknown action_mode={action_mode!r}. Expected 'absolute', "
            "'delta', or 'ee_absolute'."
        )

    transformed_space = pipeline.get_action_space(env.action_space)
    al, ah = transformed_space.low, transformed_space.high
    if not (np.allclose(al, -1.0) and np.allclose(ah, 1.0)):
        pipeline.add(ActionNormalizer(transformed_space))
        print(f"[Pipeline] ActionNormalizer: [{al.min():.4f}..{ah.max():.4f}] -> [-1, 1]")
    else:
        print(f"[Pipeline] Action space already [-1, 1], skipping ActionNormalizer")

    return pipeline
