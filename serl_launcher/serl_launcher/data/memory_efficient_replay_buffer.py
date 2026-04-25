import copy
from typing import Iterable, Optional, Tuple

import gymnasium as gym
import numpy as np
from serl_launcher.data.dataset import DatasetDict, _sample
from serl_launcher.data.replay_buffer import ReplayBuffer
from flax.core import frozen_dict
from gymnasium.spaces import Box
import collections
import jax


class MemoryEfficientReplayBuffer(ReplayBuffer):
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        capacity: int,
        pixel_keys: Tuple[str, ...] = ("pixels",),
        include_next_actions: Optional[bool] = False,
        include_grasp_penalty: Optional[bool] = False,
        include_task_id: Optional[bool] = False,
    ):
        self.pixel_keys = pixel_keys

        observation_space = copy.deepcopy(observation_space)
        self._num_stack = None
        for pixel_key in self.pixel_keys:
            pixel_obs_space = observation_space.spaces[pixel_key]
            if self._num_stack is None:
                self._num_stack = pixel_obs_space.shape[0]
            else:
                assert self._num_stack == pixel_obs_space.shape[0]
            self._unstacked_dim_size = pixel_obs_space.shape[-1]
            low = pixel_obs_space.low[0]
            high = pixel_obs_space.high[0]
            unstacked_pixel_obs_space = Box(
                low=low, high=high, dtype=pixel_obs_space.dtype
            )
            observation_space.spaces[pixel_key] = unstacked_pixel_obs_space

        next_observation_space_dict = copy.deepcopy(observation_space.spaces)
        for pixel_key in self.pixel_keys:
            next_observation_space_dict.pop(pixel_key)
        next_observation_space = gym.spaces.Dict(next_observation_space_dict)

        self._first = True
        self._is_correct_index = np.full(capacity, False, dtype=bool)

        # Cached episode boundaries used by ``sample_action_chunks``. They are
        # lazily computed on the first sample call and *invalidated* by
        # ``insert()`` so that online training picks up newly inserted
        # transitions (see ``_invalidate_chunk_boundaries``).
        # ``_chunk_cache_size`` / ``_chunk_cache_insert_idx`` act as a
        # defensive version-stamp so that even if a future code path forgets
        # to invalidate, stale caches are still detected.
        self._chunk_ep_starts: Optional[np.ndarray] = None
        self._chunk_ep_ends: Optional[np.ndarray] = None
        self._chunk_cache_size: int = -1
        self._chunk_cache_insert_idx: int = -1

        super().__init__(
            observation_space,
            action_space,
            capacity,
            next_observation_space=next_observation_space,
            include_next_actions=include_next_actions,
            include_grasp_penalty=include_grasp_penalty,
            include_task_id=include_task_id,
        )

    def insert(self, data_dict: DatasetDict):
        if self._insert_index == 0 and self._capacity == len(self) and not self._first:
            indxs = np.arange(len(self) - self._num_stack, len(self))
            for indx in indxs:
                element = super().sample(1, indx=indx)
                self._is_correct_index[self._insert_index] = False
                super().insert(element)

        data_dict = data_dict.copy()
        data_dict["observations"] = data_dict["observations"].copy()
        data_dict["next_observations"] = data_dict["next_observations"].copy()

        obs_pixels = {}
        next_obs_pixels = {}
        for pixel_key in self.pixel_keys:
            obs_pixels[pixel_key] = data_dict["observations"].pop(pixel_key)
            next_obs_pixels[pixel_key] = data_dict["next_observations"].pop(pixel_key)

        if self._first:
            for i in range(self._num_stack):
                for pixel_key in self.pixel_keys:
                    data_dict["observations"][pixel_key] = obs_pixels[pixel_key][i]

                self._is_correct_index[self._insert_index] = False
                super().insert(data_dict)

        for pixel_key in self.pixel_keys:
            data_dict["observations"][pixel_key] = next_obs_pixels[pixel_key][-1]

        self._first = data_dict["dones"]

        self._is_correct_index[self._insert_index] = True
        super().insert(data_dict)

        for i in range(self._num_stack):
            indx = (self._insert_index + i) % len(self)
            self._is_correct_index[indx] = False

        # A new transition (and possibly a new ``dones`` flag) has been
        # appended / overwritten, so the cached episode boundaries used by
        # ``sample_action_chunks`` are stale. Without this invalidation,
        # online-collected indices would be clamped to demo-only boundaries
        # and yield batches whose action_chunks / state_chunks / rewards /
        # next_observations are silently replaced by the last demo frame.
        self._invalidate_chunk_boundaries()

    def _invalidate_chunk_boundaries(self):
        """Mark cached episode boundaries as stale.

        Called from ``insert`` so that the next ``sample_action_chunks``
        recomputes boundaries over the full (demo + online) buffer.
        """
        self._chunk_ep_starts = None
        self._chunk_ep_ends = None

    def sample(
        self,
        batch_size: int,
        keys: Optional[Iterable[str]] = None,
        indx: Optional[np.ndarray] = None,
        pack_obs_and_next_obs: bool = False,
    ) -> frozen_dict.FrozenDict:
        """Samples from the replay buffer.

        Args:
            batch_size: Minibatch size.
            keys: Keys to sample.
            indx: Take indices instead of sampling.
            pack_obs_and_next_obs: whether to pack img and next_img into one image.
                It's useful when they have overlapping frames.

        Returns:
            A frozen dictionary.
        """

        if indx is None:
            if hasattr(self.np_random, "integers"):
                indx = self.np_random.integers(len(self), size=batch_size)
            else:
                indx = self.np_random.randint(len(self), size=batch_size)

            for i in range(batch_size):
                while not self._is_correct_index[indx[i]]:
                    if hasattr(self.np_random, "integers"):
                        indx[i] = self.np_random.integers(len(self))
                    else:
                        indx[i] = self.np_random.randint(len(self))
        else:
            raise NotImplementedError()

        if keys is None:
            keys = self.dataset_dict.keys()
        else:
            assert "observations" in keys

        keys = list(keys)
        keys.remove("observations")
        batch = super().sample(batch_size, keys, indx)
        batch = batch.unfreeze()

        obs_keys = self.dataset_dict["observations"].keys()
        obs_keys = list(obs_keys)
        for pixel_key in self.pixel_keys:
            obs_keys.remove(pixel_key)

        batch["observations"] = {}
        for k in obs_keys:
            batch["observations"][k] = _sample(
                self.dataset_dict["observations"][k], indx
            )

        for pixel_key in self.pixel_keys:
            obs_pixels = self.dataset_dict["observations"][pixel_key]
            obs_pixels = np.lib.stride_tricks.sliding_window_view(
                obs_pixels, self._num_stack + 1, axis=0
            )
            obs_pixels = obs_pixels[indx - self._num_stack]
            # transpose from (B, H, W, C, T) to (B, T, H, W, C) to follow jaxrl_m convention
            obs_pixels = obs_pixels.transpose((0, 4, 1, 2, 3))

            if pack_obs_and_next_obs:
                batch["observations"][pixel_key] = obs_pixels
            else:
                batch["observations"][pixel_key] = obs_pixels[:, :-1, ...]
                if "next_observations" in keys:
                    batch["next_observations"][pixel_key] = obs_pixels[:, 1:, ...]

        return frozen_dict.freeze(batch)

    def sample_action_chunks(
        self,
        batch_size: int,
        chunk_size: int,
        keys: Optional[Iterable[str]] = None,
        discount: float = 0.99,
        reward_bias: float = 0.0,
    ) -> frozen_dict.FrozenDict:
        """Sample batches with action chunks for BC and chunk-level TD training.

        This method handles the memory-efficient image storage correctly,
        sampling observations at the starting index and building action chunks.

        For chunk-level TD learning (ACVFRL / ACFQL critics), the batch also
        contains:
          - ``chunk_rewards``: discounted cumulative reward over the chunk,
            ``sum_{i=0}^{T-1} gamma^i * (r_{t+i} + reward_bias) * mask_prefix_i``.
          - ``chunk_masks_final``: (B,) mask at the end of the chunk
            (product of per-step masks over the whole chunk).
          - ``chunk_next_observations``: state at time ``t + chunk_size``,
            i.e. the state *after* executing the full chunk. Clamped to the
            episode end when the sampled chunk exceeds the episode length.

        Args:
            batch_size: Number of transitions to sample.
            chunk_size: Number of actions in each chunk.
            keys: Optional subset of keys to include.
            discount: Discount factor used to compute ``chunk_rewards``.
            reward_bias: Constant added to EACH per-step reward BEFORE the
                discounted chunk-cumulative reward is computed. For sparse
                {0, 1} rewards shifted to {-1, 0}, pass ``reward_bias=-1.0``.
                This must be applied per-step (not on the already-accumulated
                chunk reward) in order to preserve the correct TD fixed point.

        Returns:
            FrozenDict with observations, next_observations (single-step),
            chunk_next_observations (s_{t+T}), action_chunks, chunk_valid,
            chunk_masks, chunk_rewards, chunk_masks_final, rewards, masks.
        """
        # (Re)compute episode boundaries if the cache is missing or stale.
        # The cache is primarily invalidated by ``insert`` (see
        # ``_invalidate_chunk_boundaries``); the ``_chunk_cache_size`` /
        # ``_chunk_cache_insert_idx`` version-stamp below is a defensive
        # fallback for any future code path that mutates buffer contents
        # without going through ``insert``.
        if (
            self._chunk_ep_starts is None
            or self._chunk_cache_size != len(self)
            or self._chunk_cache_insert_idx != self._insert_index
        ):
            self._compute_chunk_boundaries()
        
        # Sample valid starting indices
        if hasattr(self.np_random, "integers"):
            indx = self.np_random.integers(len(self), size=batch_size)
        else:
            indx = self.np_random.randint(len(self), size=batch_size)
        
        # Make sure sampled indices are valid for memory-efficient buffer
        for i in range(batch_size):
            while not self._is_correct_index[indx[i]]:
                if hasattr(self.np_random, "integers"):
                    indx[i] = self.np_random.integers(len(self))
                else:
                    indx[i] = self.np_random.randint(len(self))
        
        # Get episode boundaries for each sample
        ep_idx = np.searchsorted(self._chunk_ep_starts, indx, side='right') - 1
        ep_ends = self._chunk_ep_ends[ep_idx]
        
        # Compute chunk indices
        offsets = np.arange(chunk_size)[np.newaxis, :]
        chunk_indices = indx[:, np.newaxis] + offsets
        
        # Clamp to episode boundaries and actual buffer size
        ep_ends_expanded = ep_ends[:, np.newaxis]
        max_idx = np.minimum(ep_ends_expanded - 1, len(self) - 1)
        valid_indices = chunk_indices < ep_ends_expanded
        clamped_indices = np.minimum(chunk_indices, max_idx)
        
        # Build valid mask
        valid = valid_indices.astype(np.float32)
        
        # Sample actions for chunks
        actions = self.dataset_dict["actions"]
        action_dim = actions.shape[-1]
        action_chunks = actions[clamped_indices.flatten()].reshape(
            batch_size, chunk_size, action_dim
        )
        
        # Build per-step masks over the chunk
        if "masks" in self.dataset_dict:
            masks_data = self.dataset_dict["masks"]
            raw_chunk_masks = masks_data[clamped_indices.flatten()].reshape(
                batch_size, chunk_size
            ).astype(np.float32)
        else:
            raw_chunk_masks = np.ones((batch_size, chunk_size), dtype=np.float32)

        # prefix mask: once a done is encountered OR we fall off the episode,
        # all subsequent entries are 0.
        effective_masks_chunk = raw_chunk_masks * valid
        prefix_mask = np.minimum.accumulate(effective_masks_chunk, axis=1)
        # Per-step ``masks`` (kept as (B, T) for backward compat with code that
        # reads ``masks[..., -1]``). The final entry is the product of all
        # per-step masks and valid flags => 0 if the chunk hit done or ran off
        # the episode, 1 otherwise.
        masks = prefix_mask

        # ---- Chunk-level cumulative discounted reward ----
        # For ACVFRL / ACFQL chunk-level TD learning we want
        #   rewards_chunk = sum_{i=0}^{T-1} γ^i * r_{t+i} * (haven't terminated before step i)
        # This mirrors qc/utils/datasets.py::sample_sequence.
        if "rewards" in self.dataset_dict:
            raw_rewards_chunk = self.dataset_dict["rewards"][
                clamped_indices.flatten()
            ].reshape(batch_size, chunk_size).astype(np.float32)
        else:
            raw_rewards_chunk = np.zeros((batch_size, chunk_size), dtype=np.float32)

        # Apply per-step reward bias BEFORE discounted accumulation. Applying a
        # constant bias to the already-accumulated chunk reward would produce
        # the wrong TD target, since the effective per-step bias then collapses
        # into a single constant instead of summing over the chunk.
        if reward_bias != 0.0:
            raw_rewards_chunk = raw_rewards_chunk + np.float32(reward_bias)

        # Contribution mask for step i: valid up to i AND not terminated before i.
        # prev_prefix_mask[:, i] = prefix_mask[:, i-1] (or 1 for i=0)
        prev_prefix_mask = np.concatenate(
            [np.ones((batch_size, 1), dtype=np.float32), prefix_mask[:, :-1]],
            axis=1,
        )
        contribution_mask = prev_prefix_mask * valid
        discount_powers = (discount ** np.arange(chunk_size)).astype(np.float32)
        chunk_cum_rewards = (
            raw_rewards_chunk * contribution_mask * discount_powers[None, :]
        ).sum(axis=1)
        chunk_final_mask = prefix_mask[:, -1]

        # Index of ``s_{t+T-1}`` in the buffer (clamped to episode end).
        last_step_idx = clamped_indices[:, -1]  # (B,)

        # ---- Sample observations directly (following sample() pattern) ----
        if keys is None:
            keys = list(self.dataset_dict.keys())
        else:
            keys = list(keys)

        # Remove observations from keys, handle them separately
        keys = [k for k in keys if k != "observations"]

        batch = {}

        # Sample non-observation keys. For ``rewards``/``masks``/``next_observations``
        # use chunk-level semantics so that downstream chunk-level TD learning is correct.
        for k in keys:
            if k == "next_observations":
                # Non-pixel ``next_observations`` at time t+T: use the stored
                # next_obs at the *last* (clamped) step of the chunk, which
                # equals ``s_{t+T}`` when the chunk fits inside the episode.
                batch["next_observations"] = {}
                for nk in self.dataset_dict["next_observations"].keys():
                    batch["next_observations"][nk] = _sample(
                        self.dataset_dict["next_observations"][nk], last_step_idx
                    )
            elif k == "rewards":
                batch["rewards"] = chunk_cum_rewards
            elif k == "masks":
                batch["masks"] = chunk_final_mask
            elif k in self.dataset_dict:
                batch[k] = _sample(self.dataset_dict[k], indx)

        # Sample observations with proper frame stacking for pixels
        obs_keys = list(self.dataset_dict["observations"].keys())
        non_pixel_obs_keys = [k for k in obs_keys if k not in self.pixel_keys]

        batch["observations"] = {}

        # Non-pixel observations (e.g., state) at current time t
        for k in non_pixel_obs_keys:
            batch["observations"][k] = _sample(self.dataset_dict["observations"][k], indx)

        # Pixel observations with frame stacking.
        # obs:      at time t      → window ending at frame t
        # next_obs: at time t+T    → window ending at frame t+T  (= last_step_idx + 1)
        for pixel_key in self.pixel_keys:
            obs_pixels_all = self.dataset_dict["observations"][pixel_key]
            windowed = np.lib.stride_tricks.sliding_window_view(
                obs_pixels_all, self._num_stack + 1, axis=0
            )
            # Current obs at time t: window indexed by (t - num_stack), take [:-1]
            obs_windows = windowed[indx - self._num_stack]
            obs_windows = obs_windows.transpose((0, 4, 1, 2, 3))
            batch["observations"][pixel_key] = obs_windows[:, :-1, ...]

            if "next_observations" in batch:
                # next obs at time t+T: window indexed by (last_step_idx - num_stack),
                # take [1:] to get the shifted (num_stack) frames ending at t+T.
                next_windows = windowed[last_step_idx - self._num_stack]
                next_windows = next_windows.transpose((0, 4, 1, 2, 3))
                batch["next_observations"][pixel_key] = next_windows[:, 1:, ...]

        # Add chunk-specific fields
        batch["action_chunks"] = action_chunks
        batch["chunk_valid"] = valid
        # chunk_masks keeps the (B, T) prefix-mask form (useful for per-step losses)
        batch["chunk_masks"] = masks
        # chunk_rewards / chunk_final_mask are the explicit chunk-level TD targets
        batch["chunk_rewards"] = chunk_cum_rewards
        batch["chunk_final_mask"] = chunk_final_mask

        # state_chunks: per-timestep state for delta action transforms
        if "state" in self.dataset_dict["observations"]:
            state_data = self.dataset_dict["observations"]["state"]
            if state_data.ndim == 3:
                # (N, obs_horizon, state_dim) → take last timestep
                state_for_chunks = state_data[clamped_indices.flatten(), -1, :]
            else:
                state_for_chunks = state_data[clamped_indices.flatten()]
            batch["state_chunks"] = state_for_chunks.reshape(
                batch_size, chunk_size, -1
            )

        return frozen_dict.freeze(batch)

    def _compute_chunk_boundaries(self):
        """Compute episode boundaries for chunk sampling.

        Also records a ``(size, insert_index)`` version-stamp so that
        ``sample_action_chunks`` can detect a stale cache even if the
        explicit ``_invalidate_chunk_boundaries`` path is ever bypassed.
        """
        actual_len = len(self)
        if actual_len == 0:
            self._chunk_ep_starts = np.array([0])
            self._chunk_ep_ends = np.array([0])
        else:
            dones = self.dataset_dict["dones"][:actual_len]
            done_indices = np.nonzero(dones)[0]

            if len(done_indices) == 0:
                self._chunk_ep_starts = np.array([0])
                self._chunk_ep_ends = np.array([actual_len])
            else:
                self._chunk_ep_starts = np.concatenate([[0], done_indices[:-1] + 1])
                self._chunk_ep_ends = done_indices + 1
                if done_indices[-1] < actual_len - 1:
                    self._chunk_ep_starts = np.append(
                        self._chunk_ep_starts, done_indices[-1] + 1
                    )
                    self._chunk_ep_ends = np.append(self._chunk_ep_ends, actual_len)

        # Record buffer "version" so stale caches can be detected even if a
        # non-``insert`` code path mutates the buffer without invalidating.
        self._chunk_cache_size = actual_len
        self._chunk_cache_insert_idx = self._insert_index

    def get_chunk_iterator(
        self,
        batch_size: int,
        chunk_size: int,
        queue_size: int = 2,
        device=None,
        discount: float = 0.99,
        reward_bias: float = 0.0,
    ):
        """Get an iterator that yields batches with action chunks.

        Similar to get_iterator but samples action chunks instead of single actions.
        Uses prefetching for better performance.

        Args:
            batch_size: Number of transitions per batch.
            chunk_size: Number of actions in each chunk.
            queue_size: Number of batches to prefetch.
            device: JAX device to place data on.
            discount: Discount factor used for chunk-level cumulative reward
                (see :meth:`sample_action_chunks`).
            reward_bias: Constant added to each per-step reward BEFORE chunk
                accumulation (see :meth:`sample_action_chunks`).

        Yields:
            FrozenDict batches with observations, action_chunks, chunk_valid, etc.
        """

        queue = collections.deque()

        def enqueue(n):
            for _ in range(n):
                data = self.sample_action_chunks(
                    batch_size=batch_size,
                    chunk_size=chunk_size,
                    discount=discount,
                    reward_bias=reward_bias,
                )
                queue.append(jax.device_put(data, device=device))

        enqueue(queue_size)
        while queue:
            yield queue.popleft()
            enqueue(1)
