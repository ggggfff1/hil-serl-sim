from functools import partial
from typing import Dict, Iterable, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import frozen_dict
from gymnasium.utils import seeding

DataType = Union[np.ndarray, Dict[str, "DataType"]]
DatasetDict = Dict[str, DataType]


def _check_lengths(dataset_dict: DatasetDict, dataset_len: Optional[int] = None) -> int:
    for v in dataset_dict.values():
        if isinstance(v, dict):
            dataset_len = dataset_len or _check_lengths(v, dataset_len)
        elif isinstance(v, np.ndarray):
            item_len = len(v)
            dataset_len = dataset_len or item_len
            assert dataset_len == item_len, "Inconsistent item lengths in the dataset."
        else:
            raise TypeError("Unsupported type.")
    return dataset_len


def _subselect(dataset_dict: DatasetDict, index: np.ndarray) -> DatasetDict:
    new_dataset_dict = {}
    for k, v in dataset_dict.items():
        if isinstance(v, dict):
            new_v = _subselect(v, index)
        elif isinstance(v, np.ndarray):
            new_v = v[index]
        else:
            raise TypeError("Unsupported type.")
        new_dataset_dict[k] = new_v
    return new_dataset_dict


def _sample(
    dataset_dict: Union[np.ndarray, DatasetDict], indx: np.ndarray
) -> DatasetDict:
    if isinstance(dataset_dict, np.ndarray):
        return dataset_dict[indx]
    elif isinstance(dataset_dict, dict):
        batch = {}
        for k, v in dataset_dict.items():
            batch[k] = _sample(v, indx)
    else:
        raise TypeError("Unsupported type.")
    return batch


class Dataset(object):
    def __init__(self, dataset_dict: DatasetDict, seed: Optional[int] = None):
        self.dataset_dict = dataset_dict
        self.dataset_len = _check_lengths(dataset_dict)

        # Seeding similar to OpenAI Gym:
        # https://github.com/openai/gym/blob/master/gym/spaces/space.py#L46
        self._np_random = None
        self._seed = None
        if seed is not None:
            self.seed(seed)
        
        # Lazy episode boundaries for chunk sampling
        self._episode_starts = None
        self._episode_ends = None
        self._boundaries_computed = False

    @property
    def np_random(self) -> np.random.RandomState:
        if self._np_random is None:
            self.seed()
        return self._np_random

    def seed(self, seed: Optional[int] = None) -> list:
        self._np_random, self._seed = seeding.np_random(seed)
        return [self._seed]

    def __len__(self) -> int:
        return self.dataset_len

    def sample(
        self,
        batch_size: int,
        keys: Optional[Iterable[str]] = None,
        indx: Optional[np.ndarray] = None,
    ) -> frozen_dict.FrozenDict:
        if indx is None:
            if hasattr(self.np_random, "integers"):
                indx = self.np_random.integers(len(self), size=batch_size)
            else:
                indx = self.np_random.randint(len(self), size=batch_size)

        batch = dict()

        if keys is None:
            keys = self.dataset_dict.keys()

        for k in keys:
            if isinstance(self.dataset_dict[k], dict):
                batch[k] = _sample(self.dataset_dict[k], indx)
            else:
                batch[k] = self.dataset_dict[k][indx]

        return frozen_dict.freeze(batch)

    def sample_jax(self, batch_size: int, keys: Optional[Iterable[str]] = None):
        if not hasattr(self, "rng"):
            self.rng = jax.random.PRNGKey(self._seed or 42)

            if keys is None:
                keys = self.dataset_dict.keys()

            # jax_dataset_dict = {k: self.dataset_dict[k] for k in keys}
            # jax_dataset_dict = jax.device_put(jax_dataset_dict)

            @jax.jit
            def _sample_jax(rng, src, max_indx: int):
                key, rng = jax.random.split(rng)
                indx = jax.random.randint(key, (batch_size,), minval=0, maxval=max_indx)
                return (
                    rng,
                    indx.max(),
                    jax.tree_util.tree_map(lambda d: jnp.take(d, indx, axis=0), src),
                )

            self._sample_jax = _sample_jax

        self.rng, indx_max, sample = self._sample_jax(
            self.rng, self.dataset_dict, len(self)
        )
        return indx_max, sample

    def split(self, ratio: float) -> Tuple["Dataset", "Dataset"]:
        assert 0 < ratio and ratio < 1
        train_index = np.index_exp[: int(self.dataset_len * ratio)]
        test_index = np.index_exp[int(self.dataset_len * ratio) :]

        index = np.arange(len(self), dtype=np.int32)
        self.np_random.shuffle(index)
        train_index = index[: int(self.dataset_len * ratio)]
        test_index = index[int(self.dataset_len * ratio) :]

        train_dataset_dict = _subselect(self.dataset_dict, train_index)
        test_dataset_dict = _subselect(self.dataset_dict, test_index)
        return Dataset(train_dataset_dict), Dataset(test_dataset_dict)

    def _trajectory_boundaries_and_returns(self) -> Tuple[list, list, list]:
        episode_starts = [0]
        episode_ends = []

        episode_return = 0
        episode_returns = []

        for i in range(len(self)):
            episode_return += self.dataset_dict["rewards"][i]

            if self.dataset_dict["dones"][i]:
                episode_returns.append(episode_return)
                episode_ends.append(i + 1)
                if i + 1 < len(self):
                    episode_starts.append(i + 1)
                episode_return = 0.0

        return episode_starts, episode_ends, episode_returns

    def filter(
        self, take_top: Optional[float] = None, threshold: Optional[float] = None
    ):
        assert (take_top is None and threshold is not None) or (
            take_top is not None and threshold is None
        )

        (
            episode_starts,
            episode_ends,
            episode_returns,
        ) = self._trajectory_boundaries_and_returns()

        if take_top is not None:
            threshold = np.percentile(episode_returns, 100 - take_top)

        bool_indx = np.full((len(self),), False, dtype=bool)

        for i in range(len(episode_returns)):
            if episode_returns[i] >= threshold:
                bool_indx[episode_starts[i] : episode_ends[i]] = True

        self.dataset_dict = _subselect(self.dataset_dict, bool_indx)

        self.dataset_len = _check_lengths(self.dataset_dict)

    def normalize_returns(self, scaling: float = 1000):
        (_, _, episode_returns) = self._trajectory_boundaries_and_returns()
        self.dataset_dict["rewards"] /= np.max(episode_returns) - np.min(
            episode_returns
        )
        self.dataset_dict["rewards"] *= scaling

    # =========================================================================
    #  Action Chunk Sampling Methods
    # =========================================================================

    def _precompute_episode_boundaries(self, data_len: Optional[int] = None):
        """Precompute episode start/end indices for efficient chunk sampling.
        
        Args:
            data_len: Optional override for dataset length (for replay buffers).
        """
        if self._boundaries_computed:
            return
        
        actual_len = data_len if data_len is not None else self.dataset_len
        
        if "dones" not in self.dataset_dict or actual_len == 0:
            self._episode_starts = np.array([0])
            self._episode_ends = np.array([actual_len])
            self._boundaries_computed = True
            return
        
        dones = self.dataset_dict["dones"][:actual_len]
        done_indices = np.nonzero(dones)[0]
        
        if len(done_indices) == 0:
            self._episode_starts = np.array([0])
            self._episode_ends = np.array([actual_len])
        else:
            self._episode_starts = np.concatenate([[0], done_indices[:-1] + 1])
            self._episode_ends = done_indices + 1
            # Handle case where last transition is not done
            if done_indices[-1] < actual_len - 1:
                self._episode_starts = np.append(self._episode_starts, done_indices[-1] + 1)
                self._episode_ends = np.append(self._episode_ends, actual_len)
        
        self._boundaries_computed = True

    def _get_episode_idx(self, sample_idx: np.ndarray) -> np.ndarray:
        """Get episode index for each sample index."""
        return np.searchsorted(self._episode_starts, sample_idx, side='right') - 1

    def sample_action_chunks(
        self,
        batch_size: int,
        chunk_size: int,
        keys: Optional[Iterable[str]] = None,
        data_len: Optional[int] = None,
    ) -> frozen_dict.FrozenDict:
        """Sample batches with action chunks for BC training.
        
        For each sampled transition at index t, returns:
        - observations: obs[t]
        - actions: shape (chunk_size, action_dim), actions[t:t+chunk_size]
        - chunk_valid: shape (chunk_size,), 1.0 if action is valid, 0.0 if padding
        - chunk_masks: shape (chunk_size,), 1.0 if not terminal, for RL compatibility
        
        Actions past episode boundaries are padded with the last valid action,
        and marked as invalid in the valid mask.
        
        Args:
            batch_size: Number of transitions to sample.
            chunk_size: Number of actions in each chunk.
            keys: Optional subset of keys to include (default: all keys).
            data_len: Optional override for dataset length (for replay buffers).
            
        Returns:
            FrozenDict with observations, action_chunks, chunk_valid, chunk_masks, etc.
        """
        # Compute episode boundaries lazily
        self._precompute_episode_boundaries(data_len)
        
        actual_len = data_len if data_len is not None else len(self)
        
        # Sample random starting indices
        if hasattr(self.np_random, "integers"):
            indx = self.np_random.integers(actual_len, size=batch_size)
        else:
            indx = self.np_random.randint(actual_len, size=batch_size)
        
        # Get episode boundaries for each sample
        ep_idx = self._get_episode_idx(indx)
        ep_ends = self._episode_ends[ep_idx]  # Exclusive end index
        
        # Compute chunk indices: (batch_size, chunk_size)
        offsets = np.arange(chunk_size)[np.newaxis, :]  # (1, chunk_size)
        chunk_indices = indx[:, np.newaxis] + offsets  # (batch_size, chunk_size)
        
        # Clamp to episode boundaries (and actual data length)
        ep_ends_expanded = ep_ends[:, np.newaxis]  # (batch_size, 1)
        max_idx = np.minimum(ep_ends_expanded - 1, actual_len - 1)
        valid_indices = chunk_indices < ep_ends_expanded
        clamped_indices = np.minimum(chunk_indices, max_idx)
        
        # Build valid mask: 1.0 if within episode, 0.0 if padding
        valid = valid_indices.astype(np.float32)  # (batch_size, chunk_size)
        
        # Sample actions for the chunk
        actions = self.dataset_dict["actions"]
        action_dim = actions.shape[-1]
        action_chunks = actions[clamped_indices.flatten()].reshape(
            batch_size, chunk_size, action_dim
        )
        
        # Build masks for RL: check if any transition in chunk is terminal
        if "masks" in self.dataset_dict:
            masks_data = self.dataset_dict["masks"]
            chunk_masks = masks_data[clamped_indices.flatten()].reshape(
                batch_size, chunk_size
            )
            # Mask is 0 if done, so cumulative min gives 0 after first done
            masks = np.minimum.accumulate(chunk_masks, axis=1)
        else:
            masks = np.ones((batch_size, chunk_size), dtype=np.float32)
        
        # Combine valid with masks for training: invalid positions should be masked
        masks = masks * valid
        
        # Sample base observations (single observation per chunk)
        batch = {}
        if keys is None:
            keys = self.dataset_dict.keys()
        
        for k in keys:
            if k == "actions":
                continue  # Handled separately as chunks
            if isinstance(self.dataset_dict[k], dict):
                batch[k] = _sample(self.dataset_dict[k], indx)
            else:
                batch[k] = self.dataset_dict[k][indx]
        
        # Add chunk-specific fields
        batch["action_chunks"] = action_chunks
        batch["chunk_valid"] = valid
        batch["chunk_masks"] = masks
        
        # Also include single action for compatibility
        batch["actions"] = actions[indx]
        
        return frozen_dict.freeze(batch)
