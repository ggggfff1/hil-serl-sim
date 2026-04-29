from threading import Lock
from typing import Union, Iterable

import gymnasium as gym
import jax
from serl_launcher.data.replay_buffer import ReplayBuffer
from serl_launcher.data.memory_efficient_replay_buffer import (
    MemoryEfficientReplayBuffer,
)

from agentlace.data.data_store import DataStoreBase


class ReplayBufferDataStore(ReplayBuffer, DataStoreBase):
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        capacity: int,
    ):
        ReplayBuffer.__init__(self, observation_space, action_space, capacity)
        DataStoreBase.__init__(self, capacity)
        self._lock = Lock()

    # ensure thread safety
    def insert(self, *args, **kwargs):
        with self._lock:
            super(ReplayBufferDataStore, self).insert(*args, **kwargs)

    # ensure thread safety
    def sample(self, *args, **kwargs):
        with self._lock:
            return super(ReplayBufferDataStore, self).sample(*args, **kwargs)

    # NOTE: method for DataStoreBase
    def latest_data_id(self):
        return self._insert_index

    # NOTE: method for DataStoreBase
    def get_latest_data(self, from_id: int):
        raise NotImplementedError  # TODO


class MemoryEfficientReplayBufferDataStore(MemoryEfficientReplayBuffer, DataStoreBase):
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        capacity: int,
        image_keys: Iterable[str] = ("image",),
        metadata: dict = None,
        **kwargs,
    ):
        MemoryEfficientReplayBuffer.__init__(
            self, observation_space, action_space, capacity, pixel_keys=image_keys, **kwargs
        )
        DataStoreBase.__init__(self, capacity)
        self._lock = Lock()
        self.metadata = metadata or {}

    # ensure thread safety
    def insert(self, *args, **kwargs):
        with self._lock:
            super(MemoryEfficientReplayBufferDataStore, self).insert(*args, **kwargs)

    # ensure thread safety
    def sample(self, *args, **kwargs):
        with self._lock:
            return super(MemoryEfficientReplayBufferDataStore, self).sample(
                *args, **kwargs
            )

    # ensure thread safety for action chunk sampling
    def sample_action_chunks(self, *args, **kwargs):
        with self._lock:
            return super(MemoryEfficientReplayBufferDataStore, self).sample_action_chunks(
                *args, **kwargs
            )

    def get_chunk_iterator(
        self,
        batch_size: int,
        chunk_size: int,
        queue_size: int = 2,
        device=None,
        discount: float = 0.99,
        reward_bias: float = 0.0,
    ):
        """Thread-safe chunk iterator with prefetching.

        Args:
            batch_size: Number of transitions per batch.
            chunk_size: Number of actions in each chunk.
            queue_size: Number of batches to prefetch.
            device: JAX device to place data on.
            discount: Discount factor for chunk-level cumulative reward
                (see :meth:`MemoryEfficientReplayBuffer.sample_action_chunks`).
            reward_bias: Constant added to each per-step reward BEFORE chunk
                accumulation (see :meth:`MemoryEfficientReplayBuffer.sample_action_chunks`).
        """
        import collections
        import jax

        queue = collections.deque()

        def enqueue(n):
            for _ in range(n):
                with self._lock:
                    data = super(MemoryEfficientReplayBufferDataStore, self).sample_action_chunks(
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

    # NOTE: method for DataStoreBase
    def latest_data_id(self):
        return self._insert_index

    # NOTE: method for DataStoreBase
    def get_latest_data(self, from_id: int):
        raise NotImplementedError  # TODO


def populate_data_store(
    data_store: DataStoreBase,
    demos_path,
    *,
    task_id_remap: dict = None,
    default_task_id: int = None,
):
    """Populate demonstrations into *data_store*.

    Supports both legacy (``list[dict]``) and v2 pkl formats transparently.

    Parameters
    ----------
    demos_path : str or list[str]
        One or more paths to ``.pkl`` files.
    task_id_remap : dict, optional
        ``{old_task_id: new_task_id}`` mapping applied to each transition.
    default_task_id : int, optional
        If a transition has no ``task_id`` field, assign this value.
        Only effective when the data store has a ``task_id`` column.
    """
    import gc
    from serl_launcher.utils.demo_utils import load_demo_dataset

    if isinstance(demos_path, str):
        demos_path = [demos_path]

    for demo_path in demos_path:
        ds = load_demo_dataset(demo_path)
        transitions = ds["transitions"]

        if hasattr(data_store, "metadata") and ds.get("metadata"):
            for k, v in ds["metadata"].items():
                data_store.metadata.setdefault(k, v)

        n = len(transitions)
        for i in range(n):
            transition = transitions[i]
            if default_task_id is not None:
                transition.setdefault("task_id", default_task_id)
            if task_id_remap and "task_id" in transition:
                old = int(transition["task_id"])
                transition["task_id"] = task_id_remap.get(old, old)
            data_store.insert(transition)
            # 释放该 transition 的 Python 引用，让其携带的 numpy 数组可以被 GC
            # （insert 已把数据复制进 buffer 的预分配数组，Python 端不再需要保留）
            transitions[i] = None

        print(f"Loaded {len(data_store)} transitions from {demo_path}.")
        # 强制释放整个 shard 的 Python 对象，减小峰值内存
        del transitions, ds
        gc.collect()
    return data_store


def populate_data_store_with_z_axis_only(
    data_store: DataStoreBase,
    demos_path: str,
):
    """
    Utility function to populate demonstrations data into data_store.
    This will remove the x and y cartesian coordinates from the state.
    :return data_store
    """
    import pickle as pkl
    import numpy as np
    from copy import deepcopy

    for demo_path in demos_path:
        with open(demo_path, "rb") as f:
            demo = pkl.load(f)
            for transition in demo:
                tmp = deepcopy(transition)
                tmp["observations"]["state"] = np.concatenate(
                    (
                        tmp["observations"]["state"][:, :4],
                        tmp["observations"]["state"][:, 6][None, ...],
                        tmp["observations"]["state"][:, 10:],
                    ),
                    axis=-1,
                )
                tmp["next_observations"]["state"] = np.concatenate(
                    (
                        tmp["next_observations"]["state"][:, :4],
                        tmp["next_observations"]["state"][:, 6][None, ...],
                        tmp["next_observations"]["state"][:, 10:],
                    ),
                    axis=-1,
                )
                data_store.insert(tmp)
        print(f"Loaded {len(data_store)} transitions.")
    return data_store
