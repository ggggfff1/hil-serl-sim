"""Action Chunk Manager for managing action sequences during environment interaction.

The ChunkManager maintains a queue of actions. When the queue is empty, it requests
a new chunk from the agent. Actions are returned one at a time for environment
interaction. The chunk manager only handles normalized actions - denormalization
happens before env.step() outside this class.

The manager supports different chunk sizes for policy output and execution:
- chunk_size: Number of actions the policy outputs (e.g., 32)
- exec_chunk_size: Number of actions actually executed (e.g., 16)

This allows the policy to predict longer horizons while only executing a portion,
which can improve reactivity and reduce compounding errors.

Example usage:
    # Policy outputs 32 actions, but only execute the first 16
    chunk_manager = FIFOChunkManager(chunk_size=32, exec_chunk_size=16)
    
    while not done:
        action = chunk_manager.get_action(agent, obs, rng)
        action_denorm = pipeline.denormalize_action(action)
        next_obs, reward, terminated, truncated, info = env.step(action_denorm)
        done = bool(terminated or truncated)
        obs = next_obs
        if done:
            chunk_manager.reset()
"""

from abc import ABC, abstractmethod
from collections import deque
from typing import Any, Optional
import numpy as np
import jax
import time

class BaseChunkManager(ABC):
    """Base class for action chunk management.
    
    Subclasses should implement different strategies for managing action chunks,
    such as FIFO, receding horizon, etc.
    """
    
    def __init__(
        self,
        chunk_size: int,
        exec_chunk_size: Optional[int] = None,
        drop_chunk_size: int = 0,
    ):
        """
        Args:
            chunk_size: Number of actions in each chunk predicted by the policy.
            exec_chunk_size: Number of actions to consider from each chunk.
                             If None, defaults to chunk_size (execute all actions).
                             Must be <= chunk_size.
            drop_chunk_size: Number of earliest actions to drop from the selected
                             execution window for latency compensation.
                             Must satisfy 0 <= drop_chunk_size < exec_chunk_size.
        """
        self.chunk_size = chunk_size
        self.exec_chunk_size = exec_chunk_size if exec_chunk_size is not None else chunk_size
        self.drop_chunk_size = int(drop_chunk_size)
        
        if self.exec_chunk_size > self.chunk_size:
            raise ValueError(
                f"exec_chunk_size ({self.exec_chunk_size}) must be <= chunk_size ({self.chunk_size})"
            )
        if self.drop_chunk_size < 0:
            raise ValueError("drop_chunk_size must be >= 0")
        if self.drop_chunk_size >= self.exec_chunk_size:
            raise ValueError(
                f"drop_chunk_size ({self.drop_chunk_size}) must be < exec_chunk_size ({self.exec_chunk_size})"
            )
        
        self._queue = deque()
    
    @abstractmethod
    def get_action(
        self,
        agent: Any,
        observations: Any,
        rng: Optional[Any] = None,
        **agent_kwargs
    ) -> np.ndarray:
        """Get a single action for environment interaction.
        
        If the action queue is empty, requests a new chunk from the agent.
        Returns a single (normalized) action from the queue.
        
        Args:
            agent: The BC agent that outputs action chunks.
            observations: Current observation (will be passed to agent if chunk needed).
            rng: Random key for sampling (JAX PRNGKey).
            **agent_kwargs: Additional arguments for agent.sample_actions().
            
        Returns:
            Single action array (normalized, not denormalized).
        """
        pass
    
    def reset(self):
        """Clear the action queue. Call this at episode boundaries."""
        self._queue.clear()
    
    @property
    def queue_size(self) -> int:
        """Number of actions remaining in the queue."""
        return len(self._queue)
    
    @property
    def is_empty(self) -> bool:
        """Whether the action queue is empty."""
        return len(self._queue) == 0
    
    def _select_exec_actions(self, chunk: np.ndarray) -> np.ndarray:
        """Select actions to execute from the full chunk.
        
        Default behavior: select the first `exec_chunk_size` actions.
        Subclasses can override this method to implement different selection
        strategies (e.g., middle actions, last actions, strided selection, etc.).
        
        Args:
            chunk: Full action chunk of shape (chunk_size, action_dim).
            
        Returns:
            Selected actions of shape (exec_chunk_size - drop_chunk_size, action_dim).
        """
        selected = chunk[:self.exec_chunk_size]
        if self.drop_chunk_size > 0:
            selected = selected[self.drop_chunk_size:]
        return selected
    
    def _request_chunk(
        self,
        agent: Any,
        observations: Any,
        rng: Optional[Any] = None,
        **agent_kwargs
    ) -> np.ndarray:
        """Request a new action chunk from the agent.
        
        Tries ``agent.sample_actions_from_obs`` first (used by RLTAgent and
        other agents whose ``sample_actions`` operates on pre-processed
        inputs).  Falls back to ``agent.sample_actions`` for agents that
        accept raw observations directly.
        
        Args:
            agent: The BC agent.
            observations: Current observation.
            rng: Random key for sampling.
            **agent_kwargs: Additional arguments for the sampling method.
            
        Returns:
            Action chunk of shape (chunk_size, action_dim).
        """
        start_time=time.time()
        if hasattr(agent, 'sample_actions_from_obs'):
            actions = agent.sample_actions_from_obs(
                observations,
                seed=rng,
                **agent_kwargs
            )
        else:
            actions = agent.sample_actions(
                observations=observations,
                seed=rng,
                **agent_kwargs
            )
        #print(f"chunk_sample_time={time.time()-start_time}")
        actions = jax.device_get(actions)
        #print(f"device_get(actions)_time={time.time()-start_time}")
        
        # Handle batched vs unbatched output
        if actions.ndim == 3:
            # Shape: (batch, chunk_size, action_dim) -> (chunk_size, action_dim)
            actions = actions[0]
        elif actions.ndim == 1:
            # Single action, reshape to (1, action_dim)
            actions = actions[np.newaxis, :]
        #print(f"chunk_return_time={time.time()-start_time}")
        
        return np.asarray(actions)


class FIFOChunkManager(BaseChunkManager):
    """First-In-First-Out chunk manager.
    
    Executes all actions in a chunk before requesting a new one.
    Simple and straightforward strategy.
    """
    
    def get_action(
        self,
        agent: Any,
        observations: Any,
        rng: Optional[Any] = None,
        **agent_kwargs
    ) -> np.ndarray:
        if self.is_empty:
            start_time=time.time()
            chunk = self._request_chunk(agent, observations, rng, **agent_kwargs)
            #print(chunk.shape)
            #print(f"get_chunk_time: {time.time()-start_time}")
            # Select only exec_chunk_size actions to execute
            exec_actions = self._select_exec_actions(chunk)
            for action in exec_actions:
                self._queue.append(action)
            #print(f"get_all_time: {time.time() - start_time}")
        
        return self._queue.popleft()


class RecedingHorizonChunkManager(BaseChunkManager):
    """Receding horizon chunk manager.
    
    Re-plans every `replan_interval` steps, keeping only the first
    `replan_interval` actions from each chunk before requesting a new one.
    This provides more reactive behavior at the cost of more computation.
    """
    
    def __init__(
        self,
        chunk_size: int,
        exec_chunk_size: Optional[int] = None,
        drop_chunk_size: int = 0,
        replan_interval: int = 1,
    ):
        """
        Args:
            chunk_size: Number of actions in each chunk.
            exec_chunk_size: Number of actions to consider from each chunk.
                             If None, defaults to chunk_size.
            drop_chunk_size: Number of earliest actions dropped from the selected
                             execution window.
            replan_interval: How many actions to execute before replanning.
                             1 = replan every step (most reactive).
        """
        super().__init__(
            chunk_size=chunk_size,
            exec_chunk_size=exec_chunk_size,
            drop_chunk_size=drop_chunk_size,
        )
        effective_exec = self.exec_chunk_size - self.drop_chunk_size
        self.replan_interval = min(replan_interval, effective_exec)
        self._steps_since_replan = 0
    
    def get_action(
        self,
        agent: Any,
        observations: Any,
        rng: Optional[Any] = None,
        **agent_kwargs
    ) -> np.ndarray:
        # Replan if queue is empty or we've executed enough steps
        if self.is_empty or self._steps_since_replan >= self.replan_interval:
            self._queue.clear()
            chunk = self._request_chunk(agent, observations, rng, **agent_kwargs)
            # Select only exec_chunk_size actions to execute
            exec_actions = self._select_exec_actions(chunk)
            for action in exec_actions:
                self._queue.append(action)
            self._steps_since_replan = 0
        
        self._steps_since_replan += 1
        return self._queue.popleft()
    
    def reset(self):
        super().reset()
        self._steps_since_replan = 0


class TemporalEnsembleChunkManager(BaseChunkManager):
    """Temporal ensemble chunk manager.
    
    Maintains overlapping predictions and averages them for smoother actions.
    At each step, requests a new chunk and averages the first action with
    previously predicted actions for the same timestep.
    
    This is inspired by ACT (Action Chunking with Transformers) paper.
    """
    
    def __init__(
        self,
        chunk_size: int,
        exec_chunk_size: Optional[int] = None,
        drop_chunk_size: int = 0,
        temporal_weight: float = 0.5,
    ):
        """
        Args:
            chunk_size: Number of actions in each chunk.
            exec_chunk_size: Number of actions to consider from each chunk.
                             If None, defaults to chunk_size.
            drop_chunk_size: Number of earliest actions dropped from the selected
                             execution window.
            temporal_weight: Weight for temporal averaging (0-1).
                             0 = use only new prediction, 1 = use only old prediction.
        """
        super().__init__(
            chunk_size=chunk_size,
            exec_chunk_size=exec_chunk_size,
            drop_chunk_size=drop_chunk_size,
        )
        self.temporal_weight = temporal_weight
        self._pending_actions = []  # List of (remaining_steps, action_array) tuples
    
    def get_action(
        self,
        agent: Any,
        observations: Any,
        rng: Optional[Any] = None,
        **agent_kwargs
    ) -> np.ndarray:
        # Request new chunk
        chunk = self._request_chunk(agent, observations, rng, **agent_kwargs)
        
        # Select only exec_chunk_size actions to use
        exec_actions = self._select_exec_actions(chunk)
        
        # Add new predictions to pending actions
        for i, action in enumerate(exec_actions):
            self._pending_actions.append((i, action.copy()))
        
        # Collect all predictions for the current timestep (remaining_steps == 0)
        current_actions = []
        new_pending = []
        for remaining, action in self._pending_actions:
            if remaining == 0:
                current_actions.append(action)
            else:
                new_pending.append((remaining - 1, action))
        
        self._pending_actions = new_pending
        
        # Average current predictions with exponential weighting
        if len(current_actions) == 1:
            return current_actions[0]
        
        # Exponentially weighted average (newer predictions get higher weight)
        weights = np.array([self.temporal_weight ** i for i in range(len(current_actions))])
        weights = weights / weights.sum()
        
        result = np.zeros_like(current_actions[0])
        for w, action in zip(weights, current_actions):
            result += w * action
        
        return result
    
    def reset(self):
        super().reset()
        self._pending_actions = []
