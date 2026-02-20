"""Action Chunk Manager for managing action sequences during environment interaction.

The ChunkManager maintains a queue of actions. When the queue is empty, it requests
a new chunk from the agent. Actions are returned one at a time for environment
interaction. The chunk manager only handles normalized actions - denormalization
happens before env.step() outside this class.

Example usage:
    chunk_manager = FIFOChunkManager(chunk_size=10)
    
    while not done:
        action = chunk_manager.get_action(agent, obs, rng)
        action_denorm = pipeline.denormalize_action(action)
        next_obs, reward, done, truncated, info = env.step(action_denorm)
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
    
    def __init__(self, chunk_size: int):
        """
        Args:
            chunk_size: Number of actions in each chunk predicted by the policy.
        """
        self.chunk_size = chunk_size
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
    
    def _request_chunk(
        self,
        agent: Any,
        observations: Any,
        rng: Optional[Any] = None,
        **agent_kwargs
    ) -> np.ndarray:
        """Request a new action chunk from the agent.
        
        Args:
            agent: The BC agent.
            observations: Current observation.
            rng: Random key for sampling.
            **agent_kwargs: Additional arguments for agent.sample_actions().
            
        Returns:
            Action chunk of shape (chunk_size, action_dim).
        """
        start_time=time.time()
        actions = agent.sample_actions(
            observations=observations,
            seed=rng,
            **agent_kwargs
        )
        print(f"chunk_sample_time={time.time()-start_time}")
        actions = jax.device_get(actions)
        print(f"device_get(actions)_time={time.time()-start_time}")
        
        # Handle batched vs unbatched output
        if actions.ndim == 3:
            # Shape: (batch, chunk_size, action_dim) -> (chunk_size, action_dim)
            actions = actions[0]
        elif actions.ndim == 1:
            # Single action, reshape to (1, action_dim)
            actions = actions[np.newaxis, :]
        print(f"chunk_return_time={time.time()-start_time}")
        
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
            print(chunk.shape)
            print(f"get_chunk_time: {time.time()-start_time}")
            for action in chunk:
                self._queue.append(action)
            print(f"get_all_time: {time.time() - start_time}")
        
        return self._queue.popleft()


class RecedingHorizonChunkManager(BaseChunkManager):
    """Receding horizon chunk manager.
    
    Re-plans every `replan_interval` steps, keeping only the first
    `replan_interval` actions from each chunk before requesting a new one.
    This provides more reactive behavior at the cost of more computation.
    """
    
    def __init__(self, chunk_size: int, replan_interval: int = 1):
        """
        Args:
            chunk_size: Number of actions in each chunk.
            replan_interval: How many actions to execute before replanning.
                             1 = replan every step (most reactive).
        """
        super().__init__(chunk_size)
        self.replan_interval = min(replan_interval, chunk_size)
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
            for action in chunk:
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
    
    def __init__(self, chunk_size: int, temporal_weight: float = 0.5):
        """
        Args:
            chunk_size: Number of actions in each chunk.
            temporal_weight: Weight for temporal averaging (0-1).
                             0 = use only new prediction, 1 = use only old prediction.
        """
        super().__init__(chunk_size)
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
        
        # Add new predictions to pending actions
        for i, action in enumerate(chunk):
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
