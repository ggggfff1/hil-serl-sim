"""Dataset info.json creation, persistence, and compatibility validation."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def create_dataset_info(
    *,
    env=None,
    config=None,
    task: str = "",
    task_list: Optional[List[str]] = None,
    robot_type: str = "",
    total_episodes: int = 0,
    total_transitions: int = 0,
    fps: int = 10,
    obs_horizon: int = 1,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build an info dict, optionally extracting fields from *env* / *config*.

    Parameters
    ----------
    env : gymnasium.Env, optional
        If provided, ``action_dim``, ``action_space_low/high``, ``image_keys``,
        ``image_shape``, ``state_dim`` are extracted automatically.
    config : object, optional
        If provided and has ``image_keys``, ``proprio_keys``, uses them.
    """
    info: Dict[str, Any] = {
        "version": "1.0",
        "robot_type": robot_type,
        "total_episodes": total_episodes,
        "total_transitions": total_transitions,
        "total_tasks": len(task_list) if task_list else (1 if task else 0),
        "task_list": task_list or ([task] if task else []),
        "fps": fps,
        "obs_horizon": obs_horizon,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    if env is not None:
        action_space = env.action_space
        info["action_dim"] = int(np.prod(action_space.shape))
        info["action_space_low"] = action_space.low.tolist()
        info["action_space_high"] = action_space.high.tolist()

        obs_space = env.observation_space
        if hasattr(obs_space, "spaces"):
            image_keys = _detect_image_keys(obs_space, config)
            info["image_keys"] = image_keys
            if image_keys:
                sample_img_space = obs_space.spaces[image_keys[0]]
                info["image_shape"] = list(sample_img_space.shape)
            state_space = obs_space.spaces.get("state")
            if state_space is not None:
                info["state_dim"] = int(np.prod(state_space.shape))

    if config is not None:
        if hasattr(config, "image_keys") and config.image_keys:
            info.setdefault("image_keys", config.image_keys)

    if extra:
        info.update(extra)

    return info


def save_dataset_info(info: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False, default=_json_default)


def load_dataset_info(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_dataset_compatibility(
    infos: Sequence[Dict[str, Any]],
) -> List[str]:
    """Check that all info dicts describe compatible datasets.

    Returns a list of human-readable error strings.  Empty list means all
    datasets are compatible.
    """
    if len(infos) < 2:
        return []

    errors: List[str] = []
    ref = infos[0]

    for i, info in enumerate(infos[1:], start=1):
        if ref.get("action_dim") and info.get("action_dim"):
            if ref["action_dim"] != info["action_dim"]:
                errors.append(
                    f"Dataset {i}: action_dim mismatch "
                    f"({ref['action_dim']} vs {info['action_dim']})"
                )

        if ref.get("image_keys") and info.get("image_keys"):
            if sorted(ref["image_keys"]) != sorted(info["image_keys"]):
                errors.append(
                    f"Dataset {i}: image_keys mismatch "
                    f"({ref['image_keys']} vs {info['image_keys']})"
                )

        if ref.get("state_dim") and info.get("state_dim"):
            if ref["state_dim"] != info["state_dim"]:
                errors.append(
                    f"Dataset {i}: state_dim mismatch "
                    f"({ref['state_dim']} vs {info['state_dim']})"
                )

        if ref.get("image_shape") and info.get("image_shape"):
            if ref["image_shape"] != info["image_shape"]:
                errors.append(
                    f"Dataset {i}: image_shape mismatch "
                    f"({ref['image_shape']} vs {info['image_shape']})"
                )

    return errors


def merge_dataset_infos(infos: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge multiple info dicts into one (after validation)."""
    if not infos:
        return {}

    merged = dict(infos[0])

    all_tasks: List[str] = []
    total_episodes = 0
    total_transitions = 0

    for info in infos:
        for t in info.get("task_list", []):
            if t not in all_tasks:
                all_tasks.append(t)
        total_episodes += info.get("total_episodes", 0)
        total_transitions += info.get("total_transitions", 0)

    merged["task_list"] = all_tasks
    merged["total_tasks"] = len(all_tasks)
    merged["total_episodes"] = total_episodes
    merged["total_transitions"] = total_transitions
    merged["created_at"] = datetime.now().isoformat(timespec="seconds")

    return merged


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _detect_image_keys(obs_space, config=None) -> List[str]:
    """Best-effort detection of image keys from observation space."""
    if config is not None and hasattr(config, "image_keys") and config.image_keys:
        return list(config.image_keys)
    keys = []
    for k, v in obs_space.spaces.items():
        if hasattr(v, "shape") and len(v.shape) >= 3:
            keys.append(k)
    return keys


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
