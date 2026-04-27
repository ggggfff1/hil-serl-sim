"""Unified demo dataset save/load utilities.

Supports two on-disk formats:
  - **Legacy** (v1): a plain ``list[dict]`` of transitions (pickle).
  - **v2**: ``{"format_version": "2.0", "metadata": {...}, "transitions": [...]}``
    with an accompanying ``task_map.json`` and ``info.json`` in the same directory.

All public functions transparently handle both formats so that old data
remains loadable without any migration step.
"""

from __future__ import annotations

import json
import os
import pickle as pkl
from copy import deepcopy
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


CURRENT_FORMAT_VERSION = "2.0"
_TRANSITIONS_FILENAME = "transitions.pkl"
_TASK_MAP_FILENAME = "task_map.json"
_INFO_FILENAME = "info.json"


def save_demo_dataset(
    transitions: List[Dict[str, Any]],
    output_dir: str,
    *,
    metadata: Optional[Dict[str, Any]] = None,
    task_map: Optional[Dict[int, str]] = None,
    info: Optional[Dict[str, Any]] = None,
) -> str:
    """Save transitions + metadata to *output_dir* using the v2 format.

    Creates (or overwrites) the following files inside *output_dir*::

        output_dir/
        ├── transitions.pkl   # v2 pickle with metadata header
        ├── task_map.json     # task_id → task_str  (if *task_map* given)
        └── info.json         # dataset-level metadata  (if *info* given)

    Returns the path to the created ``transitions.pkl``.
    """
    os.makedirs(output_dir, exist_ok=True)

    payload: Dict[str, Any] = {
        "format_version": CURRENT_FORMAT_VERSION,
        "metadata": metadata or {},
        "transitions": transitions,
    }

    pkl_path = os.path.join(output_dir, _TRANSITIONS_FILENAME)
    with open(pkl_path, "wb") as f:
        pkl.dump(payload, f)

    if task_map is not None:
        _save_json({str(k): v for k, v in task_map.items()},
                   os.path.join(output_dir, _TASK_MAP_FILENAME))

    if info is not None:
        _save_json(info, os.path.join(output_dir, _INFO_FILENAME))

    return pkl_path


def load_demo_dataset(path: str) -> Dict[str, Any]:
    """Load a single ``.pkl`` file (auto-detects v1 / v2).

    Returns ``{"metadata": dict, "transitions": list[dict]}``.
    """
    with open(path, "rb") as f:
        data = pkl.load(f)

    if isinstance(data, list):
        return {"metadata": {}, "transitions": data}

    if isinstance(data, dict) and "transitions" in data:
        return {
            "metadata": data.get("metadata", {}),
            "transitions": data["transitions"],
        }

    raise ValueError(
        f"Unrecognized pkl format in {path}. "
        "Expected list[dict] (v1) or dict with 'transitions' key (v2)."
    )


def load_demo_dir(dir_path: str) -> Dict[str, Any]:
    """Load a full v2 dataset directory.

    Returns::

        {
            "metadata": dict,
            "transitions": list[dict],
            "task_map": dict | None,
            "info": dict | None,
        }

    Falls back gracefully if ``task_map.json`` or ``info.json`` are absent.
    """
    pkl_path = os.path.join(dir_path, _TRANSITIONS_FILENAME)
    if not os.path.isfile(pkl_path):
        pkl_files = [f for f in os.listdir(dir_path) if f.endswith(".pkl")]
        if len(pkl_files) == 1:
            pkl_path = os.path.join(dir_path, pkl_files[0])
        elif len(pkl_files) > 1:
            # 在线训练落盘的 buffer：仅含 transitions_1000.pkl, transitions_2000.pkl, ...
            all_sharded = all(
                f.startswith("transitions_") and f.endswith(".pkl") for f in pkl_files
            )
            if all_sharded:
                def _shard_step(name: str) -> int:
                    body = name[len("transitions_") : -4]
                    return int(body) if body.isdigit() else 0

                ordered = sorted(pkl_files, key=_shard_step)
                paths = [os.path.join(dir_path, f) for f in ordered]
                first = load_demo_dataset(paths[0])
                combined = load_transitions_from_paths(paths, default_task_id=None)
                result: Dict[str, Any] = {
                    "metadata": first.get("metadata", {}),
                    "transitions": combined,
                }
                task_map_path = os.path.join(dir_path, _TASK_MAP_FILENAME)
                result["task_map"] = (
                    _load_json(task_map_path) if os.path.isfile(task_map_path) else None
                )
                info_path = os.path.join(dir_path, _INFO_FILENAME)
                result["info"] = _load_json(info_path) if os.path.isfile(info_path) else None
                return result
            raise FileNotFoundError(
                f"Multiple .pkl files in {dir_path} and no {_TRANSITIONS_FILENAME}. "
                "If using sharded online buffers, all files must be named "
                f"transitions_<step>.pkl. See load_transitions_from_paths()."
            )
        else:
            raise FileNotFoundError(f"No .pkl files found in {dir_path}.")

    result = load_demo_dataset(pkl_path)

    task_map_path = os.path.join(dir_path, _TASK_MAP_FILENAME)
    result["task_map"] = _load_json(task_map_path) if os.path.isfile(task_map_path) else None

    info_path = os.path.join(dir_path, _INFO_FILENAME)
    result["info"] = _load_json(info_path) if os.path.isfile(info_path) else None

    return result


def load_transitions_from_paths(
    paths: Sequence[str],
    *,
    default_task_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load transitions from one or more pkl files (v1 or v2).

    If *default_task_id* is given, any transition without a ``task_id``
    field gets one assigned.
    """
    all_transitions: List[Dict[str, Any]] = []
    for p in paths:
        ds = load_demo_dataset(p)
        transitions = ds["transitions"]
        if default_task_id is not None:
            for t in transitions:
                t.setdefault("task_id", default_task_id)
        all_transitions.extend(transitions)
    return all_transitions


def build_metadata(
    *,
    task: str,
    task_id: int = 0,
    exp_name: str = "",
    total_episodes: int = 0,
    total_transitions: int = 0,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a metadata dict for save_demo_dataset."""
    meta: Dict[str, Any] = {
        "task": task,
        "task_id": task_id,
        "exp_name": exp_name,
        "total_episodes": total_episodes,
        "total_transitions": total_transitions,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    if extra:
        meta.update(extra)
    return meta


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _save_json(data: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_json_default)


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(obj: Any) -> Any:
    """JSON serializer for numpy types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
