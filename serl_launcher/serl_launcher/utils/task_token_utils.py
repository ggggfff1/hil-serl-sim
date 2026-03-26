"""Task map and language-token injection utilities.

Storage layer (``task_map.json``):
    Pure text mapping  ``{task_id_str: task_str}``.  Model-agnostic — no
    tokenized data on disk.

Runtime layer:
    ``tokenize_task_map()`` converts the text map into a ``task_token_map``
    dict keyed by **int** task_id, with pre-computed ``lang_tokens`` and
    ``lang_masks`` numpy arrays.  This is called once at training startup.

    ``inject_language_tokens()`` reads ``batch["task_id"]`` and writes
    ``batch["lang_tokens"]`` / ``batch["lang_masks"]`` using the in-memory
    token map.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Disk I/O  (task_map.json  —  model-agnostic, pure text)
# ---------------------------------------------------------------------------


def save_task_map(task_map: Dict[int, str], path: str) -> None:
    """Save ``{task_id: task_str}`` to a JSON file."""
    serializable = {str(k): v for k, v in task_map.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)


def load_task_map(path: str) -> Dict[int, str]:
    """Load a task map JSON and return ``{int_task_id: task_str}``."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


# ---------------------------------------------------------------------------
# Task ID resolution (for online learning scripts)
# ---------------------------------------------------------------------------


def resolve_task_id(task_str: str, task_map: Dict[int, str]) -> Tuple[int, Dict[int, str]]:
    """Look up *task_str* in *task_map*; create a new entry if absent.

    Returns ``(task_id, possibly_updated_task_map)``.  The returned map
    is the same object when the task already exists, or a shallow copy
    with the new entry appended.
    """
    for tid, s in task_map.items():
        if s == task_str:
            return tid, task_map
    new_id = max(task_map.keys(), default=-1) + 1
    task_map = dict(task_map)
    task_map[new_id] = task_str
    return new_id, task_map


def collect_task_maps_from_demo_paths(
    demo_paths: Sequence[str],
) -> Dict[int, str]:
    """Scan demo paths for ``task_map.json`` files and merge them.

    Each path can be either:
      - a directory containing ``task_map.json``
      - a ``.pkl`` file whose parent directory may contain ``task_map.json``

    Returns a merged task_map (ids reassigned to avoid collisions).
    """
    import os

    maps: List[Dict[int, str]] = []
    seen_dirs: set = set()

    for p in demo_paths:
        if os.path.isdir(p):
            d = p
        else:
            d = os.path.dirname(p)
        if d in seen_dirs:
            continue
        seen_dirs.add(d)

        tm_path = os.path.join(d, "task_map.json")
        if os.path.isfile(tm_path):
            maps.append(load_task_map(tm_path))

    if not maps:
        return {}

    merged, _ = merge_task_maps(maps)
    return merged


# ---------------------------------------------------------------------------
# Runtime tokenization  (called once at training startup)
# ---------------------------------------------------------------------------


def tokenize_task_map(
    task_map: Dict[int, str],
    tokenizer_name: str,
    max_length: int = 48,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Tokenize all task strings and return an in-memory lookup table.

    Returns::

        {
            task_id: {
                "lang_tokens": np.ndarray (max_length,) int32,
                "lang_masks":  np.ndarray (max_length,) bool,
            },
            ...
        }
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    old_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"

    result: Dict[int, Dict[str, np.ndarray]] = {}
    try:
        for tid, task_str in task_map.items():
            text = task_str if task_str.endswith("\n") else f"{task_str}\n"
            enc = tokenizer(
                text,
                padding="max_length",
                max_length=max_length,
                truncation=True,
                return_tensors="np",
            )
            result[int(tid)] = {
                "lang_tokens": enc["input_ids"][0].astype(np.int32),
                "lang_masks": enc["attention_mask"][0].astype(np.bool_),
            }
    finally:
        tokenizer.padding_side = old_side

    return result


# ---------------------------------------------------------------------------
# Batch-level injection
# ---------------------------------------------------------------------------


def inject_language_tokens(
    batch: Dict[str, Any],
    task_token_map: Dict[int, Dict[str, np.ndarray]],
) -> Dict[str, Any]:
    """Add ``lang_tokens`` and ``lang_masks`` to *batch* using task_id lookup.

    Reads ``batch["task_id"]``  (shape ``(B,)`` or scalar) and writes:
      - ``batch["lang_tokens"]``:  ``(B, L)`` int32
      - ``batch["lang_masks"]``:   ``(B, L)`` bool

    Works on both numpy and JAX arrays (task_ids are cast to Python ints
    for dict lookup).
    """
    task_ids = np.asarray(batch["task_id"]).reshape(-1)
    tokens_list = []
    masks_list = []
    for tid in task_ids:
        tid_int = int(tid)
        if tid_int not in task_token_map:
            raise KeyError(
                f"task_id {tid_int} not found in task_token_map. "
                f"Available ids: {sorted(task_token_map.keys())}"
            )
        entry = task_token_map[tid_int]
        tokens_list.append(entry["lang_tokens"])
        masks_list.append(entry["lang_masks"])

    batch["lang_tokens"] = np.stack(tokens_list, axis=0)
    batch["lang_masks"] = np.stack(masks_list, axis=0)
    return batch


# ---------------------------------------------------------------------------
# Multi-dataset merge
# ---------------------------------------------------------------------------


def merge_task_maps(
    maps: Sequence[Dict[int, str]],
) -> Tuple[Dict[int, str], List[Dict[int, int]]]:
    """Merge multiple task maps by deduplicating on task string.

    Returns:
        merged_map:  unified ``{new_task_id: task_str}``
        remap_list:  one dict per input map, ``{old_id: new_id}``
    """
    task_str_to_new_id: Dict[str, int] = {}
    merged_map: Dict[int, str] = {}
    remap_list: List[Dict[int, int]] = []

    next_id = 0
    for m in maps:
        remap: Dict[int, int] = {}
        for old_id, task_str in m.items():
            if task_str not in task_str_to_new_id:
                task_str_to_new_id[task_str] = next_id
                merged_map[next_id] = task_str
                next_id += 1
            remap[old_id] = task_str_to_new_id[task_str]
        remap_list.append(remap)

    return merged_map, remap_list


def remap_transitions_task_id(
    transitions: List[Dict[str, Any]],
    remap: Dict[int, int],
) -> List[Dict[str, Any]]:
    """Apply a task_id remap to a list of transitions (in-place)."""
    for t in transitions:
        old = t.get("task_id")
        if old is not None:
            t["task_id"] = remap.get(int(old), int(old))
    return transitions
