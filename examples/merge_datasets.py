#!/usr/bin/env python3
"""Merge multiple demo dataset directories into one.

Usage::

    python merge_datasets.py \
        --input_dirs demo_data/batch_A demo_data/batch_B \
        --output_dir demo_data/merged

Each input directory is expected to contain a ``transitions.pkl``, a single
other ``.pkl``, or **sharded** online buffer files ``transitions_<step>.pkl``
(only that pattern, sorted by step). Optionally ``task_map.json`` and
``info.json``.

The script:
  1. Validates dataset compatibility (action_dim, image_keys, state_dim, …).
  2. Merges task maps and remaps ``task_id`` in transitions.
  3. Writes unified sharded transitions to *output_dir* (memory-efficient).

Memory-efficient mode (default):
  Transitions are processed shard-by-shard and written in chunks of
  ``--chunk_size`` transitions, so peak RAM ≈ one input shard + one output
  chunk rather than the entire dataset.
"""

import json
import os
import pickle as pkl
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from absl import app, flags

from serl_launcher.utils.demo_utils import (
    load_demo_dataset,
    build_metadata,
    _load_json,
    _save_json,
    CURRENT_FORMAT_VERSION,
    _TASK_MAP_FILENAME,
    _INFO_FILENAME,
)
from serl_launcher.utils.task_token_utils import (
    load_task_map,
    save_task_map,
    merge_task_maps,
)
from serl_launcher.utils.dataset_info import (
    load_dataset_info,
    save_dataset_info,
    validate_dataset_compatibility,
    merge_dataset_infos,
)

FLAGS = flags.FLAGS

flags.DEFINE_multi_string(
    "input_dirs", None,
    "Directories to merge (each with transitions.pkl, optionally task_map.json and info.json).",
)
flags.DEFINE_string("output_dir", None, "Output directory for the merged dataset.")
flags.DEFINE_integer(
    "default_task_id", 0,
    "Default task_id for transitions that lack one.",
)
flags.DEFINE_integer(
    "chunk_size", 1000,
    "Number of transitions per output shard file (memory-efficient streaming).",
)
flags.DEFINE_boolean(
    "clean_output", True,
    "If True, remove existing transitions*.pkl in output_dir before writing "
    "(prevents stale/truncated files from a crashed previous run).",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _shard_step(name: str) -> int:
    body = name[len("transitions_"):-4]
    return int(body) if body.isdigit() else 0


def _sorted_shard_paths(dir_path: str):
    """Return sorted list of shard pkl paths for a sharded buffer directory."""
    files = [f for f in os.listdir(dir_path) if f.endswith(".pkl")]
    shards = [f for f in files if f.startswith("transitions_")]
    if len(shards) == len(files) and shards:
        return [os.path.join(dir_path, f) for f in sorted(shards, key=_shard_step)]
    return None


def _iter_transitions(dir_path: str):
    """Yield transitions from *dir_path* one at a time, shard-by-shard.

    Avoids loading the entire dataset into RAM for sharded directories.
    """
    main_pkl = os.path.join(dir_path, "transitions.pkl")
    if os.path.isfile(main_pkl):
        ds = load_demo_dataset(main_pkl)
        yield from ds["transitions"]
        return

    pkl_files = [f for f in os.listdir(dir_path) if f.endswith(".pkl")]
    if not pkl_files:
        raise FileNotFoundError(f"No .pkl files found in {dir_path}.")

    shard_paths = _sorted_shard_paths(dir_path)
    if shard_paths:
        for p in shard_paths:
            ds = load_demo_dataset(p)
            yield from ds["transitions"]
            # ds goes out of scope here; GC can reclaim its memory
        return

    if len(pkl_files) == 1:
        ds = load_demo_dataset(os.path.join(dir_path, pkl_files[0]))
        yield from ds["transitions"]
        return

    raise FileNotFoundError(
        f"Multiple .pkl files in {dir_path!r} but not all are named "
        "transitions_<step>.pkl. Cannot determine load order."
    )


def _count_transitions(dir_path: str) -> int:
    """Count transitions without loading images into RAM (reads pkl structure only)."""
    count = 0
    for _ in _iter_transitions(dir_path):
        count += 1
    return count


def _load_dir_metadata(dir_path: str):
    """Load only task_map.json and info.json (no transitions pkl)."""
    task_map_path = os.path.join(dir_path, _TASK_MAP_FILENAME)
    task_map = _load_json(task_map_path) if os.path.isfile(task_map_path) else None

    info_path = os.path.join(dir_path, _INFO_FILENAME)
    info = _load_json(info_path) if os.path.isfile(info_path) else None

    return task_map, info


def _write_shard(transitions, output_dir: str, shard_start: int):
    payload = {
        "format_version": CURRENT_FORMAT_VERSION,
        "metadata": {},
        "transitions": transitions,
    }
    fname = f"transitions_{shard_start}.pkl"
    with open(os.path.join(output_dir, fname), "wb") as f:
        pkl.dump(payload, f)


def main(_):
    assert FLAGS.input_dirs and len(FLAGS.input_dirs) >= 1, \
        "Provide at least one --input_dirs."
    assert FLAGS.output_dir, "Provide --output_dir."

    print(f"=== Merging {len(FLAGS.input_dirs)} datasets ===")
    for d in FLAGS.input_dirs:
        print(f"  - {d}")
    print(f"  → {FLAGS.output_dir}")
    print(f"  chunk_size={FLAGS.chunk_size}")
    print()

    # ------------------------------------------------------------------
    # 1. Load only metadata (task_map.json, info.json) – no transitions
    # ------------------------------------------------------------------
    dir_task_maps = []
    dir_infos = []
    for i, d in enumerate(FLAGS.input_dirs):
        tm, info = _load_dir_metadata(d)
        dir_task_maps.append(tm)
        dir_infos.append(info)

    # ------------------------------------------------------------------
    # 2. Validate compatibility via info.json
    # ------------------------------------------------------------------
    infos = [info for info in dir_infos if info is not None]
    if len(infos) >= 2:
        errors = validate_dataset_compatibility(infos)
        if errors:
            print("\n!!! Compatibility errors !!!")
            for e in errors:
                print(f"  ERROR: {e}")
            print("Aborting merge.")
            sys.exit(1)
        print("  Compatibility check passed.")
    else:
        print("  Skipping compatibility check (not enough info.json files).")

    # ------------------------------------------------------------------
    # 3. Build task maps
    # ------------------------------------------------------------------
    task_maps = []
    for i, tm in enumerate(dir_task_maps):
        if tm is not None:
            task_maps.append({int(k): v for k, v in tm.items()})
        else:
            task_maps.append({0: f"task_{i}"})

    merged_map, remap_list = merge_task_maps(task_maps)
    print(f"\n  Merged task map ({len(merged_map)} tasks):")
    for tid, tstr in sorted(merged_map.items()):
        print(f"    {tid}: {tstr}")

    # ------------------------------------------------------------------
    # 4. Stream transitions: read shard-by-shard, write in chunks
    # ------------------------------------------------------------------
    os.makedirs(FLAGS.output_dir, exist_ok=True)

    if FLAGS.clean_output:
        stale = [
            f for f in os.listdir(FLAGS.output_dir)
            if f.endswith(".pkl") and (f == "transitions.pkl" or f.startswith("transitions_"))
        ]
        for f in stale:
            p = os.path.join(FLAGS.output_dir, f)
            sz = os.path.getsize(p)
            os.remove(p)
            print(f"  Removed stale {f} ({sz / 1e6:.1f} MB)")

    chunk: list = []
    total = 0
    written_shards = 0

    for dir_path, remap in zip(FLAGS.input_dirs, remap_list):
        n_dir = 0
        for t in _iter_transitions(dir_path):
            t.setdefault("task_id", FLAGS.default_task_id)
            if remap:
                old = int(t.get("task_id", FLAGS.default_task_id))
                t["task_id"] = remap.get(old, old)
            chunk.append(t)
            total += 1
            n_dir += 1

            if len(chunk) >= FLAGS.chunk_size:
                shard_start = (written_shards) * FLAGS.chunk_size
                _write_shard(chunk, FLAGS.output_dir, shard_start)
                print(f"  Written shard transitions_{shard_start}.pkl "
                      f"({len(chunk)} transitions, total so far: {total})")
                chunk = []
                written_shards += 1

        print(f"  [{dir_path}] processed {n_dir} transitions")

    # Write remaining partial chunk
    if chunk:
        shard_start = written_shards * FLAGS.chunk_size
        _write_shard(chunk, FLAGS.output_dir, shard_start)
        print(f"  Written shard transitions_{shard_start}.pkl "
              f"({len(chunk)} transitions, total so far: {total})")
        written_shards += 1

    print(f"\n  Total transitions: {total} in {written_shards} shard(s)")

    # ------------------------------------------------------------------
    # 5. Merge info.json
    # ------------------------------------------------------------------
    merged_info = None
    if infos:
        merged_info = merge_dataset_infos(infos)
        merged_info["total_transitions"] = total
        save_dataset_info(merged_info, os.path.join(FLAGS.output_dir, _INFO_FILENAME))

    # ------------------------------------------------------------------
    # 6. Save task_map.json
    # ------------------------------------------------------------------
    _save_json(
        {str(k): v for k, v in merged_map.items()},
        os.path.join(FLAGS.output_dir, _TASK_MAP_FILENAME),
    )

    print(f"\n  Saved to {FLAGS.output_dir}/")
    print("  Done!")


if __name__ == "__main__":
    app.run(main)
