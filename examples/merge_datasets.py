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
  3. Writes unified transitions.pkl, task_map.json, info.json to *output_dir*.
"""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from absl import app, flags

from serl_launcher.utils.demo_utils import (
    load_demo_dir,
    save_demo_dataset,
    build_metadata,
)
from serl_launcher.utils.task_token_utils import (
    load_task_map,
    save_task_map,
    merge_task_maps,
    remap_transitions_task_id,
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


def main(_):
    assert FLAGS.input_dirs and len(FLAGS.input_dirs) >= 1, \
        "Provide at least one --input_dirs."
    assert FLAGS.output_dir, "Provide --output_dir."

    print(f"=== Merging {len(FLAGS.input_dirs)} datasets ===")
    for d in FLAGS.input_dirs:
        print(f"  - {d}")
    print(f"  → {FLAGS.output_dir}")
    print()

    # ------------------------------------------------------------------
    # 1. Load all datasets
    # ------------------------------------------------------------------
    datasets = []
    for d in FLAGS.input_dirs:
        ds = load_demo_dir(d)
        datasets.append(ds)
        n = len(ds["transitions"])
        task = ds.get("task_map") or ds.get("metadata", {}).get("task", "?")
        print(f"  [{d}] {n} transitions, task_map={task}")

    # ------------------------------------------------------------------
    # 2. Validate compatibility via info.json
    # ------------------------------------------------------------------
    infos = [ds["info"] for ds in datasets if ds.get("info")]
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
    # 3. Build task maps  (default: single task per directory)
    # ------------------------------------------------------------------
    task_maps = []
    for i, ds in enumerate(datasets):
        if ds.get("task_map"):
            tm = {int(k): v for k, v in ds["task_map"].items()}
        else:
            task_str = ds.get("metadata", {}).get("task", f"task_{i}")
            tm = {0: task_str}
        task_maps.append(tm)

    merged_map, remap_list = merge_task_maps(task_maps)
    print(f"\n  Merged task map ({len(merged_map)} tasks):")
    for tid, tstr in sorted(merged_map.items()):
        print(f"    {tid}: {tstr}")

    # ------------------------------------------------------------------
    # 4. Remap task_id and concatenate transitions
    # ------------------------------------------------------------------
    all_transitions = []
    for ds, remap in zip(datasets, remap_list):
        transitions = ds["transitions"]
        for t in transitions:
            t.setdefault("task_id", FLAGS.default_task_id)
        remap_transitions_task_id(transitions, remap)
        all_transitions.extend(transitions)

    print(f"\n  Total transitions: {len(all_transitions)}")

    # ------------------------------------------------------------------
    # 5. Merge info.json
    # ------------------------------------------------------------------
    merged_info = None
    if infos:
        merged_info = merge_dataset_infos(infos)
        merged_info["total_transitions"] = len(all_transitions)

    # ------------------------------------------------------------------
    # 6. Save
    # ------------------------------------------------------------------
    metadata = build_metadata(
        task="merged",
        total_transitions=len(all_transitions),
    )

    save_demo_dataset(
        all_transitions,
        FLAGS.output_dir,
        metadata=metadata,
        task_map=merged_map,
        info=merged_info,
    )
    print(f"\n  Saved to {FLAGS.output_dir}/")
    print("  Done!")


if __name__ == "__main__":
    app.run(main)
