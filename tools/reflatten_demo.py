#!/usr/bin/env python3
"""Re-flatten the ``state`` field in recorded demos when ``proprio_keys`` changes.

#python tools/reflatten_demo.py \
  --src /home/zhang/robot/hil-serl-sim/examples/experiments/so101_pick_cube_real/demo_data/pick_cube_0422_100 \
  --dst /home/zhang/robot/hil-serl-sim/examples/experiments/so101_pick_cube_real/demo_data/pick_cube_0422_100_jpos_v2 \
  --old_keys joint_pos,joint_delta \
  --new_keys joint_pos \
  --dim joint_pos=6,joint_delta=6

Why this exists
---------------
Demo ``transitions.pkl`` files store ``observations["state"]`` as a flat
``(..., state_dim)`` ndarray that was produced by ``SERLObsWrapper.flatten``.
``flatten`` builds a ``gymnasium.spaces.Dict`` from ``proprio_keys`` and then
calls ``gymnasium.spaces.flatten``; **Gymnasium iterates ``Dict`` subspaces
in alphabetical key order** (regardless of the order you wrote in the list).
So the on-disk layout for ``proprio_keys=["joint_pos","joint_delta"]`` is
actually ``[joint_delta(0:6), joint_pos(6:12)]`` — easy to mis-slice.

What this tool does
-------------------
Takes:
  - ``--src`` : directory or .pkl with the OLD demo (was flattened with
                ``OLD_KEYS``)
  - ``--dst`` : directory to write the converted demo
  - ``--old_keys`` : keys that were present at recording time (any order;
                     internal alphabetical order will be used)
  - ``--new_keys`` : keys you want to keep / project to (must be a subset
                     of old_keys)
  - ``--dim``      : ``key=int`` per key (e.g. ``joint_pos=6,joint_delta=6``)

Procedure (per transition):
  1. Slice the OLD flat state into a ``{key: array}`` dict using the OLD
     keys' alphabetical order (Gym flatten convention).
  2. Re-flatten using the NEW keys' alphabetical order, keeping only the
     subset specified by ``--new_keys``.
  3. The same is done for ``next_observations["state"]``.

The conversion is **double-checked** by re-running
``gymnasium.spaces.flatten`` on a single sample and comparing with our
manual concatenation; if they don't match the tool aborts (so a hidden
ordering change in a future Gymnasium version cannot silently corrupt
demos).

Examples
--------
Drop ``joint_delta`` from a 12-dim demo, keep only ``joint_pos`` (6-dim)::

    python tools/reflatten_demo.py \
        --src /path/to/pick_cube_0422_100 \
        --dst /path/to/pick_cube_0422_100_jpos \
        --old_keys joint_pos,joint_delta \
        --new_keys joint_pos \
        --dim joint_pos=6,joint_delta=6

Reorder / subset to ``[joint_pos, gripper]``::

    python tools/reflatten_demo.py ... \
        --old_keys joint_pos,joint_delta,gripper \
        --new_keys joint_pos,gripper \
        --dim joint_pos=6,joint_delta=6,gripper=1

Notes
-----
* Supports the v1 ``list[dict]`` and the v2 ``{"transitions": [...],
  "metadata": {...}}`` pickle formats transparently.
* ``info.json`` and ``task_map.json`` (if present in ``--src``) are
  copied verbatim to ``--dst``.
* The state dtype (usually ``float32``) is preserved.
* Only ``state`` (and ``next_observations["state"]``) is touched —
  images, actions, rewards, masks, dones, task_id, grasp_penalty pass
  through untouched.
"""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
import sys
from typing import Dict, List, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium.spaces import Box, Dict as DictSpace, flatten as gym_flatten
except ImportError as e:
    raise SystemExit(
        "gymnasium is required for the self-check. "
        "Install with `pip install gymnasium`."
    ) from e


# --------------------------------------------------------------------------- #
# Layout helpers — Gymnasium Dict.flatten is **alphabetical**
# --------------------------------------------------------------------------- #


def alpha_offsets(
    keys: List[str], dims: Dict[str, int]
) -> Dict[str, Tuple[int, int]]:
    """Return ``{key: (start, end)}`` along the last axis, alphabetical order."""
    offs: Dict[str, Tuple[int, int]] = {}
    cursor = 0
    for k in sorted(keys):
        d = dims[k]
        offs[k] = (cursor, cursor + d)
        cursor += d
    return offs


def split_state(
    flat_state: np.ndarray, old_keys: List[str], dims: Dict[str, int]
) -> Dict[str, np.ndarray]:
    """Split a flat ``(..., total_old_dim)`` state into a per-key dict."""
    offs = alpha_offsets(old_keys, dims)
    return {k: flat_state[..., s:e] for k, (s, e) in offs.items()}


def join_state(
    state_dict: Dict[str, np.ndarray], new_keys: List[str]
) -> np.ndarray:
    """Concat per-key arrays along last axis in **alphabetical** order."""
    sorted_new = sorted(new_keys)
    parts = [state_dict[k] for k in sorted_new]
    return np.concatenate(parts, axis=-1)


# --------------------------------------------------------------------------- #
# Self-check: verify the manual concat matches gymnasium.spaces.flatten
# --------------------------------------------------------------------------- #


def verify_with_gym(
    sample_state_dict: Dict[str, np.ndarray],
    new_keys: List[str],
    dims: Dict[str, int],
) -> None:
    """Build a Gymnasium Dict space and confirm our concat == gym_flatten."""
    space = DictSpace(
        {
            k: Box(low=-np.inf, high=np.inf, shape=(dims[k],), dtype=np.float32)
            for k in new_keys
        }
    )
    sample = {
        k: np.asarray(sample_state_dict[k]).reshape(-1, dims[k])[0].astype(np.float32)
        for k in new_keys
    }
    expected = np.asarray(gym_flatten(space, sample))
    own = join_state({k: sample[k][None] for k in new_keys}, new_keys).flatten()
    if not np.array_equal(expected, own):
        raise RuntimeError(
            "Gymnasium flatten order mismatch — refusing to write a demo that "
            "could mis-align with training-time SERLObsWrapper.\n"
            f"  gym_flatten: {expected}\n"
            f"  this script: {own}"
        )


# --------------------------------------------------------------------------- #
# Per-transition conversion
# --------------------------------------------------------------------------- #


def convert_flat_state(
    flat_state: np.ndarray,
    old_keys: List[str],
    new_keys: List[str],
    dims: Dict[str, int],
) -> np.ndarray:
    flat_state = np.asarray(flat_state)
    expected_old = sum(dims[k] for k in old_keys)
    if flat_state.shape[-1] != expected_old:
        raise ValueError(
            f"state last-dim {flat_state.shape[-1]} != sum of --old_keys dims "
            f"{expected_old}. Did you specify the right --old_keys/--dim?"
        )
    sd = split_state(flat_state, old_keys, dims)
    keep = {k: sd[k] for k in new_keys}
    return join_state(keep, new_keys).astype(flat_state.dtype, copy=False)


# --------------------------------------------------------------------------- #
# Pickle I/O — handles v1 (list[dict]) and v2 ({"transitions": [...]})
# --------------------------------------------------------------------------- #


def load_transitions(src: str):
    """Return (data_object, transitions_list, source_pkl_path, is_v2)."""
    if os.path.isdir(src):
        pkl_path = os.path.join(src, "transitions.pkl")
        if not os.path.isfile(pkl_path):
            raise FileNotFoundError(f"{pkl_path} not found")
    else:
        pkl_path = src
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict) and "transitions" in data:
        return data, data["transitions"], pkl_path, True
    if isinstance(data, list):
        return data, data, pkl_path, False
    raise ValueError(
        f"Unrecognised pkl format in {pkl_path}: expected list[dict] (v1) or "
        f"dict with 'transitions' key (v2)."
    )


def save_transitions(data, dst_dir: str) -> str:
    os.makedirs(dst_dir, exist_ok=True)
    out_path = os.path.join(dst_dir, "transitions.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(data, f)
    return out_path


def copy_aux(src: str, dst_dir: str) -> None:
    if not os.path.isdir(src):
        return
    for fn in ("info.json", "task_map.json"):
        s = os.path.join(src, fn)
        if os.path.isfile(s):
            shutil.copy(s, os.path.join(dst_dir, fn))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_keys(s: str) -> List[str]:
    keys = [k.strip() for k in s.split(",") if k.strip()]
    if not keys:
        raise argparse.ArgumentTypeError("must contain at least one key")
    return keys


def parse_dims(s: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise argparse.ArgumentTypeError(
                f"--dim entry '{tok}' must be 'key=int'"
            )
        k, v = tok.split("=", 1)
        out[k.strip()] = int(v)
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--src", required=True, help="Old demo dir or .pkl file")
    ap.add_argument("--dst", required=True, help="Output dir")
    ap.add_argument(
        "--old_keys",
        type=parse_keys,
        required=True,
        help="Keys present at recording time, comma-separated "
        "(e.g. joint_pos,joint_delta). Order is irrelevant: Gymnasium "
        "alphabetical order is used internally.",
    )
    ap.add_argument(
        "--new_keys",
        type=parse_keys,
        required=True,
        help="Keys to keep, comma-separated. Must be a subset of --old_keys.",
    )
    ap.add_argument(
        "--dim",
        type=parse_dims,
        required=True,
        help="Per-key dimension, e.g. joint_pos=6,joint_delta=6",
    )
    ap.add_argument(
        "--dry_run",
        action="store_true",
        help="Do everything except write the output pkl.",
    )
    args = ap.parse_args()

    old_keys: List[str] = args.old_keys
    new_keys: List[str] = args.new_keys
    dims: Dict[str, int] = args.dim

    # ---- argument validation ------------------------------------------------
    missing = [k for k in (set(old_keys) | set(new_keys)) if k not in dims]
    if missing:
        sys.exit(f"Missing --dim entry for: {missing}")
    extra = [k for k in new_keys if k not in old_keys]
    if extra:
        sys.exit(
            f"--new_keys must be a subset of --old_keys; unknown new key(s): {extra}"
        )

    print(f"Source     : {args.src}")
    print(f"Destination: {args.dst}")
    print(f"old_keys (alpha order): {sorted(old_keys)}  total dim "
          f"{sum(dims[k] for k in old_keys)}")
    print(f"new_keys (alpha order): {sorted(new_keys)}  total dim "
          f"{sum(dims[k] for k in new_keys)}")

    data, transitions, src_pkl, is_v2 = load_transitions(args.src)
    print(f"Loaded {len(transitions)} transitions from {src_pkl} "
          f"({'v2' if is_v2 else 'v1'})")

    if not transitions:
        sys.exit("No transitions found in input pkl.")

    # ---- upfront dim check on a sample --------------------------------------
    sample_state = np.asarray(transitions[0]["observations"]["state"])
    print(f"Old state shape: {sample_state.shape}, dtype={sample_state.dtype}")

    actual_dim = sample_state.shape[-1]
    expected_old_dim = sum(dims[k] for k in old_keys)
    expected_new_dim = sum(dims[k] for k in new_keys)

    if actual_dim != expected_old_dim:
        # Friendly diagnostics: detect the common "demo is already converted"
        # case and the "wrong --old_keys" case.
        if actual_dim == expected_new_dim:
            sys.exit(
                f"State last-dim is already {actual_dim} which equals "
                f"sum(--new_keys dims). The demo was probably recorded with "
                f"the new proprio_keys already (no joint_delta in it).\n"
                f"=> No conversion needed. Use the source demo as-is."
            )
        sys.exit(
            f"State last-dim mismatch: got {actual_dim}, expected "
            f"{expected_old_dim} = sum of --old_keys dims for "
            f"{sorted(old_keys)}.\n"
            f"=> Either --old_keys / --dim are wrong, or this demo was "
            f"recorded with a different proprio_keys layout."
        )

    # ---- self-check: gym vs ours --------------------------------------------
    sd_sample = split_state(sample_state, old_keys, dims)
    verify_with_gym({k: sd_sample[k] for k in new_keys}, new_keys, dims)
    print("Gym flatten self-check: OK")

    # ---- convert all transitions --------------------------------------------
    for t in transitions:
        for okey in ("observations", "next_observations"):
            if okey not in t:
                continue
            t[okey]["state"] = convert_flat_state(
                t[okey]["state"], old_keys, new_keys, dims
            )

    new_sample = np.asarray(transitions[0]["observations"]["state"])
    print(f"New state shape: {new_sample.shape}")
    print(f"Sample new state[0]: {new_sample.reshape(-1, new_sample.shape[-1])[0]}")

    # ---- write --------------------------------------------------------------
    if args.dry_run:
        print("(--dry_run set — nothing written.)")
        return

    out_pkl = save_transitions(data, args.dst)
    copy_aux(args.src, args.dst)
    print(f"Wrote {out_pkl}")


if __name__ == "__main__":
    main()
