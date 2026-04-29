"""Replay one or more episodes twice on the real robot to isolate FK/IK error.

The dataset stores absolute joint-target actions (6-D, radians).  Run A
replays them directly.  Run B passes each ``action[1:5]`` through
``FK -> IK`` first (so the only difference between A and B is the
*reconstruction* error of our kinematics module).  Recording servo
feedback for both runs lets us answer:

    1. How big is the IK reconstruction error in joint space (cmd-side)?
    2. After hardware tracking, how much does the *actual* joint /
       end-effector trajectory differ between the two runs?
    3. Within each run, what is the servo follow-up error?

If FK/IK is exact, the cmd_qpos arrays of A and B match bit-for-bit and
the actual_qpos arrays should be just as close (modulo robot
repeatability).  Any divergence is attributable to the kinematics module
or to non-determinism of the hardware.

Usage
-----
    python examples/replay_fk_ik_compare.py \\
        --pkl_file=examples/experiments/so101_pick_cube_real/demo_data/pick_cube_0422_100 \\
        --start_episode=0 --num_episodes=3 \\
        --output=/tmp/fk_ik_cmp

Add ``--mode=raw`` or ``--mode=ik`` to run only one of the two replays.
Add ``--no_display`` to skip the OpenCV side-by-side image windows.

Notes
-----
* This script uses the *raw* ``So101LeaderEnv`` (no SERLObsWrapper, no
  leader intervention) -- we only care about joint feedback for
  diagnostics.  ``transition['actions']`` is the absolute joint target
  in radians and is fed directly to ``env.step``.
* The first observation of each episode provides the initial joint
  positions used to align both replays for that episode.
"""
from __future__ import annotations

import argparse
import copy
import glob
import importlib
import os
import pickle
import sys
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2  # noqa: F401  (lazy: only used when --display)
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from so101_env.kinematics import (  # noqa: E402
    compute_world_pose,
    default_robot,
    lerobot_FK,
    lerobot_IK,
)


JOINT_NAMES = ["j0", "j1", "j2", "j3", "j4", "j5"]


# ---------------------------------------------------------------------------
#  Data loading
# ---------------------------------------------------------------------------

def _resolve_pkl_path(p: str) -> str:
    if os.path.isfile(p):
        return p
    if os.path.isdir(p):
        cand = os.path.join(p, "transitions.pkl")
        if os.path.exists(cand):
            return cand
        files = sorted(glob.glob(os.path.join(p, "*.pkl")))
        if not files:
            raise SystemExit(f"no .pkl in {p}")
        return files[0]
    raise SystemExit(f"path does not exist: {p}")


def load_episodes(pkl_file: str) -> List[List[dict]]:
    with open(pkl_file, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict) and "transitions" in data:
        transitions = data["transitions"]
    elif isinstance(data, list):
        transitions = data
    else:
        raise SystemExit(f"unrecognized pkl format in {pkl_file}")
    eps: List[List[dict]] = []
    cur: List[dict] = []
    for t in transitions:
        cur.append(t)
        if t.get("dones", False):
            eps.append(cur)
            cur = []
    if cur:
        eps.append(cur)
    return eps


def _extract_init_qpos(first_transition: dict, fallback_action: np.ndarray) -> np.ndarray:
    """Pull the recorded initial joint positions from the first obs.

    SERLObsWrapper flattens proprio dict alphabetically, so when
    ``proprio_keys = ['joint_delta', 'joint_pos']`` the layout is
    ``state[0:6]=joint_delta``, ``state[6:12]=joint_pos``.
    For ``proprio_keys=['joint_pos']`` the layout is ``state[0:6]=joint_pos``.
    """
    obs = first_transition["observations"]
    if "state" in obs:
        st = np.asarray(obs["state"]).squeeze()
        if st.shape[0] == 12:
            return st[6:12].astype(np.float64)
        if st.shape[0] == 6:
            return st.astype(np.float64)
    if "joint_pos" in obs:
        return np.asarray(obs["joint_pos"]).squeeze().astype(np.float64)
    print("[warn] could not extract init qpos from obs, using first action.")
    return fallback_action.astype(np.float64)


# ---------------------------------------------------------------------------
#  FK / IK roundtrip
# ---------------------------------------------------------------------------

def fk_ik_roundtrip_action(
    action: np.ndarray, *, robot, prev_arm_q: Optional[np.ndarray],
) -> Tuple[np.ndarray, bool, float]:
    """Return ``(reconstructed_action, ok, max_abs_err_in_arm_q)``.

    Only ``action[1:5]`` (4-DOF arm) is round-tripped.  ``action[0]``
    (base) and ``action[5]`` (gripper) pass through untouched.
    """
    out = action.astype(np.float64).copy()
    arm_q = action[1:5].astype(np.float64)
    pose_local = lerobot_FK(arm_q, robot)
    seed = prev_arm_q if prev_arm_q is not None else arm_q
    q_recon, ok = lerobot_IK(seed, pose_local, robot)
    if not ok:
        return out, False, float("inf")
    out[1:5] = q_recon[:4]
    err = float(np.max(np.abs(out[1:5] - arm_q)))
    return out, True, err


def precompute_ik_actions(
    raw_actions: np.ndarray, *, robot, init_arm_q: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Roundtrip every step's action; carry the previous solution as the
    next IK seed for continuity (avoids elbow-flip jumps)."""
    ik_actions = np.zeros_like(raw_actions)
    errs = np.zeros(len(raw_actions))
    seed = init_arm_q.copy()
    fails = 0
    for i, a in enumerate(raw_actions):
        out, ok, err = fk_ik_roundtrip_action(a, robot=robot, prev_arm_q=seed)
        ik_actions[i] = out
        errs[i] = err if ok else np.inf
        if ok:
            seed = out[1:5]
        else:
            fails += 1
    return ik_actions, errs, fails


# ---------------------------------------------------------------------------
#  Image display helpers (mirror replay_buffer_real.py)
# ---------------------------------------------------------------------------

def _prepare_image_for_display(obs_dict, cam_key, *, size: int = 256):
    """Pull ``cam_key`` out of an obs dict and convert to a BGR display tile."""
    if obs_dict is None or cam_key not in obs_dict:
        return None
    img = obs_dict[cam_key]
    if img is None:
        return None
    # Strip optional batch dim (chunking wrapper outputs (1, H, W, 3)).
    if hasattr(img, "ndim") and img.ndim == 4 and img.shape[0] == 1:
        img = img[0]
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
        return None
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    import cv2 as _cv2  # local to avoid hard dep at import time
    img = _cv2.resize(img, (size, size))
    return _cv2.cvtColor(img, _cv2.COLOR_RGB2BGR)


def _show_side_by_side(
    transition_obs, live_obs, cam_keys: Sequence[str], *,
    label: str, episode_idx: int, step: int, total: int,
):
    """Display ``recorded`` (top) vs ``live`` (bottom) image strips."""
    if not _HAS_CV2:
        return
    import cv2 as _cv2

    rec_tiles = []
    for k in cam_keys:
        tile = _prepare_image_for_display(transition_obs, k)
        if tile is not None:
            rec_tiles.append(tile)

    live_tiles = []
    for k in cam_keys:
        tile = _prepare_image_for_display(live_obs, k)
        if tile is not None:
            live_tiles.append(tile)

    if rec_tiles:
        rec_strip = np.concatenate(rec_tiles, axis=1)
        _cv2.putText(
            rec_strip, f"DATASET ep={episode_idx} step {step}/{total}",
            (8, 22), _cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
        )
        _cv2.imshow("SO-101 Recorded (dataset)", rec_strip)

    if live_tiles:
        live_strip = np.concatenate(live_tiles, axis=1)
        _cv2.putText(
            live_strip, f"LIVE [{label}] ep={episode_idx} step {step}/{total}",
            (8, 22), _cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2,
        )
        _cv2.imshow(f"SO-101 Live ({label})", live_strip)

    if rec_tiles or live_tiles:
        _cv2.waitKey(1)


# ---------------------------------------------------------------------------
#  Replay
# ---------------------------------------------------------------------------

def _unwrap(env):
    base = env
    while hasattr(base, "env"):
        base = base.env
    return base


def reset_to_qpos(env, target_qpos: np.ndarray, *, steps: int = 40, hz: int = 10):
    """Smoothly drive servos from current pose to ``target_qpos``."""
    base = _unwrap(env)
    if not hasattr(base, "_send_joint_command"):
        print("[warn] base env has no _send_joint_command; skipping pose alignment.")
        return
    curr = base._read_joint_positions().astype(np.float64)
    target = target_qpos.astype(np.float64)
    for i in range(steps):
        interp = curr + (target - curr) * (i + 1) / steps
        base._send_joint_command(interp.astype(np.float32))
        time.sleep(1.0 / hz)
    if hasattr(base, "_target_qpos"):
        base._target_qpos = target.astype(np.float32)


def replay_record(
    env, *, actions: np.ndarray, robot, label: str, hz: int,
    episode: Optional[List[dict]] = None,
    display_cameras: bool = False,
    cam_keys: Sequence[str] = ("front", "wrist"),
    episode_idx: int = 0,
    print_eef_every: int = 0,
) -> dict:
    """Step the env through ``actions``; record cmd+actual joint and EE.

    Parameters
    ----------
    print_eef_every:
        0 disables the per-step EEF print.  ``1`` prints every step,
        ``N`` prints every ``N``-th step.

    If ``display_cameras`` is True and ``episode`` is given, side-by-side
    OpenCV windows show the recorded dataset image and the live camera
    image (mirrors ``replay_buffer_real.py``'s viewer).
    """
    base = _unwrap(env)
    n = len(actions)

    cmd_qpos = actions.astype(np.float64).copy()
    actual_qpos = np.full((n, 6), np.nan, dtype=np.float64)
    cmd_eef = np.full((n, 6), np.nan, dtype=np.float64)
    actual_eef = np.full((n, 6), np.nan, dtype=np.float64)
    step_dt = np.zeros(n, dtype=np.float64)

    print(f"\n[ep={episode_idx} {label}] replaying {n} steps @ {hz} Hz ...")
    for i, a in enumerate(actions):
        t0 = time.time()
        live_obs, *_ = env.step(a.astype(np.float32))
        try:
            curr = base._read_joint_positions().astype(np.float64)
        except Exception as e:
            print(f"  [warn] _read_joint_positions failed at step {i}: {e}")
            curr = np.full(6, np.nan)
        actual_qpos[i] = curr
        try:
            cmd_eef[i] = compute_world_pose(a[:5].astype(np.float64), robot)
            actual_eef[i] = compute_world_pose(curr[:5], robot)
        except Exception:
            pass
        step_dt[i] = time.time() - t0

        if display_cameras and episode is not None and i < len(episode):
            _show_side_by_side(
                episode[i].get("observations"),
                live_obs,
                cam_keys=cam_keys,
                label=label,
                episode_idx=episode_idx,
                step=i + 1,
                total=n,
            )

        if (
            print_eef_every > 0
            and (i % print_eef_every == 0 or i == n - 1)
            and np.all(np.isfinite(cmd_eef[i]))
            and np.all(np.isfinite(actual_eef[i]))
        ):
            ce = cmd_eef[i]
            ae = actual_eef[i]
            d_pos = ae[:3] - ce[:3]
            d_rpy = (ae[3:] - ce[3:] + np.pi) % (2 * np.pi) - np.pi
            d_xyz_mm = float(np.linalg.norm(d_pos)) * 1000.0
            d_rpy_deg = float(np.rad2deg(np.linalg.norm(d_rpy)))
            print(
                f"  [ep={episode_idx} {label}] step {i+1:4d}/{n} "
                f"cmd_ee=({ce[0]:+.4f},{ce[1]:+.4f},{ce[2]:+.4f}|"
                f"{ce[3]:+.3f},{ce[4]:+.3f},{ce[5]:+.3f}) "
                f"act_ee=({ae[0]:+.4f},{ae[1]:+.4f},{ae[2]:+.4f}|"
                f"{ae[3]:+.3f},{ae[4]:+.3f},{ae[5]:+.3f}) "
                f"|d_xyz|={d_xyz_mm:5.2f}mm |d_rpy|={d_rpy_deg:5.2f}deg"
            )

        if i % 50 == 0 or i == n - 1:
            err = np.abs(curr - a)
            j_worst = int(np.argmax(err)) if np.all(np.isfinite(err)) else -1
            print(
                f"  step {i+1:4d}/{n}  cmd={np.round(a, 3)}  "
                f"actual={np.round(curr, 3)}  "
                f"max_err={float(np.max(err)) if np.all(np.isfinite(err)) else float('nan'):.4f} rad on j{j_worst}"
            )
    print(f"[ep={episode_idx} {label}] done.  mean step_dt={float(np.mean(step_dt))*1000:.1f} ms")
    return {
        "label": label,
        "cmd_qpos": cmd_qpos,
        "actual_qpos": actual_qpos,
        "cmd_eef": cmd_eef,
        "actual_eef": actual_eef,
        "step_dt": step_dt,
    }


# ---------------------------------------------------------------------------
#  Comparison metrics
# ---------------------------------------------------------------------------

def _percentiles_abs(x: np.ndarray, ps=(50, 90, 99, 100)) -> dict:
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return {p: float("nan") for p in ps}
    return {p: float(np.percentile(np.abs(finite), p)) for p in ps}


def _print_per_joint_table(title: str, diff: np.ndarray, unit: str = "rad"):
    print(f"\n{title}")
    for j in range(6):
        p = _percentiles_abs(diff[:, j])
        print(
            f"  {JOINT_NAMES[j]}:  p50={p[50]:.4f}  p90={p[90]:.4f}  "
            f"p99={p[99]:.4f}  max={p[100]:.4f} {unit}"
        )


def compare_logs(log_a: dict, log_b: dict):
    label_a, label_b = log_a["label"], log_b["label"]
    print("\n" + "=" * 78)
    print(f"COMPARE  {label_a}  vs  {label_b}")
    print("=" * 78)

    # --- Cmd-side reconstruction (FK/IK pure math) ---
    cmd_diff = log_b["cmd_qpos"] - log_a["cmd_qpos"]
    _print_per_joint_table(
        f"[CMD]   IK reconstruction err  ({label_b}.cmd - {label_a}.cmd)",
        cmd_diff,
    )

    # --- Servo-tracking err within each run ---
    for log in (log_a, log_b):
        _print_per_joint_table(
            f"[TRACK] {log['label']}.actual - {log['label']}.cmd",
            log["actual_qpos"] - log["cmd_qpos"],
        )

    # --- Actual trajectory diff between the two runs ---
    act_diff = log_b["actual_qpos"] - log_a["actual_qpos"]
    _print_per_joint_table(
        f"[ACT]   {label_b}.actual - {label_a}.actual",
        act_diff,
    )

    # --- EE-space metrics ---
    ee_pos_a = log_a["actual_eef"][:, :3]
    ee_pos_b = log_b["actual_eef"][:, :3]
    ee_pos_diff = ee_pos_b - ee_pos_a
    pos_norm = np.linalg.norm(ee_pos_diff, axis=1)
    p = _percentiles_abs(pos_norm)
    print(
        f"\n[EE]    actual TCP position diff between runs  (mm):  "
        f"p50={p[50]*1000:.2f}  p90={p[90]*1000:.2f}  "
        f"p99={p[99]*1000:.2f}  max={p[100]*1000:.2f}"
    )
    ee_rot_diff = log_b["actual_eef"][:, 3:] - log_a["actual_eef"][:, 3:]
    ee_rot_diff = (ee_rot_diff + np.pi) % (2 * np.pi) - np.pi
    rot_norm = np.linalg.norm(ee_rot_diff, axis=1)
    p = _percentiles_abs(rot_norm)
    print(
        f"[EE]    actual TCP rpy diff (norm) between runs  (deg):  "
        f"p50={np.rad2deg(p[50]):.2f}  p90={np.rad2deg(p[90]):.2f}  "
        f"p99={np.rad2deg(p[99]):.2f}  max={np.rad2deg(p[100]):.2f}"
    )

    # --- Cmd EE diff (sanity: should be tiny if FK consistent) ---
    cmd_ee_diff = log_b["cmd_eef"] - log_a["cmd_eef"]
    pos_norm = np.linalg.norm(cmd_ee_diff[:, :3], axis=1)
    p = _percentiles_abs(pos_norm)
    print(
        f"[EE]    cmd TCP position diff between runs       (mm):  "
        f"p50={p[50]*1000:.4f}  p90={p[90]*1000:.4f}  "
        f"p99={p[99]*1000:.4f}  max={p[100]*1000:.4f}"
    )


# ---------------------------------------------------------------------------
#  CLI / main
# ---------------------------------------------------------------------------

def _load_env(exp_name: str, hz: int):
    """Instantiate the same ``So101LeaderEnv`` used during recording.

    We deliberately skip wrappers (SERLObsWrapper / leader intervention)
    because all we need for diagnosis is joint feedback.  The action
    semantics are identical: absolute 6-D joint targets in radians.
    """
    cfg_module = importlib.import_module(
        f"examples.experiments.{exp_name}.config"
    )
    config = cfg_module.EnvConfig()
    config.DISPLAY_IMAGE = False
    from so101_env.envs.so101_env import So101LeaderEnv
    env = So101LeaderEnv(hz=hz, fake_env=False, save_video=False, config=config)
    return env


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--pkl_file", required=True,
                    help="path to transitions.pkl or its parent directory")
    ap.add_argument("--exp_name", default="so101_pick_cube_real")

    # Episode selection -- two ways:
    #   (a) --episodes "0,2,5"  explicit indices
    #   (b) --start_episode + --num_episodes
    ap.add_argument("--episodes", type=str, default=None,
                    help="comma-separated episode indices, e.g. '0,2,5'")
    ap.add_argument("--start_episode", type=int, default=0,
                    help="first episode index (used when --episodes is unset)")
    ap.add_argument("--num_episodes", type=int, default=1,
                    help="number of episodes to replay starting at --start_episode")
    # Backwards-compat alias for the old single-episode flag.
    ap.add_argument("--episode", type=int, default=None,
                    help="DEPRECATED: alias of --start_episode (1 episode)")

    ap.add_argument("--max_steps", type=int, default=None,
                    help="cap each episode length (handy when first testing)")
    ap.add_argument("--hz", type=int, default=25,
                    help="env step rate; demos were typically 25 Hz, but 10 Hz makes the comparison less servo-saturated")
    ap.add_argument("--mode", choices=["raw", "ik", "both"], default="both")
    ap.add_argument("--output", default=None,
                    help="dir to dump per-run logs as pkl")
    ap.add_argument("--no_confirm", action="store_true",
                    help="skip safety confirmation prompts (also matches --no-confirm)")
    ap.add_argument("--no-confirm", dest="no_confirm", action="store_true")

    # Image display
    ap.add_argument("--display", dest="display_cameras",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="show recorded vs live camera images side-by-side (default on, use --no-display to disable)")
    ap.add_argument("--cam_keys", type=str, default="front,wrist",
                    help="comma-separated camera keys to display, e.g. 'front,wrist'")

    # Per-step EEF print rate.  Defaults: ik prints every step, raw stays
    # silent (overridable below).
    ap.add_argument("--ik_print_eef_every", type=int, default=1,
                    help="print EEF cmd vs actual every N steps during ik replay (1=every step, 0=off)")
    ap.add_argument("--raw_print_eef_every", type=int, default=0,
                    help="print EEF cmd vs actual every N steps during raw replay (0=off)")

    return ap.parse_args()


def _resolve_episode_indices(args: argparse.Namespace, n_total: int) -> List[int]:
    """Decide which episode indices to replay based on the CLI flags."""
    if args.episodes:
        idxs = [int(s) for s in args.episodes.split(",") if s.strip() != ""]
    else:
        start = args.episode if args.episode is not None else args.start_episode
        idxs = list(range(start, start + args.num_episodes))
    bad = [i for i in idxs if i < 0 or i >= n_total]
    if bad:
        raise SystemExit(f"episode indices out of range {bad}; total={n_total}")
    return idxs


def _aggregate_logs(per_ep_logs: List[dict], key: str) -> Optional[dict]:
    """Concatenate all per-episode logs of one label (``raw`` / ``ik``)."""
    chunks = [ep[key] for ep in per_ep_logs if key in ep]
    if not chunks:
        return None
    fields = ("cmd_qpos", "actual_qpos", "cmd_eef", "actual_eef", "step_dt")
    out = {"label": chunks[0]["label"]}
    for f in fields:
        out[f] = np.concatenate([c[f] for c in chunks], axis=0)
    return out


def main() -> int:
    args = _parse_args()
    pkl_path = _resolve_pkl_path(args.pkl_file)
    print(f"loading {pkl_path} ...")
    episodes = load_episodes(pkl_path)
    print(f"  found {len(episodes)} episodes")

    ep_indices = _resolve_episode_indices(args, len(episodes))
    print(f"  will replay episodes {ep_indices}")

    cam_keys = [k.strip() for k in args.cam_keys.split(",") if k.strip()]
    if args.display_cameras and not _HAS_CV2:
        print("[warn] OpenCV not available; image display disabled.")
        args.display_cameras = False

    robot = default_robot()

    # Pre-compute everything that doesn't need the robot (so we fail fast).
    plans: List[dict] = []
    for ep_idx in ep_indices:
        episode = episodes[ep_idx]
        if args.max_steps is not None:
            episode = episode[: args.max_steps]
        raw_actions = np.stack(
            [np.asarray(t["actions"], dtype=np.float64) for t in episode], axis=0
        )
        init_qpos = _extract_init_qpos(episode[0], fallback_action=raw_actions[0])
        ik_actions, ik_errs, n_fail = precompute_ik_actions(
            raw_actions, robot=robot, init_arm_q=init_qpos[1:5],
        )
        finite_err = ik_errs[np.isfinite(ik_errs)]
        max_e = float(np.max(finite_err)) if finite_err.size else float("nan")
        p99_e = float(np.percentile(finite_err, 99)) if finite_err.size else float("nan")
        p90_e = float(np.percentile(finite_err, 90)) if finite_err.size else float("nan")
        print(
            f"  ep={ep_idx}: {len(episode)} steps  init_qpos={np.round(init_qpos, 3)}  "
            f"FK->IK fails={n_fail}/{len(raw_actions)}  "
            f"max_err={max_e:.4f}  p99={p99_e:.4f}  p90={p90_e:.4f} rad"
        )
        plans.append({
            "ep_idx": ep_idx,
            "episode": episode,
            "raw_actions": raw_actions,
            "ik_actions": ik_actions,
            "ik_errs": ik_errs,
            "init_qpos": init_qpos,
        })

    if not args.no_confirm:
        print("\nThis will MOVE the real robot.")
        if input(f"proceed with {len(plans)} episode(s)? (y/n): ").strip().lower() != "y":
            print("aborted.")
            return 0

    env = _load_env(args.exp_name, hz=args.hz)
    per_ep_logs: List[dict] = []

    try:
        for plan_i, plan in enumerate(plans):
            ep_idx = plan["ep_idx"]
            episode = plan["episode"]
            init_qpos = plan["init_qpos"]
            raw_actions = plan["raw_actions"]
            ik_actions = plan["ik_actions"]

            print("\n" + "#" * 78)
            print(f"#  Episode {ep_idx}  ({plan_i + 1}/{len(plans)})  "
                  f"length={len(episode)}")
            print("#" * 78)

            ep_logs: dict = {}

            if args.mode in ("raw", "both"):
                if not args.no_confirm:
                    input(f"\n[ep={ep_idx}] press ENTER to start RAW replay ...")
                env.reset()
                reset_to_qpos(env, init_qpos, steps=40, hz=10)
                ep_logs["raw"] = replay_record(
                    env, actions=raw_actions, robot=robot, label="raw",
                    hz=args.hz, episode=episode, episode_idx=ep_idx,
                    display_cameras=args.display_cameras, cam_keys=cam_keys,
                    print_eef_every=args.raw_print_eef_every,
                )

            if args.mode in ("ik", "both"):
                if not args.no_confirm:
                    input(f"\n[ep={ep_idx}] press ENTER to start IK-roundtrip replay ...")
                env.reset()
                reset_to_qpos(env, init_qpos, steps=40, hz=10)
                ep_logs["ik"] = replay_record(
                    env, actions=ik_actions, robot=robot, label="ik",
                    hz=args.hz, episode=episode, episode_idx=ep_idx,
                    display_cameras=args.display_cameras, cam_keys=cam_keys,
                    print_eef_every=args.ik_print_eef_every,
                )

            if args.mode == "both":
                print(f"\n--- per-episode compare (ep={ep_idx}) ---")
                compare_logs(ep_logs["raw"], ep_logs["ik"])

            ep_logs["ep_idx"] = ep_idx
            ep_logs["init_qpos"] = init_qpos
            ep_logs["ik_errs"] = plan["ik_errs"]
            per_ep_logs.append(ep_logs)

            if args.output is not None:
                os.makedirs(args.output, exist_ok=True)
                for name in ("raw", "ik"):
                    if name not in ep_logs:
                        continue
                    p = os.path.join(args.output, f"ep{ep_idx:04d}_{name}.pkl")
                    with open(p, "wb") as f:
                        pickle.dump(ep_logs[name], f)
                    print(f"saved {p}")

        # Cross-episode aggregate (only meaningful when both runs were done).
        if args.mode == "both" and len(per_ep_logs) >= 1:
            agg_raw = _aggregate_logs(per_ep_logs, "raw")
            agg_ik = _aggregate_logs(per_ep_logs, "ik")
            if agg_raw is not None and agg_ik is not None:
                print("\n" + "#" * 78)
                print(f"#  AGGREGATE across {len(per_ep_logs)} episode(s)  "
                      f"({agg_raw['cmd_qpos'].shape[0]} steps total)")
                print("#" * 78)
                compare_logs(agg_raw, agg_ik)

        if args.output is not None:
            os.makedirs(args.output, exist_ok=True)
            meta = {
                "pkl_file": pkl_path,
                "exp_name": args.exp_name,
                "ep_indices": ep_indices,
                "hz": args.hz,
                "mode": args.mode,
                "max_steps": args.max_steps,
                "per_episode": [
                    {
                        "ep_idx": p["ep_idx"],
                        "raw_actions": p["raw_actions"],
                        "ik_actions": p["ik_actions"],
                        "ik_errs": p["ik_errs"],
                        "init_qpos": p["init_qpos"],
                    }
                    for p in plans
                ],
            }
            meta_path = os.path.join(args.output, "meta.pkl")
            with open(meta_path, "wb") as f:
                pickle.dump(meta, f)
            print(f"saved {meta_path}")

    finally:
        if _HAS_CV2:
            try:
                import cv2 as _cv2
                _cv2.destroyAllWindows()
            except Exception:
                pass
        try:
            env.close()
        except Exception as e:
            print(f"env.close() failed: {e}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
