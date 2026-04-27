"""Wrappers for the real SO-101 environment.

KeyBoardIntervention  – pynput-based human control for 6 joints
HumanClassifierWrapper – ask the operator to judge success
"""
import time
import numpy as np
import gymnasium as gym


def _wait_single_key_m_n(prompt: str) -> str:
    """Wait for a single key press (m or n) without requiring Enter.
    Returns 'm' or 'n'. Uses pynput to avoid Enter conflict with recording."""
    from pynput import keyboard

    result = [None]

    def on_press(key):
        if result[0] is not None:
            return
        try:
            k = key.char.lower()
            if k in ("m", "n"):
                result[0] = k
        except AttributeError:
            pass

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    print(prompt, end="", flush=True)
    while result[0] is None:
        time.sleep(0.03)
    listener.stop()
    print(result[0])
    return result[0]


def _wait_single_key_0_1(prompt: str) -> str:
    """Wait for a single key press (0 or 1) without requiring Enter."""
    from pynput import keyboard

    result = [None]

    def on_press(key):
        if result[0] is not None:
            return
        try:
            k = key.char
            if k in ("0", "1"):
                result[0] = k
        except AttributeError:
            pass

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    print(prompt, end="", flush=True)
    while result[0] is None:
        time.sleep(0.03)
    listener.stop()
    print(result[0])
    return result[0]


def _wait_single_key_b(prompt: str) -> str:
    """Wait for a single key press (b) without requiring Enter."""
    from pynput import keyboard

    result = [None]

    def on_press(key):
        if result[0] is not None:
            return
        try:
            k = key.char.lower()
            if k == "b":
                result[0] = k
        except AttributeError:
            pass

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    print(prompt, end="", flush=True)
    while result[0] is None:
        time.sleep(0.03)
    listener.stop()
    print(result[0])
    return result[0]


def _wait_single_key_space(prompt: str) -> str:
    """Wait for a single key press (space) without requiring Enter."""
    from pynput import keyboard

    result = [None]

    def on_press(key):
        if result[0] is not None:
            return
        try:
            if key == keyboard.Key.space:
                result[0] = " "
        except AttributeError:
            pass

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    print(prompt, end="", flush=True)
    while result[0] is None:
        time.sleep(0.03)
    listener.stop()
    print("space")
    return result[0]


# ======================================================================
#  Keyboard intervention (pynput – works without a GLFW/MuJoCo window)
# ======================================================================

class KeyBoardIntervention(gym.ActionWrapper):
    """Let a human override the policy action via keyboard.

    Key mapping (hold to move, release to stop):

    ======  ===========  ====================
    + key   − key        Joint
    ======  ===========  ====================
    1       Q            0 – Rotation
    2       W            1 – Pitch
    3       E            2 – Elbow
    4       R            3 – Wrist Pitch
    5       T            4 – Wrist Roll
    6       Y            5 – Gripper
    ======  ===========  ====================

    ;       Toggle intervention mode (human vs. policy)
    End     End episode (triggers done + human judge)
    """

    def __init__(self, env, action_indices=None):
        super().__init__(env)

        self.action_indices = action_indices
        self.intervened = False
        self.request_episode_done = False  # End: 请求结束 episode
        self.action_length = 1.0
        self.current_action = np.zeros(6, dtype=np.float64)

        # Track pressed state for hold-to-move
        self.key_states = {}
        for i in range(6):
            self.key_states[f"pos_{i}"] = False
            self.key_states[f"neg_{i}"] = False

        # Positive / negative direction key maps
        self._pos_keys = {"1": 0, "2": 1, "3": 2, "4": 3, "5": 4, "6": 5}
        self._neg_keys = {"q": 0, "w": 1, "e": 2, "r": 3, "t": 4, "y": 5}

        from pynput import keyboard

        self._kb = keyboard
        self.listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self.listener.start()

    # ---- callbacks ----

    def _on_press(self, key):
        k = self._key_char(key)

        if k is None:
            # Handle special keys
            if key == self._kb.Key.end:
                self.request_episode_done = True
                print("\n[Episode END] → 本轨迹结束，请评价 Success? (1/0)")
            return

        if k in self._pos_keys:
            self.key_states[f"pos_{self._pos_keys[k]}"] = True
        elif k in self._neg_keys:
            self.key_states[f"neg_{self._neg_keys[k]}"] = True
        elif k == ";":
            self.intervened = not self.intervened
            print(f"\n[Intervention {'ON' if self.intervened else 'OFF'}]")

        self._update_action()

    def _on_release(self, key):
        k = self._key_char(key)
        if k is None:
            return

        if k in self._pos_keys:
            self.key_states[f"pos_{self._pos_keys[k]}"] = False
        elif k in self._neg_keys:
            self.key_states[f"neg_{self._neg_keys[k]}"] = False

        self._update_action()

    @staticmethod
    def _key_char(key):
        """Extract a single lowercase character from a pynput key event."""
        try:
            return key.char.lower() if hasattr(key, "char") and key.char else None
        except AttributeError:
            return None

    def _update_action(self):
        for i in range(6):
            self.current_action[i] = (
                int(self.key_states[f"pos_{i}"]) - int(self.key_states[f"neg_{i}"])
            ) * self.action_length

    # ---- ActionWrapper interface ----

    def action(self, action: np.ndarray):
        expert_a = self.current_action.copy()

        if self.action_indices is not None:
            filtered = np.zeros_like(expert_a)
            filtered[self.action_indices] = expert_a[self.action_indices]
            expert_a = filtered

        if self.intervened:
            return expert_a, True
        return action, False

    def step(self, action):
        new_action, replaced = self.action(action)
        obs, rew, terminated, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        # End key: human-requested early termination (terminated, NOT truncated).
        # Downstream HumanClassifierWrapper turns this into the actual reward.
        if self.request_episode_done:
            terminated = True
            self.request_episode_done = False
        return obs, rew, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        base = self.env
        while hasattr(base, "env"):
            base = base.env
        if hasattr(base, "curr_path_length"):
            base.curr_path_length = 0
            print("curr_path_length reset to 0")
        elif hasattr(base, "env_step"):
            base.env_step = 0
            print("env_step reset to 0")
        _wait_single_key_space("Environment reset. Press SPACE to start trajectory... ")
        return obs, info


# ======================================================================
#  SO-101 leader teleoperation (continuous joints)
# ======================================================================

class SO101LeaderIntervention(gym.ActionWrapper):
    """Use an SO-101 leader arm to override the policy action.

    The leader outputs continuous joint positions (normalized space). We convert
    them to radians and pass absolute joint targets to the env step().

    Recording / episode control:
      End   End episode
      ;     Toggle intervention mode (leader vs. policy)
      m/n    Single key, no Enter: move leader to target (m) or skip (n)
    """

    def __init__(
        self,
        env,
        leader_port: str,
        leader_id: str,
        leader_calibration_dir=None,
        action_indices=None,
    ):
        super().__init__(env)

        self.action_indices = action_indices
        self.intervened = False
        self.request_episode_done = False

        # Resolve base env for conversions
        base_env = env
        while hasattr(base_env, "env"):
            base_env = base_env.env
        if not hasattr(base_env, "_normalized_to_radians"):
            raise AttributeError("SO101LeaderIntervention requires So101Env base.")

        self._base_env = base_env
        self._action_scale = np.asarray(base_env._action_scale, dtype=np.float32)
        self._qpos_min = np.asarray(base_env._qpos_min, dtype=np.float32)
        self._qpos_max = np.asarray(base_env._qpos_max, dtype=np.float32)
        # Leader teleoperator (lerobot)
        from pathlib import Path
        from lerobot.teleoperators.so_leader import SO101Leader
        from lerobot.teleoperators.so_leader.config_so_leader import SOLeaderTeleopConfig

        leader_cfg = SOLeaderTeleopConfig(
            port=leader_port,
            id=leader_id,
            calibration_dir=Path(leader_calibration_dir)
            if leader_calibration_dir
            else None,
            use_degrees=False,  # keep normalized space for conversion
        )
        self._leader = SO101Leader(leader_cfg)
        self._leader.connect()

        self._motor_names = [
            "shoulder_pan", "shoulder_lift", "elbow_flex",
            "wrist_flex", "wrist_roll", "gripper",
        ]
        self._pending_move_leader_to_follower = False
        # Keyboard listener for recording / intervention toggles
        from pynput import keyboard

        self._kb = keyboard
        self.listener = keyboard.Listener(on_press=self._on_press)
        self.listener.start()

    # ---- callbacks ----

    def _on_press(self, key):
        if key == self._kb.Key.end:
            self.request_episode_done = True
            print("\n[Episode END] → 本轨迹结束，请评价 Success? (1/0)")
            return

        try:
            k = key.char.lower() if hasattr(key, "char") and key.char else None
        except AttributeError:
            k = None

        if k == ";":
            self.intervened = not self.intervened
            print(f"\n[Intervention {'ON' if self.intervened else 'OFF'}]")
            if not self.intervened:
                # Sync policy target to current pose to avoid a sudden jump.
                self._base_env._target_qpos = (
                    self._base_env._read_joint_positions().astype(np.float32)
                )
            else:
                # Request leader to move to follower pose (handled in step)
                self._pending_move_leader_to_follower = True

    def _read_leader_qpos_normalized(self) -> np.ndarray:
        action_dict = self._leader.get_action()
        return np.array(
            [action_dict[f"{name}.pos"] for name in self._motor_names],
            dtype=np.float64,
        )

    def _read_leader_qpos(self) -> np.ndarray:
        normalized = self._read_leader_qpos_normalized()
        return self._base_env._normalized_to_radians(normalized).astype(np.float32)

    def _send_leader_target_normalized(self, target_norm: np.ndarray):
        values = {name: float(target_norm[i]) for i, name in enumerate(self._motor_names)}
        self._leader.bus.sync_write("Goal_Position", values)

    def _prompt_and_move_leader_to_normalized(self, target_norm: np.ndarray, prompt: str):
        choice = _wait_single_key_m_n(prompt)
        if choice != "m":
            print("Skip moving leader.")
            return

        current_norm = self._read_leader_qpos_normalized()
        steps = max(getattr(self._base_env, "_reset_steps", 50), 2)
        path = np.linspace(current_norm, target_norm, steps)

        self._leader.bus.enable_torque()
        try:
            for p in path:
                self._send_leader_target_normalized(p)
                time.sleep(1.0 / max(self._base_env.hz, 1))
            time.sleep(0.3)
        finally:
            _wait_single_key_b("Press 'b' to disable leader torque: ")
            self._leader.bus.disable_torque()

    def _prompt_and_move_leader_to_qpos(self, target_qpos_rad: np.ndarray, prompt: str):
        target_norm = self._base_env._radians_to_normalized(target_qpos_rad)
        self._prompt_and_move_leader_to_normalized(target_norm, prompt)

    def _wait_space_with_leader_control(self) -> np.ndarray:
        """等待 space 按键，同时允许 leader 实时控制 follower 位置。
        
        Returns:
            当前的 observation
        """
        from pynput import keyboard

        space_pressed = [False]

        def on_press(key):
            if key == keyboard.Key.space:
                space_pressed[0] = True

        listener = keyboard.Listener(on_press=on_press)
        listener.start()

        print("Use leader to position follower, then press SPACE to start trajectory...")

        # 确保 leader torque 是关闭的，让用户可以手动移动 leader
        try:
            self._leader.bus.disable_torque()
        except Exception:
            pass

        while not space_pressed[0]:
            # 读取 leader 位置
            leader_qpos = self._read_leader_qpos()
            # 直接发送给 follower（绕过 step，不影响 episode 计数）
            self._base_env._send_joint_command(leader_qpos)
            time.sleep(1.0 / max(self._base_env.hz, 1))

        listener.stop()
        print("space - Trajectory started!")

        # 同步 target_qpos 为当前实际位置，避免开始后跳变
        current_qpos = self._base_env._read_joint_positions().astype(np.float32)
        self._base_env._target_qpos = current_qpos

        # 返回当前 observation
        return self._base_env._get_obs()

    # ---- ActionWrapper interface ----

    def action(self, action: np.ndarray):
        leader_action = self._read_leader_qpos()

        if self.action_indices is not None:
            filtered = np.zeros_like(leader_action)
            filtered[self.action_indices] = leader_action[self.action_indices]
            leader_action = filtered

        if self.intervened:
            return leader_action, True

        action = np.clip(action, self._qpos_min, self._qpos_max)

        return action, False

    def step(self, action):
        if self._pending_move_leader_to_follower:
            self._pending_move_leader_to_follower = False
            follower_qpos = self._base_env._read_joint_positions().astype(np.float32)
            self._prompt_and_move_leader_to_qpos(
                follower_qpos,
                "Move leader to follower? [m] move [n] skip: ",
            )

        new_action, replaced = self.action(action)
        obs, rew, terminated, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        # End key: human-requested early termination (terminated, NOT truncated).
        if self.request_episode_done:
            terminated = True
            self.request_episode_done = False
        return obs, rew, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Move leader to the same reset pose as follower.
        self._prompt_and_move_leader_to_normalized(
            self._base_env._home_qpos_norm,
            "Move leader to reset pose? [m] move [n] skip: ",
        )
        base = self.env
        while hasattr(base, "env"):
            base = base.env
        if hasattr(base, "curr_path_length"):
            base.curr_path_length = 0
            print("curr_path_length reset to 0")
        elif hasattr(base, "env_step"):
            base.env_step = 0
            print("env_step reset to 0")
        
        # 等待 space 时允许 leader 控制 follower，支持自定义初始位置
        obs = self._wait_space_with_leader_control()
        
        return obs, info

    def close(self):
        if hasattr(self, "listener"):
            self.listener.stop()
        if hasattr(self, "_leader") and self._leader.is_connected:
            self._leader.disconnect()
        return super().close()


# ======================================================================
#  Human classifier (terminal prompt)
# ======================================================================

class HumanClassifierWrapper(gym.Wrapper):
    """At the end of each episode, ask the human operator whether
    the trajectory was successful (1) or not (0).

    Reward contract (matches the design in `pi*0.6` / RECAP):

    - per-step (intermediate): reward unchanged (the env already returns 0).
    - episode end (`terminated` OR `truncated`):
        success -> ``rew = +1``
        fail    -> ``rew = c_fail`` (configurable, default -1000)

    A subsequent ``RewardBias(-1)`` per step combined with a sufficiently
    negative ``c_fail`` (with ``|c_fail| >> max_episode_length``) makes the
    cumulative return of any early-failure trajectory strictly worse than
    that of a long trajectory that eventually fails, removing the
    "death is good" reward-hacking incentive.
    """

    def __init__(self, env, c_fail: float = -1000.0):
        super().__init__(env)
        self.c_fail = float(c_fail)

    def step(self, action):
        obs, rew, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            succeed = bool(int(_wait_single_key_0_1("Success? (1/0): ")))
            rew = 1.0 if succeed else self.c_fail
            info["succeed"] = succeed
        else:
            info["succeed"] = False
        return obs, rew, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info["succeed"] = False
        return obs, info
