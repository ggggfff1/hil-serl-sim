"""Wrappers for the real SO-101 environment.

KeyBoardIntervention  – pynput-based human control for 6 joints
HumanClassifierWrapper – ask the operator to judge success
"""
import time
import numpy as np
import gymnasium as gym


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
    Enter   Start recording (1st) / End episode (2nd, triggers done + human judge)
    """

    def __init__(self, env, action_indices=None):
        super().__init__(env)

        self.action_indices = action_indices
        self.intervened = False
        self.recording = False
        self.request_episode_done = False  # 2nd Enter: 请求结束 episode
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
            if key == self._kb.Key.enter:
                was_recording = self.recording
                self.recording = not self.recording
                if self.recording:
                    # 1st Enter: 开始采集
                    print(f"\n[Recording START]")
                    base = self.env
                    while hasattr(base, "env"):
                        base = base.env
                    if hasattr(base, "curr_path_length"):
                        base.curr_path_length = 0
                        print("curr_path_length reset to 0")
                    elif hasattr(base, "env_step"):
                        base.env_step = 0
                        print("env_step reset to 0")
                else:
                    # 2nd Enter: 结束 episode，下次 step 返回 done=True
                    if was_recording:
                        self.request_episode_done = True
                        print("\n[Recording STOP] → 本轨迹结束，请评价 Success? (1/0)")
                    else:
                        print("\n[Recording STOP]")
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
        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        info["recording"] = self.recording
        # 2nd Enter 请求结束：强制 done=True，触发 HumanClassifierWrapper
        if self.request_episode_done:
            done = True
            self.request_episode_done = False
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.recording = False
        print("Environment reset. Press Enter to start recording...")
        return obs, info


# ======================================================================
#  Human classifier (terminal prompt)
# ======================================================================

class HumanClassifierWrapper(gym.Wrapper):
    """At the end of each episode, ask the human operator whether
    the trajectory was successful (1) or not (0)."""

    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        if done:
            while True:
                try:
                    rew = int(input("Success? (1/0): "))
                    assert rew in (0, 1)
                    break
                except Exception:
                    continue
        info["succeed"] = bool(rew)
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info["succeed"] = False
        return obs, info
