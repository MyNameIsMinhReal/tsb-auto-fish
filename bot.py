"""TSB Auto Fishing (External Computer-Vision Macro) — Main Runner.

Hotkeys:
  F6 : Start / Pause
  F7 : Toggle Debug Preview window
  F8 : Emergency Stop & Exit
"""

from __future__ import annotations

import json
import sys
import time
import tkinter as tk
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from vision import (
    Box,
    TrackAnalysis,
    analyze_track,
    detect_bite_exclamation,
    detect_e_prompt,
    detect_fishing_track,
    detect_lake_direction,
    detect_open_present_button,
    direction_to_keys,
    draw_debug_overlay,
    is_track_patch_valid,
)
from win_io import (
    HotkeyPoller,
    InputController,
    ScreenCapturer,
    find_roblox_window,
    get_window_client_rect,
    is_roblox_focused,
)

# Support both running from Python source and PyInstaller standalone .exe
APP_DIR = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
CONFIG_PATH = APP_DIR / "config.json"

DEFAULT_CONFIG: dict = {
    "hotkeys": {"toggle_vk": 117, "debug_vk": 118, "stop_vk": 119, "snap_vk": 120},
    "safety": {
        "only_when_roblox_focused": True,
        "capture_roblox_only": True,
        "show_debug_window": True,
    },
    "fishing": {
        "cast_key": "e",
        "cast_hold_sec": 0.9,
        "post_cast_delay_sec": 0.85,
        "e_retry_check_delay_sec": 0.3,
        "hook_action": "click",
        "hook_hold_sec": 0.06,
        "post_hook_delay_sec": 0.08,
        "hook_grace_sec": 2.0,
        "wait_bite_timeout_sec": 28.0,
        "track_lost_timeout_sec": 0.75,
        "post_catch_delay_sec": 1.6,
        "auto_open_present": True,
        "open_present_delay_sec": 1.15,
        "loop_hz": 90,
    },
    "recovery": {
        "enabled": True,
        "detect_facing_direction": True,
        "step_forward_every_catches": 3,
        "step_forward_steps": 1,
        "step_forward_hold_sec": 0.065,
        "step_forward_verify_e": True,
        "missing_prompt_wait_sec": 1.6,
        "step_hold_sec": 0.10,
        "step_settle_sec": 0.35,
        "max_rounds": 2,
    },
    "roi": {
        "bite_x1": 0.32,
        "bite_x2": 0.68,
        "bite_y1": 0.16,
        "bite_y2": 0.66,
        "track_x1": 0.24,
        "track_x2": 0.74,
        "track_y1": 0.12,
        "track_y2": 0.92,
        "prompt_x1": 0.26,
        "prompt_x2": 0.74,
        "prompt_y1": 0.28,
        "prompt_y2": 0.88,
        "present_x1": 0.35,
        "present_x2": 0.65,
        "present_y1": 0.72,
        "present_y2": 0.88,
    },
    "controller": {
        "kp": 1.25,
        "kd_bar": 0.14,
        "kd_fish": 0.11,
        "gravity_bias": 0.025,
        "deadzone": 0.005,
        "top_lock_y": 0.08,
        "bottom_rest_y": 0.90,
    },
}


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        CONFIG_PATH.write_text(
            json.dumps(DEFAULT_CONFIG, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Created default config at {CONFIG_PATH}")
        return json.loads(json.dumps(DEFAULT_CONFIG))

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        user_cfg = json.load(f)

    # Merge any newly added default keys safely
    merged = json.loads(json.dumps(DEFAULT_CONFIG))
    for section, values in user_cfg.items():
        if isinstance(values, dict) and isinstance(merged.get(section), dict):
            merged[section].update(values)
        else:
            merged[section] = values
    return merged


class DebugWindow:
    """Lightweight tkinter + Pillow debug preview (works with opencv-headless)."""

    def __init__(
        self,
        title: str,
        on_close: Callable[[], None],
        on_toggle: Optional[Callable[[], None]] = None,
        on_snap: Optional[Callable[[], None]] = None,
        on_stop: Optional[Callable[[], None]] = None,
    ) -> None:
        self.title = title
        self._on_close = on_close
        self._on_toggle = on_toggle
        self._on_snap = on_snap
        self._on_stop = on_stop
        self._root: Optional[tk.Tk] = None
        self._label: Optional[tk.Label] = None
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._last_draw: float = 0.0

    def _ensure_open(self) -> bool:
        if self._root is not None:
            return True
        try:
            root = tk.Tk()
            root.title(self.title)
            root.configure(bg="#141414")
            root.geometry("+20+20")
            root.protocol("WM_DELETE_WINDOW", self._handle_close)

            label = tk.Label(root, bg="#141414", bd=0)
            label.pack()

            bar = tk.Frame(root, bg="#1d1d1d", pady=5, padx=6)
            bar.pack(fill="x")
            btn_style = {
                "bg": "#2d2d2d",
                "fg": "#f0f0f0",
                "activebackground": "#3e3e3e",
                "activeforeground": "#ffffff",
                "relief": "flat",
                "padx": 10,
                "pady": 3,
                "font": ("Segoe UI", 9),
            }
            if self._on_toggle is not None:
                tk.Button(bar, text="Start / Pause (F6)", command=self._on_toggle, **btn_style).pack(
                    side="left", padx=3
                )
            tk.Button(bar, text="Hide Preview (F7)", command=self._handle_close, **btn_style).pack(
                side="left", padx=3
            )
            if self._on_snap is not None:
                tk.Button(bar, text="Snapshot (F9)", command=self._on_snap, **btn_style).pack(
                    side="left", padx=3
                )
            if self._on_stop is not None:
                stop_style = dict(btn_style, bg="#6e2222", activebackground="#8e2c2c")
                tk.Button(bar, text="Stop (F8)", command=self._on_stop, **stop_style).pack(
                    side="right", padx=3
                )

            self._root = root
            self._label = label
            return True
        except Exception as exc:
            print(f"[DebugWindow] Cannot open window: {exc}")
            return False

    def _handle_close(self) -> None:
        self.close()
        self._on_close()

    def update(
        self,
        bgr_frame: np.ndarray,
        min_interval_sec: float = 0.06,
        pump_idle: bool = True,
    ) -> None:
        now = time.perf_counter()
        if (now - self._last_draw) < min_interval_sec:
            if pump_idle and self._root is not None:
                try:
                    self._root.update()
                except tk.TclError:
                    self._handle_close()
            return

        if not self._ensure_open() or self._root is None or self._label is None:
            return

        try:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            photo = ImageTk.PhotoImage(image=img)
            self._label.configure(image=photo)
            self._photo = photo  # keep reference alive
            self._root.update_idletasks()
            self._root.update()
            self._last_draw = now
        except tk.TclError:
            self._handle_close()

    def close(self) -> None:
        if self._root is not None:
            try:
                self._root.destroy()
            except Exception:
                pass
            self._root = None
            self._label = None
            self._photo = None


class FishingBot:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.capturer = ScreenCapturer()
        self.io = InputController()

        hk = cfg["hotkeys"]
        self.vk_toggle = int(hk["toggle_vk"])
        self.vk_debug = int(hk["debug_vk"])
        self.vk_stop = int(hk["stop_vk"])
        self.vk_snap = int(hk.get("snap_vk", 120))
        self.hotkeys = HotkeyPoller([self.vk_toggle, self.vk_debug, self.vk_stop, self.vk_snap])

        self.running = False
        self.show_debug = bool(cfg["safety"].get("show_debug_window", True))
        self.only_roblox = bool(cfg["safety"].get("only_when_roblox_focused", True))
        self.capture_roblox_only = bool(cfg["safety"].get("capture_roblox_only", True))
        self.roblox_hwnd: Optional[int] = None
        self._last_hwnd_scan: float = 0.0
        self._last_roblox_full: Optional[np.ndarray] = None
        self._window_rect: Tuple[int, int, int, int] = (
            0,
            0,
            self.capturer.screen_w,
            self.capturer.screen_h,
        )

        # State machine
        self.state = "PAUSED"
        self.state_since = time.perf_counter()
        self.track_box: Optional[Box] = None
        self.track_seen_in_reel: bool = False
        self.track_lost_since: Optional[float] = None
        self._reel_frame_idx: int = 0
        self.prev_fish_y: Optional[float] = None
        self.last_fish_seen_time: float = 0.0
        self._last_warn_time: float = 0.0
        self._prompt_streak: int = 0
        self._present_streak: int = 0
        self._bite_streak: int = 0
        self.presents_opened: int = 0

        # Auto-reposition recovery state (bounded 3x3 micro-step probe oriented toward lake)
        self.lake_dir: str = "FRONT"
        self._last_dir_check: float = 0.0
        self._recover_steps: list[str] = self._build_recover_steps("FRONT")
        self._recover_idx: int = 0
        self._recover_round: int = 0
        self._recover_next_action_at: float = 0.0
        self._skip_recover_once: bool = False
        self._catches_since_nudge: int = 0
        self._pending_forward_nudge: bool = False

        # PD controller history
        self.prev_bar_norm: Optional[float] = None
        self.prev_fish_norm: Optional[float] = None
        self.prev_ctrl_time: Optional[float] = None
        self.bar_vel: float = 0.0
        self.fish_vel: float = 0.0
        self.catch_count: int = 0

        # Precompute compact union capture region relative to current viewport size
        self.screen_size: Tuple[int, int] = (self.capturer.screen_w, self.capturer.screen_h)
        self.capture_region: Tuple[int, int, int, int] = (0, 0, 1, 1)
        self.horizon_region: Tuple[int, int, int, int] = (0, 0, 1, 1)
        self.local_roi: dict[str, float] = {}
        self._recompute_regions(self.capturer.screen_w, self.capturer.screen_h)

    def _recompute_regions(self, sw: int, sh: int) -> None:
        """Compute ROI crop boxes for a viewport of size (sw, sh)."""
        self.screen_size = (sw, sh)
        rcfg = self.cfg["roi"]
        ux1 = max(
            0,
            int(sw * min(rcfg["bite_x1"], rcfg["track_x1"], rcfg["prompt_x1"], rcfg["present_x1"])),
        )
        uy1 = max(
            0,
            int(sh * min(rcfg["bite_y1"], rcfg["track_y1"], rcfg["prompt_y1"], rcfg["present_y1"])),
        )
        ux2 = min(
            sw,
            int(sw * max(rcfg["bite_x2"], rcfg["track_x2"], rcfg["prompt_x2"], rcfg["present_x2"])),
        )
        uy2 = min(
            sh,
            int(sh * max(rcfg["bite_y2"], rcfg["track_y2"], rcfg["prompt_y2"], rcfg["present_y2"])),
        )
        uw = max(1, ux2 - ux1)
        uh = max(1, uy2 - uy1)
        self.capture_region = (ux1, uy1, uw, uh)
        hx1 = max(0, int(sw * 0.05))
        hy1 = max(0, int(sh * 0.30))
        hx2 = min(sw, int(sw * 0.95))
        hy2 = min(sh, int(sh * 0.60))
        self.horizon_region = (hx1, hy1, max(1, hx2 - hx1), max(1, hy2 - hy1))
        self.local_roi = {
            "bite_x1": (sw * rcfg["bite_x1"] - ux1) / uw,
            "bite_x2": (sw * rcfg["bite_x2"] - ux1) / uw,
            "bite_y1": (sh * rcfg["bite_y1"] - uy1) / uh,
            "bite_y2": (sh * rcfg["bite_y2"] - uy1) / uh,
            "track_x1": (sw * rcfg["track_x1"] - ux1) / uw,
            "track_x2": (sw * rcfg["track_x2"] - ux1) / uw,
            "track_y1": (sh * rcfg["track_y1"] - uy1) / uh,
            "track_y2": (sh * rcfg["track_y2"] - uy1) / uh,
            "prompt_x1": (sw * rcfg["prompt_x1"] - ux1) / uw,
            "prompt_x2": (sw * rcfg["prompt_x2"] - ux1) / uw,
            "prompt_y1": (sh * rcfg["prompt_y1"] - uy1) / uh,
            "prompt_y2": (sh * rcfg["prompt_y2"] - uy1) / uh,
            "present_x1": (sw * rcfg["present_x1"] - ux1) / uw,
            "present_x2": (sw * rcfg["present_x2"] - ux1) / uw,
            "present_y1": (sh * rcfg["present_y1"] - uy1) / uh,
            "present_y2": (sh * rcfg["present_y2"] - uy1) / uh,
        }

    def _ensure_roblox_hwnd(self) -> Optional[int]:
        now = time.perf_counter()
        if self.roblox_hwnd is not None and get_window_client_rect(self.roblox_hwnd) is not None:
            return self.roblox_hwnd
        if (now - self._last_hwnd_scan) >= 0.5:
            self.roblox_hwnd = find_roblox_window()
            self._last_hwnd_scan = now
        return self.roblox_hwnd

    def _grab_roi_frame(self, fast_foreground: bool = False) -> Optional[np.ndarray]:
        """Grab fishing ROI strictly inside Roblox's client rect.

        Hybrid capture:
        - When Roblox is focused (on top of desktop) -> fast ROI-only BitBlt (~16-28ms)
          scoped strictly to Roblox's client rect (wx, wy, cw, ch).
        - When Roblox is behind another window -> PrintWindow (ignores overlapping apps).
        """
        if self.capture_roblox_only:
            hwnd = self._ensure_roblox_hwnd()
            if hwnd is None:
                self._last_roblox_full = None
                return None
            rect = get_window_client_rect(hwnd)
            if rect is None:
                self.roblox_hwnd = None
                self._last_roblox_full = None
                return None
            wx, wy, cw, ch = rect
            self._window_rect = rect
            if (cw, ch) != self.screen_size:
                self._recompute_regions(cw, ch)

            ux, uy, uw, uh = self.capture_region
            if fast_foreground and is_roblox_focused(hwnd):
                # Roblox is actively on top -> ultra-fast BitBlt strictly inside Roblox client rect!
                self._last_roblox_full = None
                return self.capturer.grab((wx + ux, wy + uy, uw, uh))

            res = self.capturer.grab_window(hwnd)
            if res is None:
                self.roblox_hwnd = None
                self._last_roblox_full = None
                return None
            full_win, _ = res
            self._last_roblox_full = full_win
            return np.ascontiguousarray(full_win[uy : uy + uh, ux : ux + uw])

        self._last_roblox_full = None
        self._window_rect = (0, 0, self.capturer.screen_w, self.capturer.screen_h)
        if self.screen_size != (self.capturer.screen_w, self.capturer.screen_h):
            self._recompute_regions(self.capturer.screen_w, self.capturer.screen_h)
        return self.capturer.grab(self.capture_region)

    def _grab_locked_track_patch(self) -> Optional[Tuple[np.ndarray, int, int]]:
        """Ultra-fast (~16ms / 60 FPS) BitBlt of ONLY a tight box around self.track_box."""
        if self.track_box is None:
            return None
        wx, wy, cw, ch = self._window_rect
        ux, uy, _, _ = self.capture_region
        tx, ty, tw, th = self.track_box
        pad_x = 32
        pad_y = 32
        px = max(0, ux + tx - pad_x)
        py = max(0, uy + ty - pad_y)
        pw = min(cw - px, tw + 2 * pad_x)
        ph = min(ch - py, th + 2 * pad_y)
        if pw <= tw or ph <= th:
            return None
        patch = self.capturer.grab((wx + px, wy + py, pw, ph))
        # Return patch plus offset of track_box inside patch
        return patch, (ux + tx) - px, (uy + ty) - py

    @staticmethod
    def _build_recover_steps(direction: str) -> list[str]:
        """Build a zero-net-drift 3x3 probe oriented toward the detected lake direction."""
        f, b, l, r = direction_to_keys(direction)
        return [
            f, f,        # 1..2 steps toward lake
            b, b, b,     # back to origin + 1 step away (in case walked too far)
            f, l,        # back to origin + 1 step left
            f,           # forward-left
            b, r, r,     # 1 step right of origin
            f,           # forward-right
            b, l,        # return cleanly to origin
        ]

    def _refresh_lake_direction(self, force: bool = False) -> str:
        rcv = self.cfg.get("recovery", {})
        if not bool(rcv.get("detect_facing_direction", True)):
            self.lake_dir = "FRONT"
            return self.lake_dir
        now = time.perf_counter()
        if not force and (now - self._last_dir_check) < 0.75:
            return self.lake_dir
        hx, hy, hw, hh = self.horizon_region
        if self.capture_roblox_only and self._last_roblox_full is not None:
            horizon = self._last_roblox_full[hy : hy + hh, hx : hx + hw]
        elif self.capture_roblox_only and self.roblox_hwnd is not None and is_roblox_focused(self.roblox_hwnd):
            wx, wy, _, _ = self._window_rect
            horizon = self.capturer.grab((wx + hx, wy + hy, hw, hh))
        elif self.capture_roblox_only:
            return self.lake_dir
        else:
            horizon = self.capturer.grab(self.horizon_region)
        if horizon.size == 0:
            return self.lake_dir
        direction, _ = detect_lake_direction(horizon)
        self.lake_dir = direction
        self._last_dir_check = now
        return direction

    def _do_periodic_forward_nudge(self) -> None:
        """Gently step 1-2 micro-steps toward the lake after N catches, with [E] safety rollback."""
        rcv = self.cfg.get("recovery", {})
        steps = max(1, min(3, int(rcv.get("step_forward_steps", 1))))
        hold = float(rcv.get("step_forward_hold_sec", 0.16))
        settle = float(rcv.get("step_settle_sec", 0.25))
        verify_e = bool(rcv.get("step_forward_verify_e", True))

        direction = self._refresh_lake_direction(force=True)
        fwd, back, _, _ = direction_to_keys(direction)
        print(
            f"[{time.strftime('%H:%M:%S')}] Periodic nudge: {steps} step(s) '{fwd.upper()}' "
            f"(facing={direction})"
        )

        # Check whether [E] was visible before stepping forward
        before_frame = self._grab_roi_frame()
        had_prompt_before = (
            before_frame is not None
            and detect_e_prompt(before_frame, self.local_roi, screen_size=self.screen_size)
            is not None
        )

        for _ in range(steps):
            self.io.press_key(fwd, hold_sec=hold)
            time.sleep(settle)
            if verify_e and had_prompt_before:
                after_frame = self._grab_roi_frame()
                still_has_e = (
                    after_frame is not None
                    and detect_e_prompt(after_frame, self.local_roi, screen_size=self.screen_size)
                    is not None
                )
                if not still_has_e:
                    print(
                        f"[{time.strftime('%H:%M:%S')}] Stepped past [E] -> rolling back 1 step '{back.upper()}'"
                    )
                    self.io.press_key(back, hold_sec=hold * 1.15)
                    time.sleep(settle)
                    break

    def _set_state(self, new_state: str) -> None:
        if new_state != self.state:
            print(f"[{time.strftime('%H:%M:%S')}] State: {self.state} -> {new_state}")
            self.state = new_state
            self.state_since = time.perf_counter()
            self._prompt_streak = 0
            self._bite_streak = 0
            if new_state == "REELING":
                self.track_seen_in_reel = self.track_box is not None
                self.track_lost_since = None
                self._reel_frame_idx = 0
                self._recover_round = 0
                self._skip_recover_once = False
            elif new_state == "RECOVERING":
                self.io.release_all()
                direction = self._refresh_lake_direction(force=True)
                self._recover_steps = self._build_recover_steps(direction)
                print(
                    f"[{time.strftime('%H:%M:%S')}] Lake direction detected: {direction} "
                    f"(primary step='{self._recover_steps[0].upper()}')"
                )
                self._recover_idx = 0
                self._recover_next_action_at = time.perf_counter()
            else:
                self.io.set_left_mouse(False)
                self.track_box = None
                self.track_seen_in_reel = False
                self.track_lost_since = None
                self.prev_fish_y = None
                self.prev_bar_norm = None
                self.prev_fish_norm = None
                self.prev_ctrl_time = None
                self.bar_vel = 0.0
                self.fish_vel = 0.0

    def _do_open_present(self, present_box: Box) -> None:
        """Click the 'OPEN PRESENT' UI button in screen coordinates (works Windowed & Multi-Monitor)."""
        wx, wy, _, _ = self._window_rect
        ux, uy, _, _ = self.capture_region
        bx, by, bw, bh = present_box
        sx = wx + ux + bx + bw // 2
        sy = wy + uy + by + bh // 2
        self.presents_opened += 1
        print(
            f"[{time.strftime('%H:%M:%S')}] 'OPEN PRESENT' detected -> clicking ({sx}, {sy}) "
            f"[presents={self.presents_opened}]"
        )
        self.io.click_at(sx, sy, hold_sec=0.08, restore_cursor=True)
        delay = float(self.cfg["fishing"].get("open_present_delay_sec", 1.3))
        time.sleep(delay)
        self._present_streak = 0
        self._set_state("IDLE")

    def _do_cast(self) -> None:
        fcfg = self.cfg["fishing"]
        self.io.set_left_mouse(False)
        self.io.press_key(fcfg["cast_key"], hold_sec=float(fcfg["cast_hold_sec"]))
        time.sleep(float(fcfg["post_cast_delay_sec"]))
        self._prompt_streak = 0
        self.state_since = time.perf_counter()
        self._set_state("WAITING_BITE")

    def _do_hook(self) -> None:
        fcfg = self.cfg["fishing"]
        action = str(fcfg.get("hook_action", "click")).lower()
        hold = float(fcfg.get("hook_hold_sec", 0.06))
        if action == "click":
            self.io.click_left(hold_sec=hold)
        else:
            self.io.press_key(action, hold_sec=hold)
        time.sleep(float(fcfg.get("post_hook_delay_sec", 0.25)))
        self._set_state("REELING")

    def _update_reeling_control(self, analysis: TrackAnalysis, now: float) -> None:
        ccfg = self.cfg["controller"]
        bar_norm = analysis.bar_center_norm
        fish_norm = analysis.fish_y_norm

        if fish_norm is not None:
            self.prev_fish_y = analysis.fish_y
            self.last_fish_seen_time = now
        elif self.prev_fish_norm is not None and (now - self.last_fish_seen_time) <= 0.28:
            # Brief occlusion fallback (e.g. fish crossing bar border seam or fast dart)
            fish_norm = self.prev_fish_norm

        if bar_norm is None or fish_norm is None:
            return

        # Compute snappy velocities (responsive EMA for 50-60 FPS tracking)
        if self.prev_ctrl_time is not None:
            dt = max(0.005, min(0.15, now - self.prev_ctrl_time))
            if self.prev_bar_norm is not None:
                raw_bv = (bar_norm - self.prev_bar_norm) / dt
                self.bar_vel = 0.65 * raw_bv + 0.35 * self.bar_vel
            if self.prev_fish_norm is not None:
                raw_fv = (fish_norm - self.prev_fish_norm) / dt
                self.fish_vel = 0.65 * raw_fv + 0.35 * self.fish_vel

        self.prev_bar_norm = bar_norm
        self.prev_fish_norm = fish_norm
        self.prev_ctrl_time = now

        # Edge locks: avoid bouncing at bottom or falling off top
        if fish_norm <= float(ccfg["top_lock_y"]):
            self.io.set_left_mouse(True)
            return
        if fish_norm >= float(ccfg["bottom_rest_y"]) and bar_norm >= float(ccfg["bottom_rest_y"]) - 0.04:
            self.io.set_left_mouse(False)
            return

        # PD control signal:
        # Image Y grows downward, so error = bar_norm - fish_norm > 0 means fish is ABOVE bar -> HOLD LMB.
        error = bar_norm - fish_norm
        signal = (
            float(ccfg["kp"]) * error
            + float(ccfg["kd_bar"]) * self.bar_vel
            - float(ccfg["kd_fish"]) * self.fish_vel
            + float(ccfg["gravity_bias"])
        )

        dz = float(ccfg["deadzone"])
        if signal > dz:
            self.io.set_left_mouse(True)
        elif signal < -dz:
            self.io.set_left_mouse(False)

    def _save_snapshot(
        self,
        frame: np.ndarray,
        label: str,
        bang_box: Optional[Box],
        analysis: Optional[TrackAnalysis],
        prompt_box: Optional[Box],
        present_box: Optional[Box],
        fps: float,
    ) -> None:
        out_dir = APP_DIR / "debug_out"
        out_dir.mkdir(exist_ok=True)
        ts = time.strftime("%H%M%S")
        raw_path = out_dir / f"snap_{ts}_raw.png"
        dbg_path = out_dir / f"snap_{ts}_dbg.png"
        vis = draw_debug_overlay(
            frame,
            label,
            self.local_roi,
            bang_box=bang_box,
            track_box=self.track_box,
            analysis=analysis,
            prompt_box=prompt_box,
            present_box=present_box,
            lake_dir=self.lake_dir,
            holding_mouse=self.io.left_down,
            fps=fps,
        )
        cv2.imwrite(str(raw_path), frame)
        cv2.imwrite(str(dbg_path), vis)
        print(f"[F9] Saved snapshot -> {dbg_path}")

    def run(self) -> None:
        print("=" * 56)
        print("  TSB Auto Fish (External CV Macro)")
        print("  [F6] Start / Pause")
        print("  [F7] Toggle Debug Window")
        print("  [F8] Emergency Stop & Exit")
        print("  [F9] Save Debug Snapshot (to debug_out/)")
        print("=" * 56)
        print("Ready. Stand at the lake facing the water, then press F6.")

        target_dt = 1.0 / max(15.0, float(self.cfg["fishing"].get("loop_hz", 60)))
        fps = 0.0
        roi_cfg = self.local_roi
        fcfg = self.cfg["fishing"]

        stop_requested = False
        snap_requested = False

        def _hide_debug() -> None:
            self.show_debug = False

        def _toggle_running() -> None:
            self.running = not self.running
            if self.running:
                print("[F6] STARTED")
                self._set_state("IDLE")
            else:
                print("[F6] PAUSED")
                self.io.release_all()
                self._set_state("PAUSED")

        def _request_snap() -> None:
            nonlocal snap_requested
            snap_requested = True

        def _request_stop() -> None:
            nonlocal stop_requested
            stop_requested = True

        debug_win = DebugWindow(
            "TSB Auto Fish - Debug (F7 toggle, F8 exit)",
            on_close=_hide_debug,
            on_toggle=_toggle_running,
            on_snap=_request_snap,
            on_stop=_request_stop,
        )

        try:
            while not stop_requested:
                t0 = time.perf_counter()

                # Poll global hotkeys
                if self.hotkeys.just_pressed(self.vk_stop):
                    print("[F8] Emergency Stop triggered.")
                    break

                if self.hotkeys.just_pressed(self.vk_toggle):
                    _toggle_running()

                if self.hotkeys.just_pressed(self.vk_debug):
                    self.show_debug = not self.show_debug
                    if not self.show_debug:
                        debug_win.close()

                # Ultra-fast 60 FPS hot path when actively REELING with locked track & focused Roblox!
                # Never take fast path while track_lost_since is active (prevents post-catch spam!).
                fast_reel_active = (
                    self.running
                    and self.state == "REELING"
                    and self.track_box is not None
                    and self.track_lost_since is None
                    and ((not self.only_roblox) or is_roblox_focused(self.roblox_hwnd))
                )
                if fast_reel_active and (self._reel_frame_idx % 6 != 0) and not snap_requested:
                    patch_info = self._grab_locked_track_patch()
                    if patch_info is not None:
                        patch, ox, oy = patch_info
                        tw, th = self.track_box[2], self.track_box[3]
                        if is_track_patch_valid(patch, ox, oy, tw, th):
                            local_tb = (ox, oy, tw, th)
                            an = analyze_track(patch, local_tb, self.prev_fish_y)
                            if an.bar_center is not None:
                                now = time.perf_counter()
                                self._reel_frame_idx += 1
                                self.track_seen_in_reel = True
                                self.track_lost_since = None
                                self._update_reeling_control(an, now)
                                elapsed = time.perf_counter() - t0
                                fps = 0.85 * fps + 0.15 * (1.0 / max(1e-4, elapsed))
                                sleep_time = target_dt - elapsed
                                if sleep_time > 0:
                                    time.sleep(sleep_time)
                                continue
                        # Track vanished or shifted -> immediately release LMB & run full verify!
                        self.io.set_left_mouse(False)

                frame = self._grab_roi_frame(fast_foreground=self.running)
                roi_cfg = self.local_roi
                bang_box: Optional[Box] = None
                prompt_box: Optional[Box] = None
                present_box: Optional[Box] = None
                analysis: Optional[TrackAnalysis] = None

                if frame is None:
                    self.io.release_all()
                    if self.show_debug:
                        placeholder = np.full((360, 640, 3), 24, dtype=np.uint8)
                        cv2.putText(
                            placeholder,
                            "ROBLOX NOT FOUND (or minimized)",
                            (55, 165),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (80, 180, 255),
                            2,
                        )
                        cv2.putText(
                            placeholder,
                            "Open RobloxPlayerBeta.exe to start detection",
                            (65, 205),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (200, 200, 200),
                            1,
                        )
                        debug_win.update(placeholder)
                    time.sleep(0.15)
                    continue

                focused = (not self.only_roblox) or is_roblox_focused(self.roblox_hwnd)

                if not self.running:
                    self.io.release_all()
                    # Still run passive detection in debug mode so user can verify calibration!
                    if self.show_debug:
                        self._refresh_lake_direction(force=False)
                        bang_box = detect_bite_exclamation(frame, roi_cfg)
                        self.track_box = detect_fishing_track(
                            frame, roi_cfg, self.track_box, screen_size=self.screen_size
                        )
                        if self.track_box is not None:
                            analysis = analyze_track(frame, self.track_box, self.prev_fish_y)
                        else:
                            present_box = detect_open_present_button(
                                frame, roi_cfg, screen_size=self.screen_size
                            )
                            prompt_box = detect_e_prompt(
                                frame, roi_cfg, screen_size=self.screen_size
                            )
                elif not focused:
                    self.io.release_all()
                else:
                    now = time.perf_counter()

                    # Check for 'OPEN PRESENT' button whenever not actively reeling a fish
                    if self.state != "REELING" and bool(fcfg.get("auto_open_present", True)):
                        present_box = detect_open_present_button(
                            frame, roi_cfg, screen_size=self.screen_size
                        )
                        if present_box is not None:
                            self._present_streak += 1
                            if self._present_streak >= 2:
                                self._do_open_present(present_box)
                                continue
                        else:
                            self._present_streak = 0

                    if self.state == "IDLE":
                        # If minigame or bite is already active, jump straight in
                        tb = detect_fishing_track(
                            frame, roi_cfg, screen_size=self.screen_size
                        )
                        if tb is not None:
                            self.track_box = tb
                            self._set_state("REELING")
                        else:
                            bang_box = detect_bite_exclamation(frame, roi_cfg)
                            if bang_box is not None:
                                self._do_hook()
                            else:
                                rcv = self.cfg.get("recovery", {})
                                rcv_enabled = bool(rcv.get("enabled", True))
                                if self._pending_forward_nudge:
                                    self._pending_forward_nudge = False
                                    self._do_periodic_forward_nudge()
                                    continue

                                prompt_box = detect_e_prompt(
                                    frame, roi_cfg, screen_size=self.screen_size
                                )
                                if prompt_box is not None or not rcv_enabled or self._skip_recover_once:
                                    if prompt_box is not None:
                                        self._recover_round = 0
                                    self._skip_recover_once = False
                                    self._do_cast()
                                else:
                                    # Wait briefly for [E] prompt to fade in before nudging
                                    wait_sec = float(rcv.get("missing_prompt_wait_sec", 1.2))
                                    if (now - self.state_since) >= wait_sec:
                                        max_rounds = int(rcv.get("max_rounds", 2))
                                        if self._recover_round < max_rounds:
                                            self._recover_round += 1
                                            print(
                                                f"[{time.strftime('%H:%M:%S')}] [E] prompt missing -> "
                                                f"repositioning (round {self._recover_round}/{max_rounds})..."
                                            )
                                            self._set_state("RECOVERING")
                                        else:
                                            # Exhausted recovery rounds -> fallback cast once so we never deadlock
                                            print(
                                                f"[{time.strftime('%H:%M:%S')}] [E] still not found after recovery -> fallback cast."
                                            )
                                            self._recover_round = 0
                                            self._skip_recover_once = True
                                            self._do_cast()

                    elif self.state == "RECOVERING":
                        # Immediately stop moving if [E] prompt, bite, or track appears!
                        tb = detect_fishing_track(
                            frame, roi_cfg, screen_size=self.screen_size
                        )
                        if tb is not None:
                            self.track_box = tb
                            self._set_state("REELING")
                        else:
                            bang_box = detect_bite_exclamation(frame, roi_cfg)
                            if bang_box is not None:
                                self._do_hook()
                            else:
                                prompt_box = detect_e_prompt(
                                    frame, roi_cfg, screen_size=self.screen_size
                                )
                                if prompt_box is not None:
                                    print(
                                        f"[{time.strftime('%H:%M:%S')}] Found [E] prompt after repositioning!"
                                    )
                                    self._recover_round = 0
                                    self._do_cast()
                                elif now >= self._recover_next_action_at:
                                    rcv = self.cfg.get("recovery", {})
                                    if self._recover_idx < len(self._recover_steps):
                                        key = self._recover_steps[self._recover_idx]
                                        self._recover_idx += 1
                                        step_hold = float(rcv.get("step_hold_sec", 0.22))
                                        step_settle = float(rcv.get("step_settle_sec", 0.28))
                                        self.io.press_key(key, hold_sec=step_hold)
                                        self._recover_next_action_at = time.perf_counter() + step_settle
                                    else:
                                        # Completed 3x3 probe back to origin; return to IDLE
                                        self._set_state("IDLE")

                    elif self.state == "WAITING_BITE":
                        # Check if minigame started directly
                        tb = detect_fishing_track(
                            frame, roi_cfg, screen_size=self.screen_size
                        )
                        if tb is not None:
                            self.track_box = tb
                            self._set_state("REELING")
                        else:
                            bang_box = detect_bite_exclamation(frame, roi_cfg)
                            if bang_box is not None:
                                self._bite_streak += 1
                                if self._bite_streak >= 2:
                                    print(f"[{time.strftime('%H:%M:%S')}] Bite detected! Hooking...")
                                    self._bite_streak = 0
                                    self._do_hook()
                            else:
                                self._bite_streak = 0
                                # Detect if [E] Lake / Fish prompt is STILL on screen -> E missed, retry!
                                retry_delay = float(fcfg.get("e_retry_check_delay_sec", 0.35))
                                if (now - self.state_since) >= retry_delay:
                                    prompt_box = detect_e_prompt(
                                        frame, roi_cfg, screen_size=self.screen_size
                                    )
                                    if prompt_box is not None:
                                        self._prompt_streak += 1
                                        if self._prompt_streak >= 3:
                                            print(
                                                f"[{time.strftime('%H:%M:%S')}] [E] prompt still visible -> retrying E..."
                                            )
                                            self._do_cast()
                                    else:
                                        self._prompt_streak = 0

                                if (now - self.state_since) > float(fcfg["wait_bite_timeout_sec"]):
                                    print(f"[{time.strftime('%H:%M:%S')}] Bite timeout -> recasting.")
                                    self._set_state("IDLE")

                    elif self.state == "REELING":
                        self._reel_frame_idx += 1
                        tb = detect_fishing_track(
                            frame, roi_cfg, self.track_box, screen_size=self.screen_size
                        )
                        if tb is not None:
                            self.track_box = tb
                            self.track_seen_in_reel = True
                            self.track_lost_since = None
                            analysis = analyze_track(frame, tb, self.prev_fish_y)
                            self._update_reeling_control(analysis, now)
                            if (
                                (analysis.bar_center is None or analysis.fish_y is None)
                                and (now - self._last_warn_time) >= 1.0
                            ):
                                print(
                                    f"[{time.strftime('%H:%M:%S')}] Reeling warn: "
                                    f"bar={analysis.bar_center}, fish={analysis.fish_y}, "
                                    f"track={tb}"
                                )
                                self._last_warn_time = now
                        else:
                            self.io.set_left_mouse(False)
                            if not self.track_seen_in_reel:
                                # Grace period right after hooking while minigame bar spawns
                                if (now - self.state_since) >= float(fcfg.get("hook_grace_sec", 2.2)):
                                    print(
                                        f"[{time.strftime('%H:%M:%S')}] Track did not appear after hook -> WAITING_BITE"
                                    )
                                    self._set_state("WAITING_BITE")
                            else:
                                if self.track_lost_since is None:
                                    self.track_lost_since = now
                                elif (now - self.track_lost_since) >= float(
                                    fcfg["track_lost_timeout_sec"]
                                ):
                                    self.catch_count += 1
                                    self._catches_since_nudge += 1
                                    every_n = int(
                                        self.cfg.get("recovery", {}).get(
                                            "step_forward_every_catches", 3
                                        )
                                    )
                                    if every_n > 0 and self._catches_since_nudge >= every_n:
                                        self._catches_since_nudge = 0
                                        self._pending_forward_nudge = True
                                    nudge_note = (
                                        " -> nudge queued"
                                        if self._pending_forward_nudge
                                        else f" ({self._catches_since_nudge}/{every_n})"
                                        if every_n > 0
                                        else ""
                                    )
                                    print(
                                        f"[{time.strftime('%H:%M:%S')}] Reeling ended (cycles={self.catch_count}{nudge_note}). Cooldown..."
                                    )
                                    self._set_state("COOLDOWN")

                    elif self.state == "COOLDOWN":
                        elapsed_cd = now - self.state_since
                        if elapsed_cd >= 0.55:
                            prompt_box = detect_e_prompt(
                                frame, roi_cfg, screen_size=self.screen_size
                            )
                            if prompt_box is not None:
                                self._prompt_streak += 1
                                if self._prompt_streak >= 2:
                                    self._set_state("IDLE")
                            else:
                                self._prompt_streak = 0
                        if self.state == "COOLDOWN" and elapsed_cd >= float(
                            fcfg["post_catch_delay_sec"]
                        ):
                            self._set_state("IDLE")

                label = "WAIT_ROBLOX" if (self.running and not focused) else self.state

                if self.hotkeys.just_pressed(self.vk_snap) or snap_requested:
                    snap_requested = False
                    self._save_snapshot(frame, label, bang_box, analysis, prompt_box, present_box, fps)

                if self.show_debug:
                    vis = draw_debug_overlay(
                        frame,
                        label,
                        roi_cfg,
                        bang_box=bang_box,
                        track_box=self.track_box,
                        analysis=analysis,
                        prompt_box=prompt_box,
                        present_box=present_box,
                        lake_dir=self.lake_dir,
                        holding_mouse=self.io.left_down,
                        fps=fps,
                    )
                    # Scale compactly to ~540px tall so it fits cleanly beside Roblox
                    vh, vw = vis.shape[:2]
                    scale = min(1.0, 540.0 / max(1, vh))
                    preview = cv2.resize(
                        vis, (int(vw * scale), int(vh * scale)), interpolation=cv2.INTER_AREA
                    )
                    debug_win.update(
                        preview,
                        min_interval_sec=0.14 if self.state == "REELING" else 0.06,
                        pump_idle=(self.state != "REELING"),
                    )

                elapsed = time.perf_counter() - t0
                fps = 0.85 * fps + 0.15 * (1.0 / max(1e-4, elapsed))
                sleep_time = target_dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        except KeyboardInterrupt:
            print("\nInterrupted by Ctrl+C.")
        finally:
            self.io.release_all()
            self.capturer.close()
            debug_win.close()
            print("Clean exit. All keys & mouse released.")


def main() -> int:
    cfg = load_config()
    bot = FishingBot(cfg)
    bot.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
