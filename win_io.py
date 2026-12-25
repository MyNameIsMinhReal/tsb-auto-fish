"""Native Windows screen capture, hardware input (SendInput), and hotkeys."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import time
from typing import Dict, Optional, Tuple

import numpy as np
import win32con
import win32gui
import win32ui

# Enable Per-Monitor DPI awareness so screen coords match real pixel resolution
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

user32 = ctypes.windll.user32

# SendInput constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

# DirectInput hardware scan codes and virtual-key codes for common keys
SCAN_CODES: Dict[str, Tuple[int, int]] = {
    "e": (0x45, 0x12),
    "f": (0x46, 0x21),
    "w": (0x57, 0x11),
    "a": (0x41, 0x1E),
    "s": (0x53, 0x1F),
    "d": (0x44, 0x20),
    "space": (0x20, 0x39),
    "1": (0x31, 0x02),
    "2": (0x32, 0x03),
    "3": (0x33, 0x04),
    "4": (0x34, 0x05),
}

# Virtual-Key constants for hotkeys
VK_F6 = 0x75  # 117
VK_F7 = 0x76  # 118
VK_F8 = 0x77  # 119
VK_F9 = 0x78  # 120

ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("_union",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("_union", _INPUT_UNION),
    ]


def get_screen_size() -> Tuple[int, int]:
    return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))


def is_roblox_focused() -> bool:
    hwnd = win32gui.GetForegroundWindow()
    if not hwnd:
        return False
    title = win32gui.GetWindowText(hwnd) or ""
    return "roblox" in title.lower()


class ScreenCapturer:
    """Fast Win32 GDI BitBlt screen capture returning BGR numpy arrays."""

    def __init__(self) -> None:
        self.screen_w, self.screen_h = get_screen_size()
        self._hwnd = win32gui.GetDesktopWindow()
        self._w_dc = win32gui.GetWindowDC(self._hwnd)
        self._dc_obj = win32ui.CreateDCFromHandle(self._w_dc)
        self._c_dc = self._dc_obj.CreateCompatibleDC()
        self._bmp = None
        self._bmp_size: Tuple[int, int] = (0, 0)

    def _ensure_bitmap(self, w: int, h: int) -> None:
        if self._bmp is not None and self._bmp_size == (w, h):
            return
        if self._bmp is not None:
            win32gui.DeleteObject(self._bmp.GetHandle())
        bmp = win32ui.CreateBitmap()
        bmp.CreateCompatibleBitmap(self._dc_obj, w, h)
        self._c_dc.SelectObject(bmp)
        self._bmp = bmp
        self._bmp_size = (w, h)

    def grab(self, region: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
        """Grab (x, y, w, h) or full screen as contiguous BGR uint8 array."""
        if region is None:
            x, y, w, h = 0, 0, self.screen_w, self.screen_h
        else:
            x, y, w, h = region
            x = max(0, min(x, self.screen_w - 1))
            y = max(0, min(y, self.screen_h - 1))
            w = max(1, min(w, self.screen_w - x))
            h = max(1, min(h, self.screen_h - y))

        self._ensure_bitmap(w, h)
        self._c_dc.BitBlt((0, 0), (w, h), self._dc_obj, (x, y), win32con.SRCCOPY)
        raw = self._bmp.GetBitmapBits(True)
        img = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))
        return np.ascontiguousarray(img[:, :, :3])

    def close(self) -> None:
        try:
            if self._bmp is not None:
                win32gui.DeleteObject(self._bmp.GetHandle())
                self._bmp = None
            self._c_dc.DeleteDC()
            self._dc_obj.DeleteDC()
            win32gui.ReleaseDC(self._hwnd, self._w_dc)
        except Exception:
            pass


class InputController:
    """Tracks pressed mouse/key states and guarantees clean release on stop."""

    def __init__(self) -> None:
        self.left_down: bool = False
        self._held_keys: set[str] = set()

    def _send_mouse(self, flags: int, dx: int = 0, dy: int = 0) -> None:
        inp = INPUT(type=INPUT_MOUSE)
        inp.mi = MOUSEINPUT(dx, dy, 0, flags, 0, 0)
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    def _send_scan_key(self, vk_code: int, scan_code: int, key_up: bool = False) -> None:
        flags = KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if key_up else 0)
        inp = INPUT(type=INPUT_KEYBOARD)
        inp.ki = KEYBDINPUT(vk_code, scan_code, flags, 0, 0)
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    def set_left_mouse(self, down: bool) -> None:
        if down and not self.left_down:
            self._send_mouse(MOUSEEVENTF_LEFTDOWN)
            self.left_down = True
        elif not down and self.left_down:
            self._send_mouse(MOUSEEVENTF_LEFTUP)
            self.left_down = False

    def click_left(self, hold_sec: float = 0.05) -> None:
        self.set_left_mouse(True)
        time.sleep(max(0.01, hold_sec))
        self.set_left_mouse(False)

    def click_at(
        self,
        screen_x: int,
        screen_y: int,
        hold_sec: float = 0.07,
        restore_cursor: bool = True,
    ) -> None:
        """Move cursor to (screen_x, screen_y), wake Roblox hover, click LMB, and restore."""
        prev_pos = win32gui.GetCursorPos() if restore_cursor else None
        self.set_left_mouse(False)
        user32.SetCursorPos(int(screen_x), int(screen_y))
        # Tiny relative mouse move so Roblox registers UI button hover before click
        self._send_mouse(MOUSEEVENTF_MOVE, dx=1, dy=0)
        time.sleep(0.05)
        self.click_left(hold_sec=hold_sec)
        time.sleep(0.04)
        if prev_pos is not None:
            user32.SetCursorPos(int(prev_pos[0]), int(prev_pos[1]))
            self._send_mouse(MOUSEEVENTF_MOVE, dx=1, dy=0)

    def press_key(self, key_name: str, hold_sec: float = 0.12) -> None:
        pair = SCAN_CODES.get(key_name.lower())
        if pair is None:
            raise ValueError(f"Unsupported key: {key_name}")
        vk_code, scan_code = pair
        self._send_scan_key(vk_code, scan_code, key_up=False)
        self._held_keys.add(key_name.lower())
        time.sleep(max(0.02, hold_sec))
        self._send_scan_key(vk_code, scan_code, key_up=True)
        self._held_keys.discard(key_name.lower())

    def release_all(self) -> None:
        if self.left_down:
            self._send_mouse(MOUSEEVENTF_LEFTUP)
            self.left_down = False
        for key_name in list(self._held_keys):
            pair = SCAN_CODES.get(key_name)
            if pair is not None:
                self._send_scan_key(pair[0], pair[1], key_up=True)
            self._held_keys.discard(key_name)


class HotkeyPoller:
    """Non-blocking edge-triggered global hotkey detector via GetAsyncKeyState."""

    def __init__(self, vk_codes: list[int]) -> None:
        self._prev: Dict[int, bool] = {vk: False for vk in vk_codes}

    def just_pressed(self, vk: int) -> bool:
        down = bool(user32.GetAsyncKeyState(vk) & 0x8000)
        was_down = self._prev.get(vk, False)
        self._prev[vk] = down
        return down and not was_down
