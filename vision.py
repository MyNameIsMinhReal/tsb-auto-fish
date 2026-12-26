"""Computer-vision detectors for TSB winter fishing minigame."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]  # (x, y, w, h)


@dataclass
class TrackAnalysis:
    bar_top: Optional[int]
    bar_bottom: Optional[int]
    bar_center: Optional[float]
    bar_height: int
    fish_y: Optional[float]
    fish_in_bar: bool
    fish_score: float
    track_h: int

    @property
    def bar_center_norm(self) -> Optional[float]:
        if self.bar_center is None or self.track_h <= 0:
            return None
        return self.bar_center / float(self.track_h)

    @property
    def fish_y_norm(self) -> Optional[float]:
        if self.fish_y is None or self.track_h <= 0:
            return None
        return self.fish_y / float(self.track_h)


def _clip_roi(
    frame_shape: Tuple[int, int], roi_cfg: Dict[str, float], prefix: str
) -> Tuple[int, int, int, int]:
    h, w = frame_shape
    x1 = max(0, min(w - 1, int(w * roi_cfg[f"{prefix}_x1"])))
    x2 = max(x1 + 1, min(w, int(w * roi_cfg[f"{prefix}_x2"])))
    y1 = max(0, min(h - 1, int(h * roi_cfg[f"{prefix}_y1"])))
    y2 = max(y1 + 1, min(h, int(h * roi_cfg[f"{prefix}_y2"])))
    return x1, y1, x2, y2


def detect_bite_exclamation(
    frame: np.ndarray, roi_cfg: Dict[str, float]
) -> Optional[Box]:
    """Detect the bright red '!' above the player's head when a fish bites."""
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = _clip_roi((fh, fw), roi_cfg, "bite")
    roi = frame[y1:y2, x1:x2]

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)

    # Pure bright red mask (works in both snowy day and dark rainy night)
    red_mask = (
        (r >= 185) & (g <= 75) & (b <= 75) & ((r - np.maximum(g, b)) >= 115)
    ).astype(np.uint8) * 255

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(red_mask)
    if num_labels <= 1:
        return None

    bars = []
    dots = []
    for i in range(1, num_labels):
        cx_box, cy_box, bw, bh, area = stats[i]
        if area < 35:
            continue
        fill = area / float(max(1, bw * bh))
        if bh >= 20 and bw >= 6 and (bh / float(bw)) >= 1.5 and area >= 120 and fill >= 0.35:
            bars.append((cx_box, cy_box, bw, bh, area, centroids[i][0]))
        elif 40 <= area <= 1500 and bw >= 5 and bh >= 5:
            dots.append((cx_box, cy_box, bw, bh, area, centroids[i][0]))

    # Primary: tall red bar with matching red dot directly underneath
    best_pair: Optional[Tuple[float, Box]] = None
    for bx, by, bw, bh, b_area, b_cx in bars:
        for dx, dy, dw, dh, d_area, d_cx in dots:
            if abs(d_cx - b_cx) > max(14.0, bw * 0.85):
                continue
            gap = dy - (by + bh)
            if -6 <= gap <= max(24, int(bh * 0.55)):
                if dw <= bw * 1.7 and dh <= bh * 0.65:
                    mx1 = min(bx, dx)
                    my1 = min(by, dy)
                    mx2 = max(bx + bw, dx + dw)
                    my2 = max(by + bh, dy + dh)
                    score = float(b_area + d_area)
                    if best_pair is None or score > best_pair[0]:
                        best_pair = (
                            score,
                            (int(x1 + mx1), int(y1 + my1), int(mx2 - mx1), int(my2 - my1)),
                        )

    if best_pair is not None:
        return best_pair[1]

    # Fallback: zoomed-out single merged tall red exclamation stroke near center
    roi_mid_x = (x2 - x1) * 0.5
    for bx, by, bw, bh, b_area, b_cx in bars:
        if (bh / float(bw)) >= 2.2 and b_area >= 220 and abs(b_cx - roi_mid_x) < (x2 - x1) * 0.32:
            return (int(x1 + bx), int(y1 + by), int(bw), int(bh))

    return None


def detect_e_prompt(
    frame: np.ndarray,
    roi_cfg: Dict[str, float],
    screen_size: Optional[Tuple[int, int]] = None,
) -> Optional[Box]:
    """Detect Roblox's '[E] Lake / Fish' ProximityPrompt card so the bot can retry E."""
    fh, fw = frame.shape[:2]
    sw, sh = screen_size if screen_size is not None else (fw, fh)

    if "prompt_x1" in roi_cfg:
        x1, y1, x2, y2 = _clip_roi((fh, fw), roi_cfg, "prompt")
    else:
        x1, y1, x2, y2 = _clip_roi((fh, fw), roi_cfg, "track")

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    # Keycap border is crisp pure white (high min channel, low color saturation)
    min_ch = roi.min(axis=2)
    max_ch = roi.max(axis=2)
    sat = max_ch.astype(np.int16) - min_ch.astype(np.int16)
    white_mask = ((min_ch >= 180) & (sat <= 35)).astype(np.uint8) * 255

    cnts, hier = cv2.findContours(white_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return None

    # Scale expected keycap size with screen height (35x38px at 1080p)
    min_k = max(18, int(sh * 0.020))
    max_k = max(48, int(sh * 0.065))

    best: Optional[Tuple[float, Box]] = None
    for i, c in enumerate(cnts):
        # Outer white rounded-square keycap ring must have an inner hole child
        child_idx = hier[0][i][2]
        if hier[0][i][3] != -1 or child_idx == -1:
            continue

        kx, ky, kw, kh = cv2.boundingRect(c)
        if not (min_k <= kw <= max_k and min_k <= kh <= max_k):
            continue
        aspect = kw / float(max(1, kh))
        if not (0.75 <= aspect <= 1.18):
            continue

        # Check inner hole is a sizable grey square inside the white border
        hx, hy, hw, hh = cv2.boundingRect(cnts[child_idx])
        if hw < kw * 0.55 or hh < kh * 0.55:
            continue

        # 1. Verify neutral mid-grey keycap interior + centered bright letter 'E'
        pad_x = max(2, int(hw * 0.18))
        pad_y = max(2, int(hh * 0.18))
        ix1 = hx + pad_x
        iy1 = hy + pad_y
        ix2 = hx + hw - pad_x
        iy2 = hy + hh - pad_y
        if ix2 <= ix1 + 3 or iy2 <= iy1 + 3:
            continue

        inner = roi[iy1:iy2, ix1:ix2]
        inner_min = inner.min(axis=2)
        inner_max = inner.max(axis=2)
        inner_sat = inner_max.astype(np.int16) - inner_min.astype(np.int16)
        inner_gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)

        # Must be neutral grey/white (not colorful scenery)
        if float((inner_sat <= 28).mean()) < 0.80:
            continue
        # Background of keycap interior is mid-grey (~75..125)
        bg_vals = inner_gray[inner_gray < 165]
        if bg_vals.size < 12:
            continue
        med_bg = float(np.median(bg_vals))
        if not (50.0 <= med_bg <= 145.0):
            continue
        # Bright letter 'E' inside center of keycap
        letter_ratio = float((inner_min >= 170).mean())
        if not (0.04 <= letter_ratio <= 0.48):
            continue

        # 2. Verify dark charcoal prompt card extending to the right of the [E] keycap
        rx1_c = kx + int(kw * 1.45)
        rx2_c = min(roi.shape[1], kx + int(kw * 3.45))
        ry1_c = max(0, ky - int(kh * 0.40))
        ry2_c = min(roi.shape[0], ky + int(kh * 1.40))
        if rx2_c - rx1_c < kw or ry2_c - ry1_c < kh:
            continue

        right_card = roi[ry1_c:ry2_c, rx1_c:rx2_c]
        rc_min = right_card.min(axis=2)
        rc_max = right_card.max(axis=2)
        rc_sat = rc_max.astype(np.int16) - rc_min.astype(np.int16)

        dark_card_ratio = float(((rc_max <= 62) & (rc_sat <= 24)).mean())
        if dark_card_ratio < 0.50:
            continue

        # 3. Verify crisp neutral white/grey prompt text ('Lake / Fish') on the dark card
        text_ratio = float(((rc_min >= 125) & (rc_sat <= 32)).mean())
        if not (0.015 <= text_ratio <= 0.35):
            continue

        score = dark_card_ratio * (kw * kh)
        card_x = max(0, x1 + kx - int(kw * 0.50))
        card_y = max(0, y1 + ky - int(kh * 0.65))
        card_w = min(fw - card_x, int(kw * 4.4))
        card_h = min(fh - card_y, int(kh * 2.35))
        if best is None or score > best[0]:
            best = (score, (int(card_x), int(card_y), int(card_w), int(card_h)))

    return best[1] if best is not None else None


def detect_open_present_button(
    frame: np.ndarray,
    roi_cfg: Dict[str, float],
    screen_size: Optional[Tuple[int, int]] = None,
) -> Optional[Box]:
    """Detect the bottom-center dark 'OPEN PRESENT' UI button above the RAMPAGE bar."""
    fh, fw = frame.shape[:2]
    sw, sh = screen_size if screen_size is not None else (fw, fh)

    if "present_x1" in roi_cfg:
        x1, y1, x2, y2 = _clip_roi((fh, fw), roi_cfg, "present")
    else:
        x1 = int(fw * 0.32)
        x2 = int(fw * 0.68)
        y1 = int(fh * 0.72)
        y2 = int(fh * 0.89)

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    min_ch = roi.min(axis=2)
    max_ch = roi.max(axis=2)
    sat = max_ch.astype(np.int16) - min_ch.astype(np.int16)

    # Solid flat neutral dark-charcoal button background (BGR ~ [57, 52, 53])
    dark_btn = ((gray >= 32) & (gray <= 88) & (sat <= 20)).astype(np.uint8) * 255
    # Close tiny horizontal text cutouts inside the solid rectangle
    dark_btn = cv2.morphologyEx(dark_btn, cv2.MORPH_CLOSE, np.ones((7, 11), np.uint8))

    cnts, _ = cv2.findContours(dark_btn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_w = max(110, int(sw * 0.10))
    max_w = max(240, int(sw * 0.24))
    min_h = max(26, int(sh * 0.032))
    max_h = max(65, int(sh * 0.085))

    best: Optional[Tuple[float, Box]] = None
    roi_mid_x = (x2 - x1) * 0.5
    for c in cnts:
        bx, by, bw, bh = cv2.boundingRect(c)
        if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
            continue
        aspect = bw / float(max(1, bh))
        if not (3.2 <= aspect <= 7.2):
            continue

        # Must be horizontally centered above the RAMPAGE bar
        bcx = bx + bw * 0.5
        if abs(bcx - roi_mid_x) > (x2 - x1) * 0.22:
            continue

        patch = roi[by : by + bh, bx : bx + bw]
        pg = gray[by : by + bh, bx : bx + bw]
        psat = sat[by : by + bh, bx : bx + bw]
        pmin = min_ch[by : by + bh, bx : bx + bw]

        dark_mask = (pg >= 32) & (pg <= 88) & (psat <= 20)
        dark_ratio = float(dark_mask.mean())
        if dark_ratio < 0.72:
            continue

        # Solid UI button background has very low gray variance (std < 11)
        dark_std = float(pg[dark_mask].std())
        if dark_std > 12.0:
            continue

        # Crisp centered white uppercase text ('OPEN PRESENT')
        text_mask = (pmin >= 185) & (psat <= 28)
        text_ratio = float(text_mask.mean())
        if not (0.03 <= text_ratio <= 0.22):
            continue

        # Verify text is concentrated in the center band, not touching outer edges
        edge_text = float(text_mask[: max(2, bh // 6), :].mean() + text_mask[-max(2, bh // 6) :, :].mean())
        if edge_text > 0.04:
            continue

        score = dark_ratio * (bw * bh) / (1.0 + dark_std)
        if best is None or score > best[0]:
            best = (score, (int(x1 + bx), int(y1 + by), int(bw), int(bh)))

    return best[1] if best is not None else None


def detect_lake_direction(
    horizon_frame: np.ndarray,
) -> Tuple[str, Tuple[float, float, float]]:
    """Detect where the lake water is relative to the player's camera orientation.

    Expects a wide viewport strip covering roughly x=[0.05..0.95], y=[0.30..0.60]
    (or a full screen frame). Returns (direction, (left_ratio, front_ratio, right_ratio))
    where direction is one of 'FRONT', 'LEFT', 'RIGHT', or 'BACK'.
    """
    h, w = horizon_frame.shape[:2]
    b = horizon_frame[:, :, 0].astype(np.int16)
    g = horizon_frame[:, :, 1].astype(np.int16)
    r = horizon_frame[:, :, 2].astype(np.int16)

    # Cool icy blue-grey lake water (works in snowy daytime and dark rainy night;
    # excludes bright neutral snow and dark rocks/trees)
    water = (
        (b >= 75)
        & (b <= 215)
        & ((b - r) >= 14)
        & ((b - g) >= 2)
        & ((g - r) >= 6)
    )

    # Support both full-frame input and pre-cropped horizon strip
    if h >= w * 0.45:
        y1_side, y2_side = int(h * 0.32), int(h * 0.60)
        y1_front, y2_front = int(h * 0.30), int(h * 0.54)
        x1_l, x2_l = int(w * 0.05), int(w * 0.34)
        x1_f, x2_f = int(w * 0.32), int(w * 0.68)
        x1_r, x2_r = int(w * 0.66), int(w * 0.95)
    else:
        y1_side, y2_side = 0, h
        y1_front, y2_front = 0, max(1, int(h * 0.82))
        x1_l, x2_l = 0, int(w * 0.32)
        x1_f, x2_f = int(w * 0.30), int(w * 0.70)
        x1_r, x2_r = int(w * 0.68), w

    fl = float(water[y1_side:y2_side, x1_l:x2_l].mean()) if x2_l > x1_l else 0.0
    ff = float(water[y1_front:y2_front, x1_f:x2_f].mean()) if x2_f > x1_f else 0.0
    fr = float(water[y1_side:y2_side, x1_r:x2_r].mean()) if x2_r > x1_r else 0.0

    if ff >= 0.55 and abs(fl - fr) <= 0.25:
        direction = "FRONT"
    elif fl >= 0.40 and fl > fr + 0.18 and fl > ff + 0.10:
        direction = "LEFT"
    elif fr >= 0.40 and fr > fl + 0.18 and fr > ff + 0.10:
        direction = "RIGHT"
    elif max(fl, ff, fr) < 0.22:
        direction = "BACK"
    else:
        direction = "FRONT" if ff >= max(fl, fr) else ("LEFT" if fl >= fr else "RIGHT")

    return direction, (fl, ff, fr)


def direction_to_keys(direction: str) -> Tuple[str, str, str, str]:
    """Map detected lake direction to (forward, back, left, right) WASD keys."""
    mapping = {
        "FRONT": ("w", "s", "a", "d"),
        "LEFT": ("a", "d", "s", "w"),
        "RIGHT": ("d", "a", "w", "s"),
        "BACK": ("s", "w", "d", "a"),
    }
    return mapping.get(direction, ("w", "s", "a", "d"))


def _validate_track_interior(
    frame: np.ndarray,
    ix: int,
    iy: int,
    iw: int,
    ih: int,
    screen_size: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[float, Box]]:
    """Validate candidate dark interior box enclosed by white/cream track borders."""
    fh, fw = frame.shape[:2]
    sw, sh = screen_size if screen_size is not None else (fw, fh)
    if iw < 14 or iw > int(sw * 0.09):
        return None
    if ih < int(sh * 0.08) or ih > int(sh * 0.60):
        return None
    aspect = ih / float(iw)
    if aspect < 3.4 or aspect > 11.0:
        return None

    # Check bright white/cream walls immediately outside left & right edges of interior.
    # Left wall threshold is slightly lower (0.52) because the reel hub/crank overlaps it.
    wall = max(3, min(7, int(iw * 0.18)))
    lx1 = max(0, ix - wall)
    lx2 = min(fw, ix + 3)
    rx1 = max(0, ix + iw - 3)
    rx2 = min(fw, ix + iw + wall)
    if lx2 <= lx1 or rx2 <= rx1:
        return None

    left_gray = cv2.cvtColor(frame[iy : iy + ih, lx1:lx2], cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(frame[iy : iy + ih, rx1:rx2], cv2.COLOR_BGR2GRAY)
    left_bright = (left_gray.max(axis=1) >= 145).mean()
    right_bright = (right_gray.max(axis=1) >= 145).mean()
    if left_bright < 0.52 or right_bright < 0.68:
        return None

    # Slight inset so anti-aliased white border pixels stay out of analysis
    pad = max(2, min(4, int(round(iw * 0.06))))
    cx, cy, cw, ch = ix + pad, iy + pad, iw - 2 * pad, ih - 2 * pad
    if cw < 10 or ch < 65:
        return None

    # Auto-trim any white border / bright snow bleed from all 4 sides of interior
    # (prevents vertical closing from swallowing the top/bottom white border near snowmen!)
    raw_in = frame[cy : cy + ch, cx : cx + cw]
    raw_min = raw_in.min(axis=2)
    raw_max = raw_in.max(axis=2)
    raw_sat = raw_max.astype(np.int16) - raw_min.astype(np.int16)
    is_white_bleed = (raw_min >= 120) & (raw_sat <= 40)

    mid_x1, mid_x2 = cw // 4, max(cw // 4 + 2, (3 * cw) // 4)
    row_white = is_white_bleed[:, mid_x1:mid_x2].mean(axis=1) >= 0.60
    max_trim_y = int(ch * 0.18)
    trim_top = 0
    while trim_top < max_trim_y and row_white[trim_top]:
        trim_top += 1
    if trim_top > 0:
        trim_top = min(max_trim_y, trim_top + 1)  # skip 1px anti-aliased transition row

    trim_bot = 0
    while trim_bot < max_trim_y and row_white[ch - 1 - trim_bot]:
        trim_bot += 1
    if trim_bot > 0:
        trim_bot = min(max_trim_y, trim_bot + 1)

    mid_y1, mid_y2 = ch // 5, max(ch // 5 + 2, (4 * ch) // 5)
    col_white = is_white_bleed[mid_y1:mid_y2, :].mean(axis=0) >= 0.60
    max_trim_x = int(cw * 0.22)
    trim_left = 0
    while trim_left < max_trim_x and col_white[trim_left]:
        trim_left += 1
    if trim_left > 0:
        trim_left = min(max_trim_x, trim_left + 1)

    trim_right = 0
    while trim_right < max_trim_x and col_white[cw - 1 - trim_right]:
        trim_right += 1
    if trim_right > 0:
        trim_right = min(max_trim_x, trim_right + 1)

    cx += trim_left
    cy += trim_top
    cw -= trim_left + trim_right
    ch -= trim_top + trim_bot
    if cw < 10 or ch < 65:
        return None

    interior = frame[cy : cy + ch, cx : cx + cw]
    ib = interior[:, :, 0].astype(np.int16)
    ig = interior[:, :, 1].astype(np.int16)
    ir = interior[:, :, 2].astype(np.int16)
    max_ch = np.maximum(np.maximum(ib, ig), ir)

    dark_ratio = (max_ch <= 80).mean()
    # Allow both teal catch bar and reddish/orange/yellow warning states inside track
    teal_ratio = ((ig >= 72) & (ib >= 72) & ((ig - ir) >= 8)).mean()
    warm_ratio = ((ir >= 95) & ((ir - ib) >= 15)).mean()
    valid_ratio = min(1.0, dark_ratio + teal_ratio + warm_ratio)
    if dark_ratio < 0.20 or valid_ratio < 0.58:
        return None

    # Darkest 40% of interior must genuinely be dark charcoal/navy
    p40 = float(np.percentile(max_ch, 40))
    if p40 > 68.0:
        return None

    # Score prefers larger, higher-valid-ratio tracks closer to center
    center_x = cx + cw * 0.5
    center_dist = abs(center_x - fw * 0.5) / float(fw)
    score = (cw * ch) * valid_ratio * (1.0 - 0.5 * center_dist)
    return score, (int(cx), int(cy), int(cw), int(ch))


def detect_fishing_track(
    frame: np.ndarray,
    roi_cfg: Dict[str, float],
    prev_box: Optional[Box] = None,
    screen_size: Optional[Tuple[int, int]] = None,
) -> Optional[Box]:
    """Find the interior (x, y, w, h) of the local player's fishing minigame track."""
    fh, fw = frame.shape[:2]
    sw, sh = screen_size if screen_size is not None else (fw, fh)

    # Search tighter window around previous track first for speed & lock stability
    search_windows = []
    if prev_box is not None:
        px, py, pw, ph = prev_box
        pad_x = max(90, pw * 3)
        pad_y = max(80, int(ph * 0.40))
        sx1 = max(0, px - pad_x)
        sy1 = max(0, py - pad_y)
        sx2 = min(fw, px + pw + pad_x)
        sy2 = min(fh, py + ph + pad_y)
        search_windows.append((sx1, sy1, sx2, sy2))

    search_windows.append(_clip_roi((fh, fw), roi_cfg, "track"))

    close_border_kernel = np.ones((5, 3), np.uint8)
    vert_bridge_kernel = np.ones((17, 1), np.uint8)

    for sx1, sy1, sx2, sy2 in search_windows:
        roi = frame[sy1:sy2, sx1:sx2]
        if roi.size == 0:
            continue

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        bright = (gray >= 145).astype(np.uint8) * 255
        bright_closed = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, close_border_kernel)

        candidates = []
        # Method A: inner holes enclosed by the bright white border (immune to exterior white clutter)
        cnts, hier = cv2.findContours(bright_closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is not None:
            for i, c in enumerate(cnts):
                if hier[0][i][3] != -1:
                    bx, by, bw, bh = cv2.boundingRect(c)
                    candidates.append((sx1 + bx, sy1 + by, bw, bh))

        # Method B: direct dark-navy + catch-bar vertical column extraction
        # Works even if spinning crank handle breaks a wide gap in the left white border!
        rb = roi[:, :, 0].astype(np.int16)
        rg = roi[:, :, 1].astype(np.int16)
        rr = roi[:, :, 2].astype(np.int16)
        max_ch = np.maximum(np.maximum(rb, rg), rr)
        dark_navy = (max_ch <= 72) & (rb >= rr - 6)
        teal_bar = (rg >= 72) & (rb >= 72) & ((rg - rr) >= 8)
        interior_mask = ((dark_navy | teal_bar) & (gray < 145)).astype(np.uint8) * 255
        # Bridge crank handle horizontally cut inside track without leaking sideways
        interior_mask = cv2.morphologyEx(interior_mask, cv2.MORPH_CLOSE, vert_bridge_kernel)
        cnts_m, _ = cv2.findContours(interior_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts_m:
            bx, by, bw, bh = cv2.boundingRect(c)
            if bh >= int(sh * 0.08) and 14 <= bw <= int(sw * 0.09):
                candidates.append((sx1 + bx, sy1 + by, bw, bh))

        best: Optional[Tuple[float, Box]] = None
        for cx, cy, cw, ch in candidates:
            res = _validate_track_interior(frame, cx, cy, cw, ch, screen_size=(sw, sh))
            if res is None:
                continue
            score, interior_box = res
            if prev_box is not None:
                dist = abs(interior_box[0] - prev_box[0]) + abs(interior_box[1] - prev_box[1])
                score /= 1.0 + dist / 120.0
            if best is None or score > best[0]:
                best = (score, interior_box)

        if best is not None:
            return best[1]

    return None


def _longest_true_run(mask_1d: np.ndarray, max_gap: int = 3) -> Optional[Tuple[int, int]]:
    """Fill tiny gaps in a 1D boolean array and return (start, end) of longest True run."""
    m = mask_1d.copy()
    n = len(m)
    # Bridge small False gaps between True segments
    idx = np.where(m)[0]
    if len(idx) == 0:
        return None
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < (b - a) <= max_gap + 1:
            m[a : b + 1] = True

    best_start = -1
    best_end = -1
    cur_start = -1
    for i in range(n):
        if m[i]:
            if cur_start < 0:
                cur_start = i
        else:
            if cur_start >= 0:
                if (i - 1 - cur_start) > (best_end - best_start):
                    best_start, best_end = cur_start, i - 1
                cur_start = -1
    if cur_start >= 0 and (n - 1 - cur_start) > (best_end - best_start):
        best_start, best_end = cur_start, n - 1

    if best_start < 0:
        return None
    return best_start, best_end


def is_track_patch_valid(
    patch: np.ndarray, ox: int, oy: int, tw: int, th: int
) -> bool:
    """Ultra-fast (<0.08ms) check that the locked track is still physically on screen."""
    ph, pw = patch.shape[:2]
    if oy < 0 or ox < 0 or (oy + th) > ph or (ox + tw) > pw:
        return False

    # 1. Right white border wall immediately outside interior must still be bright
    rx1 = max(0, ox + tw - 2)
    rx2 = min(pw, ox + tw + max(4, int(tw * 0.20)))
    if rx2 <= rx1:
        return False
    right_gray = cv2.cvtColor(patch[oy : oy + th, rx1:rx2], cv2.COLOR_BGR2GRAY)
    if float((right_gray.max(axis=1) >= 145).mean()) < 0.65:
        return False

    # 2. Track interior must still contain dark navy/charcoal background (>= 18%)
    interior = patch[oy : oy + th, ox : ox + tw]
    max_ch = interior.max(axis=2)
    if float((max_ch <= 82).mean()) < 0.18:
        return False
    if float(np.percentile(max_ch, 35)) > 72.0:
        return False

    return True


def analyze_track(
    frame: np.ndarray,
    track_box: Box,
    prev_fish_y: Optional[float] = None,
) -> TrackAnalysis:
    """Vectorized (<0.7ms) detector for catch bar (color-invariant) and fish icon."""
    ix, iy, iw, ih = track_box
    track = frame[iy : iy + ih, ix : ix + iw]
    track_f = track.astype(np.float32)

    # Sanity check: a genuine fishing track interior always has dark navy background
    max_ch_all = track.max(axis=2)
    if float((max_ch_all <= 82).mean()) < 0.15:
        return TrackAnalysis(
            bar_top=None,
            bar_bottom=None,
            bar_center=None,
            bar_height=0,
            fish_y=None,
            fish_in_bar=False,
            fish_score=0.0,
            track_h=ih,
        )

    # 1. Detect catch bar via rightmost inner border strip (immune to fish & crank,
    #    and color-invariant: detects teal, green, red/orange warning, or white glow!)
    rx1 = max(0, int(iw * 0.80))
    rx2 = min(iw, max(rx1 + 2, int(iw * 0.95)))
    row_max_right = track[:, rx1:rx2].max(axis=(1, 2))
    bar_rows = row_max_right >= 82

    run = _longest_true_run(bar_rows, max_gap=4)
    min_bar_h = max(10, int(ih * 0.08))
    max_bar_h = int(ih * 0.72)  # Reject bright snow/water filling the whole box
    if run is not None and min_bar_h <= (run[1] - run[0] + 1) <= max_bar_h:
        bar_top, bar_bottom = run
        bar_height = bar_bottom - bar_top + 1
        bar_center: Optional[float] = (bar_top + bar_bottom) * 0.5
    else:
        bar_top, bar_bottom, bar_height, bar_center = None, None, 0, None

    # 2. Sample clean dark_bg and build a 2D separable background model for the catch bar:
    #    - Inside [0.25..0.78], the catch bar interior is free of left/right bright borders.
    #    - Taking the vertical median DOWN each column across the catch bar rows automatically
    #      captures any horizontal bevel/shading (immune to a ~12px fish in a ~60px bar).
    #    - Adding the clean vertical linear brightness trend cancels top-to-bottom shading too!
    ref_x1 = max(2, int(iw * 0.28))
    ref_x2 = min(iw - 2, max(ref_x1 + 3, int(iw * 0.76)))

    dark_mask_rows = np.ones(ih, dtype=bool)
    if bar_top is not None and bar_bottom is not None:
        dark_mask_rows[max(0, bar_top - 4) : min(ih, bar_bottom + 5)] = False
    dark_samples = track[dark_mask_rows, ref_x1:ref_x2].reshape(-1, 3)
    if len(dark_samples) >= 20:
        dark_bg = np.median(dark_samples, axis=0).astype(np.float32)
    else:
        dark_bg = np.array([40.0, 30.0, 22.0], dtype=np.float32)

    # 3. Vectorized row-by-row background-subtracted anomaly score to locate ANY fish color
    #    (rainbow, yellow, pink, green+red, dark green, cyan, etc.) both outside & inside bar.
    crank_y1 = int(ih * 0.74)
    crank_y2 = int(ih * 0.96)
    full_x1 = max(2, int(iw * 0.25))
    safe_x1 = max(full_x1, int(iw * 0.56))
    scan_x2 = min(iw - 2, max(safe_x1 + 3, int(iw * 0.78)))

    # Distinguish the REAL white/gold spinning crank arm entering into the track
    # from the crank hub kissing x=0..2 or the teal catch-bar border (R <= 149):
    cx1 = max(2, int(iw * 0.08))
    cx2 = min(iw - 2, max(cx1 + 2, int(iw * 0.24)))
    left_patch = track_f[:, cx1:cx2, :]
    left_r = left_patch[:, :, 2]
    left_g = left_patch[:, :, 1]
    crank_row_hits = ((left_r >= 175.0) & (left_g >= 165.0)).any(axis=1)
    crank_row_hits[:crank_y1] = False
    crank_row_hits[min(ih, crank_y2 + 1) :] = False
    crank_hit_idx = np.where(crank_row_hits)[0]

    row_scores = np.zeros(ih, dtype=np.float32)
    row_thresh = np.full(ih, 32.0, dtype=np.float32)

    scan_patch = track_f[:, full_x1:scan_x2]  # (ih, W_scan, 3)
    w_scan = scan_patch.shape[1]
    if w_scan > 0:
        in_bar_mask = np.zeros(ih, dtype=bool)
        seam_rows = np.zeros(ih, dtype=bool)
        if bar_top is not None and bar_bottom is not None:
            in_bar_mask[min(ih, bar_top + 2) : max(0, bar_bottom - 1)] = True
            seam_rows[max(0, bar_top - 1) : min(ih, bar_top + 2)] = True
            seam_rows[max(0, bar_bottom - 1) : min(ih, bar_bottom + 2)] = True

        # Build full (ih, W_scan, 3) reference tensor:
        # - Outside bar: dark_bg
        # - Inside bar: 2D separable (column median + vertical linear trend)
        ref_2d = np.broadcast_to(dark_bg[None, None, :], (ih, w_scan, 3)).copy()
        if bar_top is not None and bar_bottom is not None and bar_height >= 10:
            inner_y1 = min(ih - 1, bar_top + 2)
            inner_y2 = max(inner_y1 + 1, bar_bottom - 1)
            bar_slice = scan_patch[inner_y1:inner_y2]  # (n_bar, W_scan, 3)
            col_bg = np.median(bar_slice, axis=0).astype(np.float32)  # (W_scan, 3)

            # Estimate subtle top-to-bottom brightness delta without fish contamination
            n_bar = bar_slice.shape[0]
            if n_bar >= 8:
                row_deltas = np.median(bar_slice - col_bg[None, :, :], axis=1)  # (n_bar, 3)
                q = max(2, n_bar // 4)
                top_d = np.median(row_deltas[:q], axis=0)
                bot_d = np.median(row_deltas[-q:], axis=0)
                y_top_c = inner_y1 + (q - 1) * 0.5
                y_bot_c = inner_y2 - 1 - (q - 1) * 0.5
                t = np.clip(
                    (np.arange(ih, dtype=np.float32) - y_top_c)
                    / max(1.0, float(y_bot_c - y_top_c)),
                    0.0,
                    1.0,
                )
                vert_d = top_d[None, :] * (1.0 - t[:, None]) + bot_d[None, :] * t[:, None]
                bar_2d = col_bg[None, :, :] + vert_d[:, None, :]
            else:
                bar_2d = np.broadcast_to(col_bg[None, :, :], (ih, w_scan, 3))

            ref_2d[in_bar_mask] = bar_2d[in_bar_mask]

        # On exact 2px catch-bar border seams, compare against each seam row's median
        # across the scan width (empty border pixels match the border -> ~0, fish -> huge!)
        if seam_rows.any():
            seam_med = np.median(scan_patch[seam_rows], axis=1).astype(np.float32)  # (n_seam, 3)
            ref_2d[seam_rows] = seam_med[:, None, :]

        dists = np.linalg.norm(scan_patch - ref_2d, axis=2)  # (ih, W_scan)

        # Mask ONLY the narrow vertical band around actual intruding crank rows
        if crank_hit_idx.size > 0 and safe_x1 > full_x1:
            mask_cols = min(w_scan, safe_x1 - full_x1)
            c_pad = max(10, int(ih * 0.055))
            c_top = max(crank_y1, int(crank_hit_idx.min()) - c_pad)
            c_bot = min(ih, int(crank_hit_idx.max()) + c_pad + 1)
            dists[c_top:c_bot, :mask_cols] = 0.0

        # Mean of top-3 strongest pixels per row in one vectorized C call
        k = min(3, w_scan)
        if k == w_scan:
            scores = dists.mean(axis=1)
        else:
            scores = np.partition(dists, w_scan - k, axis=1)[:, -k:].mean(axis=1)

        # Ignore only 1px top/bottom track frame edge anti-aliasing
        scores[0] = 0.0
        scores[ih - 1] = 0.0
        row_scores = scores.astype(np.float32)
        row_thresh = np.where(in_bar_mask | seam_rows, 26.0, 32.0).astype(np.float32)

    # Group contiguous candidate blobs above threshold
    active = row_scores > row_thresh
    # Bridge small gaps (e.g., thin tail/fin or seam crossing)
    idx = np.where(active)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < (b - a) <= 5:
            active[a : b + 1] = True

    blobs = []
    start = -1
    for r in range(ih):
        if active[r]:
            if start < 0:
                start = r
        else:
            if start >= 0:
                end = r - 1
                blob_h = end - start + 1
                peak = float(row_scores[start : end + 1].max())
                # Accept standard >=3px blobs, or sharp 2px blobs for tiny/distant fish
                if blob_h >= 3 or (blob_h == 2 and peak >= 45.0):
                    weights = np.maximum(0.0, row_scores[start : end + 1] - row_thresh[start : end + 1] * 0.5)
                    total_w = float(weights.sum())
                    if total_w > 0:
                        ys = np.arange(start, end + 1, dtype=np.float32)
                        cy = float((ys * weights).sum() / total_w)
                        blobs.append((total_w, peak, cy, start, end))
                start = -1
    if start >= 0:
        end = ih - 1
        blob_h = end - start + 1
        peak = float(row_scores[start : end + 1].max())
        if blob_h >= 3 or (blob_h == 2 and peak >= 45.0):
            weights = np.maximum(0.0, row_scores[start : end + 1] - row_thresh[start : end + 1] * 0.5)
            total_w = float(weights.sum())
            if total_w > 0:
                ys = np.arange(start, end + 1, dtype=np.float32)
                cy = float((ys * weights).sum() / total_w)
                blobs.append((total_w, peak, cy, start, end))

    fish_y: Optional[float] = None
    fish_score = 0.0
    fish_in_bar = False
    if blobs:
        best_blob = None
        best_rank = -1.0
        for total_w, peak, cy, b_start, b_end in blobs:
            rank = total_w
            if prev_fish_y is not None:
                dist_y = abs(cy - prev_fish_y)
                rank *= 1.0 / (1.0 + dist_y / max(25.0, ih * 0.25))
            if rank > best_rank:
                best_rank = rank
                best_blob = (total_w, peak, cy, b_start, b_end)

        if best_blob is not None:
            fish_y = best_blob[2]
            fish_score = best_blob[1]
            if bar_top is not None and bar_bottom is not None:
                fish_in_bar = bar_top <= fish_y <= bar_bottom

    return TrackAnalysis(
        bar_top=bar_top,
        bar_bottom=bar_bottom,
        bar_center=bar_center,
        bar_height=bar_height,
        fish_y=fish_y,
        fish_in_bar=fish_in_bar,
        fish_score=fish_score,
        track_h=ih,
    )


def draw_debug_overlay(
    frame: np.ndarray,
    state_name: str,
    roi_cfg: Dict[str, float],
    bang_box: Optional[Box] = None,
    track_box: Optional[Box] = None,
    analysis: Optional[TrackAnalysis] = None,
    prompt_box: Optional[Box] = None,
    present_box: Optional[Box] = None,
    lake_dir: str = "FRONT",
    holding_mouse: bool = False,
    fps: float = 0.0,
) -> np.ndarray:
    """Draw compact diagnostic visualization for calibration and live tuning."""
    vis = frame.copy()
    fh, fw = vis.shape[:2]

    # Draw ROI guides subtly
    bx1, by1, bx2, by2 = _clip_roi((fh, fw), roi_cfg, "bite")
    tx1, ty1, tx2, ty2 = _clip_roi((fh, fw), roi_cfg, "track")
    cv2.rectangle(vis, (bx1, by1), (bx2, by2), (80, 80, 180), 1)
    cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), (180, 120, 60), 1)

    if prompt_box is not None:
        px, py, pw, ph = prompt_box
        cv2.rectangle(vis, (px, py), (px + pw, py + ph), (255, 140, 0), 2)
        cv2.putText(
            vis, "[E] PROMPT", (px, max(20, py - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 40), 2
        )

    if present_box is not None:
        gx, gy, gw, gh = present_box
        cv2.rectangle(vis, (gx, gy), (gx + gw, gy + gh), (0, 215, 255), 3)
        cv2.putText(
            vis, "OPEN PRESENT", (gx, max(20, gy - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 215, 255), 2
        )

    if bang_box is not None:
        x, y, w, h = bang_box
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 3)
        cv2.putText(vis, "BITE !", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    if track_box is not None:
        ix, iy, iw, ih = track_box
        cv2.rectangle(vis, (ix, iy), (ix + iw, iy + ih), (255, 255, 0), 2)
        if analysis is not None:
            if analysis.bar_top is not None and analysis.bar_bottom is not None:
                cv2.rectangle(
                    vis,
                    (ix + 1, iy + analysis.bar_top),
                    (ix + iw - 1, iy + analysis.bar_bottom),
                    (0, 255, 120),
                    2,
                )
            if analysis.bar_center is not None:
                by = int(round(iy + analysis.bar_center))
                cv2.line(vis, (ix - 12, by), (ix + iw + 12, by), (0, 255, 120), 2)
            if analysis.fish_y is not None:
                fy = int(round(iy + analysis.fish_y))
                cv2.circle(vis, (ix + iw // 2, fy), 6, (0, 220, 255), -1)
                cv2.line(vis, (ix - 16, fy), (ix + iw + 16, fy), (0, 220, 255), 2)

    # HUD banner (2 lines with full live telemetry)
    fwd_key = direction_to_keys(lake_dir)[0].upper()
    hud1 = f"State: {state_name} | LMB: {'HOLD' if holding_mouse else 'UP'} | Dir: {lake_dir}({fwd_key}) | FPS: {fps:.0f}"
    if track_box is not None and analysis is not None:
        b_str = f"{analysis.bar_center_norm:.2f}" if analysis.bar_center_norm is not None else "NONE"
        f_str = f"{analysis.fish_y_norm:.2f}" if analysis.fish_y_norm is not None else "NONE"
        zone = "IN" if analysis.fish_in_bar else "OUT"
        hud2 = f"Track: {track_box[2]}x{track_box[3]} | Bar: {b_str} | Fish: {f_str} ({zone}, s={analysis.fish_score:.0f})"
    elif present_box is not None:
        hud2 = "Present: [OPEN PRESENT] button detected -> auto-click!"
    elif prompt_box is not None:
        hud2 = "Prompt: [E] Lake / Fish detected | Press F6 to start"
    else:
        hud2 = "Track: NONE | Press F9 to save debug snapshot"

    cv2.rectangle(vis, (10, 10), (min(fw - 10, 680), 76), (20, 20, 20), -1)
    cv2.putText(vis, hud1, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)
    cv2.putText(vis, hud2, (20, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 240, 200), 1)
    return vis
