"""Offline vision verification CLI for screenshots or F9 debug snapshots.

Usage:
    python test_offline.py path/to/screenshot1.jpg path/to/screenshot2.png
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import cv2

from bot import load_config
from vision import (
    analyze_track,
    detect_bite_exclamation,
    detect_e_prompt,
    detect_fishing_track,
    detect_lake_direction,
    detect_open_present_button,
    draw_debug_overlay,
)
from win_io import INPUT


def main(argv: list[str]) -> int:
    print(f"ctypes.sizeof(INPUT) = {ctypes.sizeof(INPUT)} bytes (expected 40 on x64)")
    assert ctypes.sizeof(INPUT) in (28, 40), "Unexpected INPUT struct size"

    if not argv:
        print("Usage: python test_offline.py <image1> [image2 ...]")
        return 0

    cfg = load_config()
    roi_cfg = cfg["roi"]
    out_dir = Path(__file__).parent / "debug_out"
    out_dir.mkdir(exist_ok=True)

    for raw_path in argv:
        p = Path(raw_path)
        frame = cv2.imread(str(p))
        if frame is None:
            print(f"[SKIP] Cannot load image: {p}")
            continue

        bang = detect_bite_exclamation(frame, roi_cfg)
        prompt = detect_e_prompt(frame, roi_cfg)
        present = detect_open_present_button(frame, roi_cfg)
        track = detect_fishing_track(frame, roi_cfg)
        lake_dir, ratios = detect_lake_direction(frame)
        analysis = analyze_track(frame, track) if track is not None else None

        print(f"\n=== {p.name} ({frame.shape[1]}x{frame.shape[0]}) ===")
        print(f"  bite_box   : {bang}")
        print(f"  prompt_box : {prompt}")
        print(f"  present_box: {present}")
        print(f"  track_box  : {track}")
        print(f"  lake_dir   : {lake_dir} (L={ratios[0]:.2f}, F={ratios[1]:.2f}, R={ratios[2]:.2f})")
        if analysis is not None:
            print(
                f"  bar        : top={analysis.bar_top}, bottom={analysis.bar_bottom}, "
                f"center={analysis.bar_center} (norm={analysis.bar_center_norm})"
            )
            print(
                f"  fish       : y={analysis.fish_y} (norm={analysis.fish_y_norm}), "
                f"in_bar={analysis.fish_in_bar}, score={analysis.fish_score:.1f}"
            )

        vis = draw_debug_overlay(
            frame,
            p.stem,
            roi_cfg,
            bang_box=bang,
            track_box=track,
            analysis=analysis,
            prompt_box=prompt,
            present_box=present,
            lake_dir=lake_dir,
            holding_mouse=(
                analysis is not None
                and analysis.bar_center is not None
                and analysis.fish_y is not None
                and analysis.fish_y < analysis.bar_center
            ),
            fps=60.0,
        )
        out_path = out_dir / f"{p.stem}_debug.png"
        cv2.imwrite(str(out_path), vis)
        print(f"  saved     : {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
