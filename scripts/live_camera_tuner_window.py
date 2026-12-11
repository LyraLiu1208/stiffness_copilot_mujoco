#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


def _read_exact(stream, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return b""
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass
class _TrackbarState:
    dx_mm: int = 200
    dy_mm: int = 200
    dz_mm: int = 200
    yaw_deg10: int = 450
    pitch_deg10: int = 450
    roll_deg10: int = 450
    fovy_deg10: int = 550
    debug_overlay: int = 0


def _build_state(window_name: str) -> _TrackbarState:
    def _get(name: str, default: int) -> int:
        value = cv2.getTrackbarPos(name, window_name)
        return int(value) if value >= 0 else int(default)

    return _TrackbarState(
        dx_mm=_get("dx_mm", 200),
        dy_mm=_get("dy_mm", 200),
        dz_mm=_get("dz_mm", 200),
        yaw_deg10=_get("yaw_deg10", 450),
        pitch_deg10=_get("pitch_deg10", 450),
        roll_deg10=_get("roll_deg10", 450),
        fovy_deg10=_get("fovy_deg10", 550),
        debug_overlay=_get("debug_overlay", 0),
    )


def _emit_state(window_name: str, *, force: bool = False, last_state: _TrackbarState | None = None) -> _TrackbarState:
    state = _build_state(window_name)
    if force or state != last_state:
        payload = {
            "type": "state",
            "dx_mm": state.dx_mm,
            "dy_mm": state.dy_mm,
            "dz_mm": state.dz_mm,
            "yaw_deg": (state.yaw_deg10 - 450) / 10.0,
            "pitch_deg": (state.pitch_deg10 - 450) / 10.0,
            "roll_deg": (state.roll_deg10 - 450) / 10.0,
            "fovy_deg": state.fovy_deg10 / 10.0,
            "debug_overlay": bool(state.debug_overlay),
        }
        print(json.dumps(_json_ready(payload), sort_keys=True), flush=True)
    return state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenCV helper for live camera pose tuning.")
    parser.add_argument("--title", type=str, default="eye_in_hand_rgb")
    parser.add_argument("--controls-title", type=str, default="camera_pose_controls")
    parser.add_argument("--initial-fovy-deg", type=float, default=55.0)
    parser.add_argument("--control-window-x", type=int, default=20)
    parser.add_argument("--control-window-y", type=int, default=40)
    parser.add_argument("--image-window-x", type=int, default=520)
    parser.add_argument("--image-window-y", type=int, default=40)
    args = parser.parse_args(argv)

    try:
        cv2.namedWindow(args.title, cv2.WINDOW_NORMAL)
        cv2.namedWindow(args.controls_title, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_EXPANDED)
    except Exception as exc:
        print(f"failed to create OpenCV windows: {exc}", file=sys.stderr, flush=True)
        return 1

    cv2.moveWindow(args.controls_title, args.control_window_x, args.control_window_y)
    cv2.moveWindow(args.title, args.image_window_x, args.image_window_y)
    cv2.resizeWindow(args.controls_title, 360, 560)
    cv2.resizeWindow(args.title, 320, 320)

    try:
        cv2.createTrackbar("dx_mm", args.controls_title, 200, 400, lambda _value: None)
        cv2.createTrackbar("dy_mm", args.controls_title, 200, 400, lambda _value: None)
        cv2.createTrackbar("dz_mm", args.controls_title, 200, 400, lambda _value: None)
        cv2.createTrackbar("yaw_deg10", args.controls_title, 450, 900, lambda _value: None)
        cv2.createTrackbar("pitch_deg10", args.controls_title, 450, 900, lambda _value: None)
        cv2.createTrackbar("roll_deg10", args.controls_title, 450, 900, lambda _value: None)
        cv2.createTrackbar("fovy_deg10", args.controls_title, int(round(args.initial_fovy_deg * 10.0)), 1200, lambda _value: None)
        cv2.createTrackbar("debug_overlay", args.controls_title, 0, 1, lambda _value: None)
    except Exception as exc:
        print(f"failed to create OpenCV trackbars: {exc}", file=sys.stderr, flush=True)
        return 1

    def _set_default_controls() -> None:
        defaults = {
            "dx_mm": 200,
            "dy_mm": 200,
            "dz_mm": 200,
            "yaw_deg10": 450,
            "pitch_deg10": 450,
            "roll_deg10": 450,
            "fovy_deg10": int(round(args.initial_fovy_deg * 10.0)),
            "debug_overlay": 0,
        }
        for name, value in defaults.items():
            try:
                cv2.setTrackbarPos(name, args.controls_title, int(value))
            except Exception:
                pass

    button_supported = True
    try:
        cv2.createButton(
            "Save pose",
            lambda _state: print(json.dumps({"type": "event", "name": "save"}, sort_keys=True), flush=True),
            None,
            cv2.QT_PUSH_BUTTON,
            0,
        )
        cv2.createButton(
            "Reset pose",
            lambda _state: (
                _set_default_controls(),
                print(json.dumps({"type": "event", "name": "reset"}, sort_keys=True), flush=True),
            ),
            None,
            cv2.QT_PUSH_BUTTON,
            0,
        )
        cv2.createButton(
            "Quit",
            lambda _state: print(json.dumps({"type": "event", "name": "quit"}, sort_keys=True), flush=True),
            None,
            cv2.QT_PUSH_BUTTON,
            0,
        )
    except Exception:
        button_supported = False

    if not button_supported:
        cv2.createTrackbar("save_trigger", args.controls_title, 0, 1, lambda _value: None)
        cv2.createTrackbar("reset_trigger", args.controls_title, 0, 1, lambda _value: None)
        cv2.createTrackbar("quit_trigger", args.controls_title, 0, 1, lambda _value: None)

    print(json.dumps({"type": "ready"}, sort_keys=True), flush=True)
    _set_default_controls()
    last_state: _TrackbarState | None = None
    last_fallback = {"save_trigger": 0, "reset_trigger": 0, "quit_trigger": 0}
    latest_frame = None

    while True:
        header = _read_exact(sys.stdin.buffer, 4)
        if not header:
            break
        (payload_size,) = struct.unpack("!I", header)
        if payload_size == 0:
            break
        payload = _read_exact(sys.stdin.buffer, payload_size)
        if len(payload) != payload_size:
            break
        encoded = np.frombuffer(payload, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            continue
        latest_frame = frame
        cv2.imshow(args.title, latest_frame)
        current_state = _emit_state(args.controls_title, last_state=last_state)
        last_state = current_state
        if not button_supported:
            for name in ("save_trigger", "reset_trigger", "quit_trigger"):
                try:
                    value = cv2.getTrackbarPos(name, args.controls_title)
                except Exception:
                    value = 0
                if value != last_fallback[name] and value == 1:
                    if name == "reset_trigger":
                        _set_default_controls()
                    print(json.dumps({"type": "event", "name": name.replace("_trigger", "")}, sort_keys=True), flush=True)
                    try:
                        cv2.setTrackbarPos(name, args.controls_title, 0)
                    except Exception:
                        pass
                last_fallback[name] = value
        key = cv2.waitKeyEx(1)
        if key == 27:
            print(json.dumps({"type": "event", "name": "quit"}, sort_keys=True), flush=True)
            break
        time.sleep(0.001)

    try:
        cv2.destroyWindow(args.title)
    except Exception:
        pass
    try:
        cv2.destroyWindow(args.controls_title)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
