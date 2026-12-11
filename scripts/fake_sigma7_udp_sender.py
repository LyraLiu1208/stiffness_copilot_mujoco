from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.teleop.sigma7_udp import build_sigma7_jsonl_packet, build_synthetic_sigma7_packet  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Send synthetic Sigma.7 UDP JSONL packets.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--duration-seconds", type=float, default=10.0)
    parser.add_argument("--send-hz", type=float, default=50.0)
    parser.add_argument("--zero-at-step", type=int, default=0)
    parser.add_argument("--re-zero-at-step", type=int, default=110)
    parser.add_argument("--pause-start-step", type=int, default=140)
    parser.add_argument("--pause-end-step", type=int, default=165)
    parser.add_argument("--timeout-start-step", type=int, default=200)
    parser.add_argument("--timeout-end-step", type=int, default=245)
    parser.add_argument("--quit-step", type=int, default=-1)
    parser.add_argument("--position-scale-xy", type=float, default=0.05)
    parser.add_argument("--position-scale-z", type=float, default=0.02)
    args = parser.parse_args(argv)

    if args.duration_seconds <= 0.0:
        raise ValueError("--duration-seconds must be positive.")
    if args.send_hz <= 0.0:
        raise ValueError("--send-hz must be positive.")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dt = 1.0 / float(args.send_hz)
    total_steps = int(np.ceil(float(args.duration_seconds) * float(args.send_hz)))
    try:
        for step in range(total_steps):
            packet = build_synthetic_sigma7_packet(
                step=step,
                dt_seconds=dt,
                zero_step=int(args.zero_at_step),
                re_zero_step=None if args.re_zero_at_step < 0 else int(args.re_zero_at_step),
                pause_start_step=int(args.pause_start_step),
                pause_end_step=int(args.pause_end_step),
                timeout_start_step=int(args.timeout_start_step),
                timeout_end_step=int(args.timeout_end_step),
                quit_step=None if args.quit_step < 0 else int(args.quit_step),
                position_scale_xy=float(args.position_scale_xy),
                position_scale_z=float(args.position_scale_z),
            )
            if packet is None:
                time.sleep(dt)
                continue
            payload = build_sigma7_jsonl_packet(
                sequence=int(packet.sequence or step),
                position=np.asarray(packet.position, dtype=float),
                packet_timestamp=float(packet.packet_timestamp or step * dt),
                received_timestamp=float(packet.received_timestamp or step * dt),
                zero=bool(packet.zero),
                pause=bool(packet.pause),
                quit=bool(packet.quit),
            )
            sock.sendto((payload + "\n").encode("utf-8"), (args.host, args.port))
            if packet.quit:
                break
            time.sleep(dt)
    finally:
        sock.close()
    print(
        json.dumps(
            {
                "host": args.host,
                "port": args.port,
                "duration_seconds": float(args.duration_seconds),
                "send_hz": float(args.send_hz),
                "sent_steps": int(total_steps),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
