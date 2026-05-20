#!/usr/bin/env python3
import argparse
import time
from collections import deque

import cv2


def parse_args():
    parser = argparse.ArgumentParser(description="Receive the Mac camera UDP stream on a Jetson.")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--headless", action="store_true", help="Print FPS instead of opening a window.")
    return parser.parse_args()


def main():
    args = parse_args()
    url = f"udp://0.0.0.0:{args.port}?fifo_size=1000000&overrun_nonfatal=1"
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise SystemExit(f"Could not open stream: {url}")

    times = deque(maxlen=60)
    frames = 0
    last_print = 0.0

    print(f"Receiving {url}")
    print("Press q in the video window to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.01)
            continue

        frames += 1
        now = time.monotonic()
        times.append(now)
        fps = 0.0
        if len(times) > 1:
            fps = (len(times) - 1) / max(times[-1] - times[0], 1e-6)

        if args.headless:
            if now - last_print >= 2.0:
                print(f"frames={frames} fps={fps:.1f}", flush=True)
                last_print = now
            continue

        cv2.putText(
            frame,
            f"Mac USB Camera  fps={fps:.1f}  frames={frames}",
            (20, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("Mac USB Camera Stream", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
