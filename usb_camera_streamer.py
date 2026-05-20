#!/usr/bin/env python3
import argparse
import subprocess
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import pygame


def parse_args():
    parser = argparse.ArgumentParser(description="Preview a Mac USB camera and stream it to a Jetson.")
    parser.add_argument("--camera-index", type=int, default=1, help="AVFoundation camera index.")
    parser.add_argument("--camera-name", default="Global Shutter Camera")
    parser.add_argument("--target", default="192.168.55.1", help="Jetson IP address.")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    return parser.parse_args()


class PingStatus:
    def __init__(self, host):
        self.host = host
        self.ok = False
        self.latency_ms = None
        self.last_checked = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1)

    def _run(self):
        while not self._stop.is_set():
            start = time.monotonic()
            try:
                result = subprocess.run(
                    ["ping", "-c", "1", "-W", "1000", self.host],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                self.ok = result.returncode == 0
                self.latency_ms = (time.monotonic() - start) * 1000 if self.ok else None
            except OSError:
                self.ok = False
                self.latency_ms = None
            self.last_checked = time.time()
            self._stop.wait(2.0)


class StreamWriter:
    def __init__(self, ffmpeg):
        self.ffmpeg = ffmpeg
        self.sent_frames = 0
        self.ok = True
        self.last_error = ""
        self._latest_frame = None
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def submit(self, frame):
        with self._cond:
            self._latest_frame = frame.copy()
            self._cond.notify()

    def stop(self):
        self._stop.set()
        with self._cond:
            self._cond.notify()
        self._thread.join(timeout=2)

    def _run(self):
        while not self._stop.is_set():
            with self._cond:
                while self._latest_frame is None and not self._stop.is_set():
                    self._cond.wait(timeout=0.2)
                frame = self._latest_frame
                self._latest_frame = None
            if frame is None:
                continue

            if self.ffmpeg.poll() is not None:
                self.ok = False
                self.last_error = "ffmpeg exited"
                time.sleep(0.1)
                continue

            try:
                if self.ffmpeg.stdin:
                    self.ffmpeg.stdin.write(frame.tobytes())
                    self.sent_frames += 1
                    self.ok = True
            except BrokenPipeError:
                self.ok = False
                self.last_error = "ffmpeg pipe closed"


def make_ffmpeg(width, height, fps, target, port):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "mpegts",
            f"udp://{target}:{port}?pkt_size=1316",
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )


def make_avfoundation_capture(camera_index, width, height, fps):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "avfoundation",
            "-framerate",
            str(fps),
            "-video_size",
            f"{width}x{height}",
            "-i",
            str(camera_index),
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
    )


def read_exact(stream, size):
    chunks = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def draw_status_on_frame(frame, lines):
    panel_h = min(150, max(116, 34 + 24 * len(lines)))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], panel_h), (18, 20, 24), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    x = 18
    y = 28
    for label, value, color in lines:
        bgr = (int(color[2]), int(color[1]), int(color[0]))
        cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 224, 230), 1, cv2.LINE_AA)
        cv2.putText(frame, value, (x + 170, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, bgr, 1, cv2.LINE_AA)
        y += 24

    cv2.putText(
        frame,
        "Press Q or close the window to stop streaming.",
        (x, panel_h - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (160, 166, 176),
        1,
        cv2.LINE_AA,
    )


def main():
    args = parse_args()

    actual_w = args.width
    actual_h = args.height
    frame_size = actual_w * actual_h * 3

    capture = make_avfoundation_capture(args.camera_index, actual_w, actual_h, args.fps)
    if not capture.stdout:
        print(f"Could not start AVFoundation capture for camera index {args.camera_index}", file=sys.stderr)
        return 1

    first_raw = read_exact(capture.stdout, frame_size)
    if first_raw is None:
        print(f"Camera index {args.camera_index} did not return frames.", file=sys.stderr)
        capture.terminate()
        return 1

    first_frame = np.frombuffer(first_raw, dtype=np.uint8).reshape((actual_h, actual_w, 3))
    ffmpeg = make_ffmpeg(actual_w, actual_h, args.fps, args.target, args.port)
    ping = PingStatus(args.target)
    ping.start()

    pygame.init()
    pygame.display.set_caption("Mac USB Camera -> Jetson Thor")
    window_w = min(actual_w, 1280)
    window_h = int(window_w * actual_h / actual_w)
    screen = pygame.display.set_mode((window_w, window_h))
    clock = pygame.time.Clock()

    frame_times = deque(maxlen=30)
    captured_frames = 0
    last_error = ""
    last_status_print = 0.0
    stream_writer = StreamWriter(ffmpeg)
    stream_writer.start()

    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return 0
                if event.type == pygame.KEYDOWN and event.key == pygame.K_q:
                    return 0

            now = time.monotonic()
            if captured_frames == 0:
                frame = first_frame
            else:
                raw = read_exact(capture.stdout, frame_size) if capture.stdout else None
                if raw is None:
                    frame = None
                else:
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape((actual_h, actual_w, 3))

            if frame is None:
                last_error = "Camera frame read failed"
                time.sleep(0.05)
                continue

            captured_frames += 1
            stream_writer.submit(frame)

            frame_times.append(now)
            if len(frame_times) > 1:
                preview_fps = (len(frame_times) - 1) / max(frame_times[-1] - frame_times[0], 1e-6)
            else:
                preview_fps = 0.0

            ping_text = "reachable" if ping.ok else "not reachable"
            if ping.ok and ping.latency_ms is not None:
                ping_text += f" ({ping.latency_ms:.0f} ms)"

            lines = [
                ("Camera", f"{args.camera_name}  index={args.camera_index}  {actual_w}x{actual_h}", (106, 227, 170)),
                ("Preview", f"{preview_fps:.1f} fps", (125, 211, 252)),
                ("Stream", f"udp://{args.target}:{args.port}  frames={stream_writer.sent_frames}", (125, 211, 252) if stream_writer.ok else (248, 113, 113)),
                ("Jetson ping", ping_text, (106, 227, 170) if ping.ok else (251, 191, 36)),
            ]
            error = stream_writer.last_error or last_error
            if error:
                lines.append(("Last error", error[:60], (248, 113, 113)))

            display_frame = frame.copy()
            draw_status_on_frame(display_frame, lines)
            rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            if (actual_w, actual_h) != (window_w, window_h):
                rgb = cv2.resize(rgb, (window_w, window_h), interpolation=cv2.INTER_AREA)
            rgb = np.swapaxes(rgb, 0, 1)
            pygame.surfarray.blit_array(screen, rgb)

            pygame.display.flip()
            if now - last_status_print >= 2.0:
                print(
                    f"camera_index={args.camera_index} preview_fps={preview_fps:.1f} "
                    f"captured={captured_frames} streamed={stream_writer.sent_frames} "
                    f"jetson_ping={'ok' if ping.ok else 'no'}",
                    flush=True,
                )
                last_status_print = now
            clock.tick(args.fps)
    finally:
        stream_writer.stop()
        ping.stop()
        capture.terminate()
        try:
            capture.wait(timeout=2)
        except subprocess.TimeoutExpired:
            capture.kill()
        if ffmpeg.stdin:
            try:
                ffmpeg.stdin.close()
            except BrokenPipeError:
                pass
        ffmpeg.terminate()
        try:
            ffmpeg.wait(timeout=2)
        except subprocess.TimeoutExpired:
            ffmpeg.kill()
        pygame.quit()


if __name__ == "__main__":
    raise SystemExit(main())
