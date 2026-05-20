#!/usr/bin/env python3
import argparse
import json
import re
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Serve a Mac camera as a web MJPEG preview and UDP stream.")
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--camera-name", default="Global Shutter Camera")
    parser.add_argument("--target", default="192.168.55.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--web-host", default="127.0.0.1")
    parser.add_argument("--web-port", type=int, default=8765)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    return parser.parse_args()


def find_camera_index(name):
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    for line in proc.stderr.splitlines():
        match = re.search(r"\[(\d+)\]\s+(.+)$", line)
        if match and name.lower() in match.group(2).lower():
            return int(match.group(1))
    return None


def make_capture(camera_index, width, height, fps):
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


def make_udp_encoder(width, height, fps, target, port):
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


class State:
    def __init__(self, args, camera_index):
        self.args = args
        self.camera_index = camera_index
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.latest_jpeg = None
        self.latest_frame = None
        self.captured_frames = 0
        self.streamed_frames = 0
        self.capture_fps = 0.0
        self.encoder_ok = False
        self.jetson_ping = False
        self.error = ""
        self.stop = threading.Event()

    def status(self):
        with self.lock:
            return {
                "camera": self.args.camera_name,
                "camera_index": self.camera_index,
                "resolution": f"{self.args.width}x{self.args.height}",
                "captured_frames": self.captured_frames,
                "streamed_frames": self.streamed_frames,
                "capture_fps": round(self.capture_fps, 1),
                "udp_target": f"{self.args.target}:{self.args.port}",
                "encoder_ok": self.encoder_ok,
                "jetson_ping": self.jetson_ping,
                "error": self.error,
            }


def capture_loop(state):
    args = state.args
    frame_size = args.width * args.height * 3
    capture = make_capture(state.camera_index, args.width, args.height, args.fps)
    encoder = make_udp_encoder(args.width, args.height, args.fps, args.target, args.port)
    frame_times = deque(maxlen=30)

    try:
        while not state.stop.is_set():
            raw = read_exact(capture.stdout, frame_size) if capture.stdout else None
            if raw is None:
                with state.lock:
                    state.error = "camera capture ended"
                    state.cond.notify_all()
                break

            frame = np.frombuffer(raw, dtype=np.uint8).reshape((args.height, args.width, 3))
            now = time.monotonic()
            frame_times.append(now)
            fps = 0.0
            if len(frame_times) > 1:
                fps = (len(frame_times) - 1) / max(frame_times[-1] - frame_times[0], 1e-6)

            ok, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if not ok:
                continue

            if encoder.poll() is None and encoder.stdin:
                try:
                    encoder.stdin.write(frame.tobytes())
                    streamed = True
                except BrokenPipeError:
                    streamed = False
            else:
                streamed = False

            with state.lock:
                state.latest_frame = frame
                state.latest_jpeg = jpeg.tobytes()
                state.captured_frames += 1
                if streamed:
                    state.streamed_frames += 1
                state.capture_fps = fps
                state.encoder_ok = streamed
                state.cond.notify_all()
    finally:
        capture.terminate()
        encoder.terminate()
        try:
            capture.wait(timeout=2)
        except subprocess.TimeoutExpired:
            capture.kill()
        try:
            encoder.wait(timeout=2)
        except subprocess.TimeoutExpired:
            encoder.kill()


def ping_loop(state):
    while not state.stop.is_set():
        result = subprocess.run(
            ["ping", "-c", "1", "-W", "1000", state.args.target],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        with state.lock:
            state.jetson_ping = result.returncode == 0
        state.stop.wait(2.0)


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                body = INDEX_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/status.json":
                body = json.dumps(state.status()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = None
                while not state.stop.is_set():
                    with state.cond:
                        state.cond.wait(timeout=1)
                        jpeg = state.latest_jpeg
                    if not jpeg or jpeg is last:
                        continue
                    last = jpeg
                    try:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        break
                return

            self.send_response(404)
            self.end_headers()

    return Handler


INDEX_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Mac USB Camera</title>
  <style>
    body { margin: 0; background: #0e1116; color: #e7edf5; font: 14px -apple-system, BlinkMacSystemFont, sans-serif; }
    header { display: flex; gap: 18px; align-items: center; padding: 12px 16px; background: #171b22; border-bottom: 1px solid #2a313d; flex-wrap: wrap; }
    strong { color: #7dd3fc; }
    .ok { color: #6ee7b7; }
    .bad { color: #fbbf24; }
    img { width: 100vw; height: calc(100vh - 54px); object-fit: contain; display: block; background: #05070a; }
  </style>
</head>
<body>
  <header>
    <div><strong id="camera">Camera</strong></div>
    <div>FPS: <strong id="fps">0</strong></div>
    <div>Captured: <strong id="captured">0</strong></div>
    <div>Streamed: <strong id="streamed">0</strong></div>
    <div>Jetson: <strong id="jetson" class="bad">checking</strong></div>
    <div id="error" class="bad"></div>
  </header>
  <img src="/stream.mjpg">
  <script>
    async function refresh() {
      const r = await fetch('/status.json', {cache: 'no-store'});
      const s = await r.json();
      document.getElementById('camera').textContent = `${s.camera} [${s.camera_index}] ${s.resolution}`;
      document.getElementById('fps').textContent = s.capture_fps;
      document.getElementById('captured').textContent = s.captured_frames;
      document.getElementById('streamed').textContent = s.streamed_frames;
      const jetson = document.getElementById('jetson');
      jetson.textContent = s.jetson_ping ? 'reachable' : 'not reachable';
      jetson.className = s.jetson_ping ? 'ok' : 'bad';
      document.getElementById('error').textContent = s.error || '';
    }
    setInterval(refresh, 1000);
    refresh();
  </script>
</body>
</html>
"""


def main():
    args = parse_args()
    camera_index = args.camera_index
    if camera_index is None:
        camera_index = find_camera_index(args.camera_name)
    if camera_index is None:
        raise SystemExit(f"Could not find AVFoundation camera named {args.camera_name!r}")

    state = State(args, camera_index)
    threading.Thread(target=capture_loop, args=(state,), daemon=True).start()
    threading.Thread(target=ping_loop, args=(state,), daemon=True).start()

    server = ThreadingHTTPServer((args.web_host, args.web_port), make_handler(state))
    print(f"Camera: {args.camera_name} index={camera_index} {args.width}x{args.height}", flush=True)
    print(f"Web preview: http://{args.web_host}:{args.web_port}/", flush=True)
    print(f"UDP stream: udp://{args.target}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop.set()
        server.server_close()


if __name__ == "__main__":
    main()
