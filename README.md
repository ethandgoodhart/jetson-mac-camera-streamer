# Mac USB Camera to Jetson Thor

Stream a USB camera attached to a Mac to a Jetson Thor over UDP, with a local web preview on the Mac.

## Mac Sender

Install dependencies:

```bash
brew install ffmpeg
python3 -m pip install opencv-python numpy
```

Run the sender:

```bash
python3 web_camera_streamer.py \
  --width 1280 --height 720 \
  --target 192.168.55.1 --port 5000
```

Open the local preview:

```text
http://127.0.0.1:8765/
```

The sender auto-detects the AVFoundation camera named `Global Shutter Camera`.

## Jetson Receiver

On the Jetson:

```bash
sudo apt update
sudo apt install -y ffmpeg python3-opencv python3-numpy
```

Fastest receiver:

```bash
./jetson_receive_ffplay.sh
```

Python/OpenCV receiver:

```bash
python3 jetson_receive.py
```

Headless stats-only mode:

```bash
python3 jetson_receive.py --headless
```

## Notes

The default UDP stream is:

```text
udp://@:5000
```

If the Jetson is not at `192.168.55.1`, pass its IP to the Mac sender:

```bash
python3 web_camera_streamer.py --target <JETSON_IP>
```
