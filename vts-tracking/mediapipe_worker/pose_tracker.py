#!/usr/bin/env python3
"""Real-time body-pose tracking sidecar for vts-tracking. Mirrors face_tracker.py exactly (same
process, protocol, model version pin) but runs MediaPipe's Pose Landmarker instead.

  stdin  (per frame): u32 LE width, u32 LE height, then width*height*4 raw RGBA8 bytes.
  stdout (per frame): one JSON line + newline, flushed immediately.

Output lines:
  {"ready": true}                            -- once, after the model finishes loading
  {"ok": true, "landmarks": [[x,y,z], ...]}   -- person detected, 33 world-space landmarks (meters,
                                                 hip-centered; MediaPipe's own left/right convention,
                                                 i.e. subject-relative, same as VRM's bone names)
  {"ok": false}                               -- no person detected in this frame
  {"error": "..."}                            -- fatal, worker exits after printing this
"""
import argparse
import json
import struct
import sys
import time

import numpy as np


def read_exact(stream, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    import mediapipe as mp

    base_options = mp.tasks.BaseOptions(model_asset_path=args.model)
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
    )
    landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    def emit(obj):
        stdout.write(json.dumps(obj).encode("utf-8"))
        stdout.write(b"\n")
        stdout.flush()

    emit({"ready": True})

    start = time.monotonic()
    try:
        while True:
            header = read_exact(stdin, 8)
            if header is None:
                break
            width, height = struct.unpack("<II", header)
            frame_bytes = width * height * 4
            data = read_exact(stdin, frame_bytes)
            if data is None:
                break

            arr = np.frombuffer(data, dtype=np.uint8).reshape((height, width, 4))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGBA, data=arr)
            timestamp_ms = int((time.monotonic() - start) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if not result.pose_world_landmarks:
                emit({"ok": False})
                continue

            landmarks = [[lm.x, -lm.y, lm.z] for lm in result.pose_world_landmarks[0]]
            emit({"ok": True, "landmarks": landmarks})
    except Exception as e:  # noqa: BLE001 - report and exit, Rust side treats this as fatal
        emit({"error": str(e)})
        return 1
    finally:
        landmarker.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
