#!/usr/bin/env python3
"""Real-time face tracking sidecar for vts-tracking.

MediaPipe has no prebuilt native C library and building it from source via Bazel takes hours, so
instead of native FFI this runs Google's official prebuilt Python wheel out-of-process. Protocol:

  stdin  (per frame): u32 LE width, u32 LE height, then width*height*4 raw RGBA8 bytes.
  stdout (per frame): one JSON line + newline, flushed immediately.

Output lines:
  {"ready": true}                                   -- once, after the model finishes loading
  {"ok": true, "blendshapes": {...}, "head_matrix": [[..],[..],[..],[..]]}   -- face detected
  {"ok": false}                                      -- no face detected in this frame
  {"error": "..."}                                   -- fatal, worker exits after printing this

head_matrix is MediaPipe's facial_transformation_matrixes[0], a 4x4 row-major matrix in the
FaceLandmarker's canonical face coordinate space (see Google's docs) - column/row convention is
decided on the Rust side, this just forwards the raw numbers.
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
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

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

            if not result.face_blendshapes:
                emit({"ok": False})
                continue

            blendshapes = {c.category_name: c.score for c in result.face_blendshapes[0]}
            head_matrix = None
            if result.facial_transformation_matrixes:
                head_matrix = result.facial_transformation_matrixes[0].tolist()
            emit({"ok": True, "blendshapes": blendshapes, "head_matrix": head_matrix})
    except Exception as e:  # noqa: BLE001 - report and exit, Rust side treats this as fatal
        emit({"error": str(e)})
        return 1
    finally:
        landmarker.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
