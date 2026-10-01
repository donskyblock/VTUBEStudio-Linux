#!/usr/bin/env bash
# One-time setup for real face tracking (Milestone 4).
#
# MediaPipe has no prebuilt native C library for Linux, and building it from source via Bazel
# takes hours. Google *does* publish an official prebuilt Python wheel though (no compilation),
# so we run their Face Landmarker task in a small Python sidecar process instead of linking it
# natively - see vts-tracking/mediapipe_worker/face_tracker.py for the worker this sets up.
#
# Idempotent: safe to re-run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

VENV_DIR=".venv-mediapipe"
MODEL_DIR="models"
FACE_MODEL_PATH="$MODEL_DIR/face_landmarker.task"
FACE_MODEL_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
POSE_MODEL_PATH="$MODEL_DIR/pose_landmarker_lite.task"
POSE_MODEL_URL="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"

if [ ! -d "$VENV_DIR" ]; then
  echo "Creating venv at $VENV_DIR..."
  python3.12 -m venv "$VENV_DIR"
fi

echo "Installing mediapipe (official prebuilt wheel, no compilation)..."
"$VENV_DIR/bin/python" -m pip install --upgrade pip >/dev/null
# Pinned to 0.10.30, not latest: mediapipe 1.0.0/1.0.1's FaceLandmarker gets silently SIGKILLed
# during delegate/graph creation on this machine (no OOM-killer log, no coredump, no cgroup limit
# hit - reproduced even fully detached from the parent shell, so it's not this tool's sandbox
# either; root cause unknown, suspected host/sandbox syscall incompatibility with something
# XNNPACK does in the newer release). 0.10.30 uses the same Tasks API and runs cleanly.
"$VENV_DIR/bin/python" -m pip install "mediapipe==0.10.30"

mkdir -p "$MODEL_DIR"
if [ ! -f "$FACE_MODEL_PATH" ]; then
  echo "Downloading Face Landmarker model bundle from Google's official CDN..."
  curl -fL -o "$FACE_MODEL_PATH" "$FACE_MODEL_URL"
else
  echo "Face model already present at $FACE_MODEL_PATH."
fi
if [ ! -f "$POSE_MODEL_PATH" ]; then
  echo "Downloading Pose Landmarker (lite) model bundle from Google's official CDN..."
  curl -fL -o "$POSE_MODEL_PATH" "$POSE_MODEL_URL"
else
  echo "Pose model already present at $POSE_MODEL_PATH."
fi

echo "Done. Face/pose tracking will use $VENV_DIR/bin/python3, $FACE_MODEL_PATH, $POSE_MODEL_PATH."
