---
title: Tracking
description: Set up webcam face tracking, calibrate it, and tune body motion in VTube Studio for Linux.
---
# Tracking

Open **Tracking** and pick **Webcam** or **Phone**. Each one keeps its own calibration.

The drawn face shows what the tracker sees, so you can check it without putting your own face on screen. The eye button shows the camera picture instead.

## Webcam

Run this once. It needs Python 3.12 and downloads Google's MediaPipe and its tracking models into the app's folder.

```sh
~/.local/share/vtube-studio-linux/scripts/setup_mediapipe.sh
```

Then choose your camera and press **Start tracking**. The video is processed on your computer and never sent anywhere.

**Follow my arms too** adds a rough estimate of your arms from the same camera. One camera has no sense of depth, so treat it as approximate.

## Head calibration

- **Recenter**, or `R`, makes the way you're facing now the avatar's straight ahead.
- **Smoothing** at 0 follows you instantly. Higher is steadier.
- **Turn**, **Nod** and **Tilt** can each be switched off, flipped, or made stronger or weaker.

## Body motion

Face tracking alone would leave the body frozen, so two things keep it moving:

- **Lean with my head** sets how far the neck, chest and spine follow your head.
- **Breathing and sway** adds a gentle movement while you sit still.

## Phone

The Android and iPhone apps don't exist yet. The desktop side is finished and [the format is public](/docs/phone-protocol), so you can write your own sender.

Press **Wait for a phone**. The app listens on TCP port 21500, which you can change.

- **Android over USB**: install `adb`, turn on USB debugging, plug the phone in and switch on **Android over USB (adb)**. The phone connects to `127.0.0.1:21500`.
- **iPhone over USB**: run `iproxy 21500 21500`, from `libimobiledevice`. The phone connects to `127.0.0.1:21500`.
- **Wi-Fi**: the phone connects to one of the addresses shown in the panel.

To try it without a phone, run the test sender from the project folder:

```sh
cargo run -p vts-net --example mock_phone
```
