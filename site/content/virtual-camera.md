---
title: Virtual camera
description: Send your avatar to OBS, Discord or a browser as a webcam with v4l2loopback.
---
# Virtual camera

## Set it up once

Linux needs a kernel module called `v4l2loopback` before an app can act as a camera. This script installs it with `apt`, `dnf` or `pacman` and creates the camera `/dev/video42`. It needs `sudo` because it adds a kernel module.

```sh
sudo ~/.local/share/vtube-studio-linux/scripts/setup_v4l2loopback.sh
```

On Fedora, the module comes from [RPM Fusion](https://rpmfusion.org/Configuration). Turn that on first. With Secure Boot, your system may refuse the module until you sign it or enrol its key.

## Go live

1. Press **Go live**, or `L`.
2. In the other app, pick **VTube Studio Linux** as the camera.

The picture is 1280 × 720: your avatar and background, exactly as on the stage, without the controls. It runs until you press **Stop camera** or close the app.

## In OBS

Add a **Video Capture Device** source and choose **VTube Studio Linux**. OBS has a virtual camera of its own, and that's a separate one. You can use both: this one brings the avatar into your scene, and the one in OBS sends the finished scene to a call.

## If it's slow

The camera picture is put together on the processor. If the frame rate in **Status** drops when you go live, close other heavy apps, or use a colour or picture as the background instead of a video.
