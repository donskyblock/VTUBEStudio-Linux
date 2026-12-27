---
title: Avatars and scenes
description: Import a VRM or glTF model, frame it, and set the background in VTube Studio for Linux.
---
# Avatars and scenes

## Import a model

Open **Avatar** and choose **Import a model**. It takes `.vrm`, `.glb` and `.gltf` files and keeps a copy in its own library, so you can move or delete the original.

- Click a tile to switch models.
- Hover over a tile for its delete button. It asks first, and only removes the library's copy.
- **Placeholder** is a simple built-in figure, handy for checking that everything runs.

VRM models work best, because they say which bone is the head and which shape is a blink. Live2D models (`.model3.json`, `.moc3`) aren't supported yet.

## Idle pose

How your avatar stands when nothing is tracking its arms: **Relaxed**, **T-Pose** or **Hand up**.

## Background

Open **Scene**.

| | |
|---|---|
| **Colour** | Gradients and solid colours, including green and blue for keying |
| **Video** | Loops an `mp4`, `mov`, `webm`, `mkv`, `avi` or `gif` |
| **Image** | Any still picture |

Videos and pictures are cropped to fill the frame, never stretched. Your last background comes back when you start the app again.

## Saved scenes

Name the current background and idle pose, press **Save**, and switch back to it later in one click.
