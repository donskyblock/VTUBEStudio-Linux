---
title: About
description: Why VTube Studio for Linux exists, how it's built, and what it can't do yet.
---
# About

VTube Studio runs on Windows, macOS and phones. On Linux the choices were Wine or a browser tracker feeding OBS. This is a third one: a native app written from scratch, with the avatar, the tracking and the virtual camera in one window.

## How it's built

| | |
|---|---|
| Language | Rust |
| Drawing | Vulkan, with egui for the interface |
| Avatars | VRM and glTF |
| Face tracking | Google's MediaPipe, in a small Python helper |
| Video backgrounds | FFmpeg |
| Virtual camera | v4l2loopback |

The app can be built with a mode that draws itself without a window. Every picture of it on this site, the avatar on the front page and the launch video came out of that.

## What it can't do yet

- **Live2D models.** That needs Live2D's own closed library.
- **Phone tracking apps.** The desktop side is done, the phone side isn't written.
- **Windows and macOS.** Not planned.

## Who makes it

Don, on nights and weekends. If it's useful to you, [a tip on Ko-fi](https://ko-fi.com/donskyblock) helps, and so do [bug reports and patches](https://github.com/donskyblock/VTUBEStudio-Linux).

It isn't affiliated with, endorsed by or connected to VTube Studio or Denchisoft. The code is free software under the AGPL-3.0. If you change it and let people use your version over a network, share your changes with them.
