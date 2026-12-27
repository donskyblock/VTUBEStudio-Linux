---
title: Getting started
description: Install VTube Studio for Linux, start it, and find your way around.
---
# Getting started

## Install

```sh
curl -fsSL https://vtube.donsb.xyz/get | bash
```

It checks what's missing and names the packages for `apt`, `dnf` or `pacman`, then downloads the source, builds it and adds **VTube Studio (Linux)** to your app menu. The first build takes a few minutes. Nothing uses `sudo` or leaves your home folder. You can [read the script](/install.sh) first.

Webcam tracking and the virtual camera each need one extra setup, so the first install stays small:

- [Set up webcam tracking](/docs/tracking#webcam)
- [Set up the virtual camera](/docs/virtual-camera)

## What you need

| | For |
|---|---|
| A graphics card with a Vulkan driver | Drawing the avatar |
| X11 or Wayland | It's a desktop app |
| Rust 1.95 or newer | Building it. Get it from [rustup.rs](https://rustup.rs) |
| FFmpeg development files, `clang`, `glslc`, `pkg-config` | Building it |
| Python 3.12 | Webcam tracking |
| The `v4l2loopback` module | The virtual camera |

## The window

![The app: panels on the left, the stage on the right, and tracking, framing and Go live underneath](/media/app.webp)

The big picture is the **stage**. It's exactly what the virtual camera sends. The buttons on the far left open a panel next to it: Avatar, Scene, Tracking, Output and Status.

Drag the avatar to move it, scroll to zoom, and double-click to reset. **Full**, **Waist**, **Bust** and **Face** jump to a set distance.

| Key | Does |
|---|---|
| `H` | hides or shows the panel |
| `R` | recenters your head |
| `L` | turns the virtual camera on or off |

## Update

Run the installer again. It gets the latest version, rebuilds and leaves your settings and imported avatars alone.

```sh
curl -fsSL https://vtube.donsb.xyz/get | bash
```

## Uninstall

```sh
curl -fsSL https://vtube.donsb.xyz/get | bash -s -- --uninstall
```

This removes the app and its tracking files. Avatars you imported stay in `~/.local/share/vtube-studio-linux/models/avatars`, and your settings stay in `~/.config/vts-studio`. Delete those folders yourself if you're done with them.

## Build it yourself

```sh
git clone https://github.com/donskyblock/VTUBEStudio-Linux
cd VTUBEStudio-Linux
cargo run --release -p vts-app
```

Start it from the project folder. It looks for `models/` and `assets/` where you run it.

## Settings

Everything you change is saved to `~/.config/vts-studio/config.toml`. You can edit it by hand. If it's missing or broken, the app starts with the defaults.
