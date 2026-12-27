---
title: Troubleshooting
description: Fixes for Vulkan errors, missing cameras, tracking and the virtual camera in VTube Studio for Linux.
---
# Troubleshooting

**Status** shows what's running and the reason if something failed. If your problem isn't here, [open an issue](https://github.com/donskyblock/VTUBEStudio-Linux/issues).

## It won't start

It needs a Vulkan driver. Check whether you have one:

```sh
vulkaninfo --summary
```

If that fails, install `mesa-vulkan-drivers` for AMD or Intel, or NVIDIA's own driver. On a laptop with two graphics cards, this picks the NVIDIA one:

```sh
__NV_PRIME_RENDER_OFFLOAD=1 vtube-studio
```

## The build says it can't find libclang

Install `clang` and `libclang-dev` (apt), `clang-devel` (dnf) or `clang` (pacman), then run the installer again.

## My webcam isn't listed

Press the reload button next to the camera list. If it's still missing, see whether the system knows about it:

```sh
v4l2-ctl --list-devices
```

Make sure no other app is using it and that your user is in the `video` group.

## The camera is on, but the avatar doesn't move

Face tracking needs its own setup. Run `scripts/setup_mediapipe.sh` as described in [Tracking](/docs/tracking#webcam). If you've done that, look for "No face in view" under the drawn face, and add some light.

## The setup script can't find python3.12

Newer distributions ship a later Python that MediaPipe may not support. Install Python 3.12 next to it. On Fedora and Arch it's a separate package, and `uv python install 3.12` works anywhere.

## My head turns the wrong way

Open **Tracking**, then **Head calibration**, and switch on **Flip direction** for that movement.

## "Couldn't open /dev/video42"

The virtual camera isn't set up, or a kernel update removed the module. Run the script from [Virtual camera](/docs/virtual-camera) again.

## It says adb is missing

Install `android-tools` (`adb` on Debian and Ubuntu), then plug the phone in with USB debugging on.

## See the logs

```sh
RUST_LOG=info vtube-studio
```

To start over with default settings, delete `~/.config/vts-studio/config.toml`.
