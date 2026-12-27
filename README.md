# VTube Studio (Linux)

![The app: panels on the left, the avatar on stage, tracking and Go live along the bottom](docs/screenshot.png)

A native, Vulkan-rendered VTubing app for Linux — a from-scratch Rust rewrite in the spirit of
VTube Studio. Load a 3D avatar, drive it from your webcam or your phone, composite it over a
background, and expose the result as a virtual camera that OBS, Discord, or a browser picks up
like any other webcam. One native window (egui on a Vulkan surface) — no Wine, no embedded web
view.

**Website, downloads, and full docs: [vtube.donsb.xyz](https://vtube.donsb.xyz)**

Not affiliated with VTube Studio or Denchisoft.

## Install

```sh
curl -fsSL https://vtube.donsb.xyz/get | bash
```

Checks your dependencies (with the exact apt / dnf / pacman packages for anything missing),
clones the source, builds it with `cargo`, and adds a `vtube-studio` launcher plus a desktop
entry under `~/.local` — nothing system-wide, no `sudo`. Re-run any time to update; pass
`--uninstall` to remove it (your imported avatars are kept). [Read the script first](https://vtube.donsb.xyz/install.sh) if you
like.

Prefer to do it yourself:

```sh
git clone https://github.com/donskyblock/VTUBEStudio-Linux
cd VTUBEStudio-Linux
cargo run -p vts-app --release      # run it from the repo root
```

## What it does

- **3D avatars** — any `.vrm` / `.glb` / `.gltf`, with a per-model preview thumbnail and a
  quick-switch library. A procedural placeholder renders when nothing is loaded.
- **Face tracking** — 52 ARKit-style blendshapes plus head pose from your webcam, via MediaPipe.
  Optional rough single-camera body pose.
- **Phone tracking** — stream on-device tracking from a phone over USB (`adb reverse` / `iproxy`)
  or Wi-Fi. The desktop side is done; the companion apps aren't written yet — the wire protocol
  is at [`docs/phone-protocol.md`](docs/phone-protocol.md) for anyone who wants to build one.
- **Body motion** — the torso leans into your head movement with an always-on breathing/sway, so
  the avatar stays alive on face tracking alone (VTube Studio's auto body-angle + breath idea).
- **A live stage** — what you see is exactly the 16:9 picture the virtual camera sends. Drag to
  move the avatar, scroll to zoom, or pick Full, Waist, Bust or Face.
- **Head calibration** — recenter, per-axis enable / invert / gain, smoothing. Per source.
- **Backgrounds** — procedural solid/gradient backdrops, a looping video/GIF, or a still image.
- **Scene presets** — save a background + idle pose as a named preset.
- **Virtual camera** — composites the shot to a `v4l2loopback` device for OBS / Discord / a
  browser.
- Settings persist between runs (`~/.config/vts-studio/config.toml`).

Not yet: Live2D models, Windows/macOS.

## Requirements

- Linux with a **Vulkan-capable GPU + driver** and a graphical session (X11 or Wayland).
- A stable Rust toolchain (`rustup default stable`).
- ffmpeg development libraries — `libavformat`, `libavcodec`, `libavutil`, `libswscale`.
- `clang` (for `libclang`), `pkg-config`, and `glslc` (from shaderc) to compile the bindings and
  shaders.
- *Webcam tracking (optional):* Python 3.12, then `scripts/setup_mediapipe.sh` once.
- *Virtual camera (optional):* the `v4l2loopback` module — `sudo scripts/setup_v4l2loopback.sh`
  once.
- *Android-over-USB phone tracking (optional):* `adb` on your `PATH`.

The installer prints the exact packages to install for whatever's missing.

## Docs

The full guide lives on the site:

- **[Getting started](https://vtube.donsb.xyz/docs/)** — install, first run, the settings file
- **[Webcam & phone tracking](https://vtube.donsb.xyz/docs/tracking)** — setup, calibration, body motion
- **[Virtual camera](https://vtube.donsb.xyz/docs/virtual-camera)** — v4l2loopback + OBS
- **[Avatars & scenes](https://vtube.donsb.xyz/docs/avatars)** — importing models, backgrounds, presets
- **[Phone protocol](https://vtube.donsb.xyz/docs/phone-protocol)** — the wire format
- **[Troubleshooting](https://vtube.donsb.xyz/docs/troubleshooting)**

The same content in this repo: [`docs/user-guide.md`](docs/user-guide.md),
[`docs/phone-protocol.md`](docs/phone-protocol.md).

## Support

This is one developer, nights and weekends, with no company and no funding. If a native Linux
VTuber app is useful to you, a tip keeps it moving:

**[ko-fi.com/donskyblock](https://ko-fi.com/donskyblock)**

Bug reports and patches: [GitHub issues](https://github.com/donskyblock/VTUBEStudio-Linux/issues).

## Building & hacking

Cargo workspace, one crate per concern:

| crate | responsibility |
|---|---|
| `vts-app` | winit + Vulkan setup, egui UI, wires everything together |
| `vts-render` | Vulkan primitives: the 3D avatar pipeline, procedural backdrops, offscreen render + readback |
| `vts-vrm` | VRM / glTF loading, humanoid skeleton, pose/expression application |
| `vts-media` | video / GIF / image background decode (`ffmpeg-next`) |
| `vts-tracking` | webcam capture (`nokhwa`) + the MediaPipe face/pose sidecars |
| `vts-net` | the phone tracking link — CBOR-over-TCP protocol, listener, `adb` tunnel |
| `vts-config` | TOML settings persistence |
| `vts-vcam` | `v4l2loopback` device management + frame writer |

```sh
cargo test --workspace                        # most tests need no GPU
cargo run -p vts-app --features capture -- --capture script.json out/   # offscreen screenshots
cargo run -p vts-net --example mock_phone      # fake phone sender for the phone path
cargo run -p vts-net --example print_link      # desktop-side link inspector
VTS_TRACKING=phone cargo run -p vts-app        # boot straight into the phone source
```

## Licensing

**[GNU AGPL-3.0-or-later](LICENSE).** If you run a modified version where users interact with it
over a network, you have to offer them the source. For normal desktop use, build and hack away.

Third-party bits keep their own terms: the interface fonts are under the SIL Open Font License and
the icons under MIT (see `vts-app/assets/fonts/LICENSES.txt`), `vendor/egui-ash-renderer` is MIT, `assets/default_avatar.vrm`, if present, is Pixiv's
`AvatarSample_A` (see `assets/default_avatar.LICENSE.md` — fine for a free/OSS app, not for paid
redistribution), and the MediaPipe models `setup_mediapipe.sh` downloads are Google's.
