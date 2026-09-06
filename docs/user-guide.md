# User guide

The window is the avatar over the background; the floating **VTube Studio** panel has the
controls, split into four tabs.

## Scene tab

**Background**

- **Backdrop** — procedural solid colours and gradients. No files, instant.
- **Video/GIF file** — any `mp4 / mov / webm / mkv / gif / avi`, decoded and looped.
- **Image** — a still `png / jpg / …`.

The last background is restored on the next run (the file path for video/image, the exact style
for backdrops).

**Scene presets** — "Save current" bundles the current background + idle pose under a name.
Click a preset to re-apply it. Presets are saved in the config file.

**Avatar**

- **Import…** copies a `.vrm` / `.glb` / `.gltf` into `models/avatars/` and loads it.
- The list shows every imported model with a preview thumbnail (generated the first time the
  model is loaded). Click to switch; **×** deletes the file.
- **Placeholder** loads the built-in procedural avatar.
- To set a startup default without importing, drop a file at `assets/default_avatar.vrm`.

**Idle pose** — the base pose that fills in whatever tracking isn't driving (e.g. arms, when only
the face is tracked).

## Tracking tab

**Source** — **Webcam** or **Phone**. Each source keeps its own calibration.

### Webcam

Run `scripts/setup_mediapipe.sh` once (creates a Python venv, downloads the models). Then pick
your camera and press **Start**. "Also track body" adds a rough arm/chest estimate from the same
camera — no depth, so treat it as approximate.

### Phone

Press **Start listening**. The desktop listens on TCP port 21500 (editable).

- **USB (Android):** tick **ADB reverse tunnel**. With `adb` installed and the phone plugged in
  with USB debugging on, the desktop sets up the tunnel automatically; point the companion app at
  `127.0.0.1:21500`.
- **USB (iOS):** run `iproxy 21500 21500` (from `libimobiledevice`) yourself, then point the app
  at `127.0.0.1:21500`.
- **Wi-Fi:** point the app at one of the `<ip>:<port>` addresses shown while waiting for a
  connection (there's a copy button).

The companion apps are separate projects; the wire protocol they speak is
[`phone-protocol.md`](phone-protocol.md).

### Head calibration (shared)

- **Recenter** — makes your current head pose the neutral one.
- **smoothing** — 0 follows instantly, higher is more damped.
- Per-axis **yaw / pitch / roll**: enable, invert, and a gain (sensitivity) multiplier.
- The webcam source ships with yaw and roll mirrored (so it behaves like a mirror); the phone
  source does the mirroring on-device, so it ships with no inversion.

### Body motion

Secondary motion applied on top of everything, with any source or none:

- **torso follows head** — how far the neck/chest/spine lean into the direction your head turns.
- **idle breathing / sway** — subtle always-on motion so the avatar isn't frozen.

## Output tab

**Virtual Camera** writes the composited background + avatar (no UI) to a `v4l2loopback` device.
Run `sudo scripts/setup_v4l2loopback.sh` once, set the device path (default `/dev/video42`), press
**Start**, and pick that device as your camera in OBS / Discord / a browser.

## Diagnostics tab

Render rate, a status pill per subsystem (green = running, amber = waiting, red = failed), the
live head yaw/pitch/roll, the phone protocol version, and the path to your settings file.

## Settings file

`~/.config/vts-studio/config.toml` — written a moment after any change and on exit. Human-editable
TOML; a missing or broken file just resets to defaults. Delete it to start fresh.
