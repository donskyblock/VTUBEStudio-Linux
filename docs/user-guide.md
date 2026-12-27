# User guide

![The app window](screenshot.png)

The big picture is the **stage**: exactly the 16:9 shot the virtual camera sends. The buttons on
the far left open a panel next to it. The bar under the stage has the things you need while
streaming: tracking, recenter, framing and **Go live**.

**Framing the shot.** Drag the avatar to move it, scroll or pinch to zoom, and double-click to
reset. **Full**, **Waist**, **Bust** and **Face** jump to a set distance.

| Key | Does |
|---|---|
| `H` | hides or shows the panel |
| `R` | recenters your head |
| `L` | turns the virtual camera on or off |

The button at the bottom left switches between the dark theme, the light theme and your system's.

## Avatar

- **Import a model** copies a `.vrm`, `.glb` or `.gltf` into `models/avatars/` and loads it.
- Click a tile to switch models. Hover over an imported one for its delete button, which removes the
  copy in the library after asking.
- **Placeholder** is a simple built-in figure, handy for checking that everything runs.
- **Default** is the file at `assets/default_avatar.vrm`. Replace it to change what loads first.
- **Idle pose** is how the avatar stands when nothing is tracking its arms.

## Scene

- **Colour**: gradients and solid colours, including green and blue for keying.
- **Video**: loops an `mp4`, `mov`, `webm`, `mkv`, `avi` or `gif`.
- **Image**: any still picture. Videos and pictures are cropped to fit, never stretched.
- **Saved scenes** store the background and idle pose under a name, so you can switch back in one
  click.

Your last background comes back the next time you start the app.

## Tracking

Pick **Webcam** or **Phone** at the top. Each one keeps its own head calibration. The drawn face
shows what the tracker sees without putting your own face on screen; the eye button shows the
camera picture instead.

### Webcam

Run `scripts/setup_mediapipe.sh` once. It needs Python 3.12, makes a private environment inside the
project folder and downloads Google's tracking models. Then choose your camera and press **Start
tracking**. The video is processed on your computer and never leaves it.

**Follow my arms too** adds a rough estimate of your arms from the same camera. One camera has no
sense of depth, so treat it as approximate.

### Phone

The phone companion apps aren't out yet. The desktop side is finished and the format is published
in [`phone-protocol.md`](phone-protocol.md), so you can write your own.

Press **Wait for a phone**. The app listens on TCP port 21500, which you can change.

- **Android over USB**: install `adb`, turn on USB debugging, plug the phone in and switch on
  **Android over USB**. Point the phone at `127.0.0.1:21500`.
- **iPhone over USB**: run `iproxy 21500 21500` (from `libimobiledevice`), then point the phone at
  `127.0.0.1:21500`.
- **Wi-Fi**: point the phone at one of the addresses shown in the panel.

### Head calibration

- **Recenter** makes the way you're facing now the avatar's straight ahead.
- **Smoothing**: 0 follows you instantly, higher is steadier.
- **Turn**, **Nod** and **Tilt** can each be switched off, flipped, or made stronger or weaker.

### Body motion

- **Lean with my head** sets how far the neck, chest and spine follow your head.
- **Breathing and sway** keeps the avatar moving gently while you sit still.

## Output

The virtual camera shows up in OBS, Discord and browsers like any other webcam, with your avatar and
background and none of the controls.

1. Run `sudo scripts/setup_v4l2loopback.sh` once.
2. Press **Go live**.
3. Pick **VTube Studio Linux** (`/dev/video42`) as the camera in the other app.

## Status

Shows the frame rate, what's running, and the reason if something failed. The settings file's
location and the phone protocol version are at the bottom.

## Settings file

`~/.config/vts-studio/config.toml` is written a moment after any change and when you quit. You can
edit it by hand. If it's missing or broken, the app starts with the defaults. Delete it to start
fresh.
