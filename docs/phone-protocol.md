# Phone tracking link — wire protocol

Version: **1** (`PROTOCOL_VERSION` in `vts-net/src/protocol.rs`)

This is the contract between the desktop app (`vts-net::PhoneLink`) and the companion apps
(`vts-companion-android`, `vts-companion-ios`). Those apps live in separate repos and vendor a copy
of this file; the `v` field on every message guards against a version skew.

The desktop is the reference implementation. If this document and `vts-net/src/protocol.rs`
disagree, the code wins — file an issue.

## Transport

- **TCP**, one connection at a time. The desktop listens on `0.0.0.0:<port>`, default **21500**.
- The most recent connection wins: if a second phone connects, the desktop drops the first.
- **Android / USB**: the desktop runs `adb reverse tcp:21500 tcp:21500`; the phone connects to its
  own `127.0.0.1:21500` and the debug bridge tunnels it to the desktop. No IP configuration.
- **iOS / USB** (optional): the desktop runs `iproxy 21500 21500` (from `libimobiledevice`); the
  phone connects to `127.0.0.1:21500`.
- **Wi-Fi** (either platform): the phone connects to the desktop's LAN address on the same port.
  The desktop shows its addresses in the Tracking panel. Automatic discovery isn't built yet; the
  DNS-SD service type `_vtstrack._tcp.local.` is reserved for it.
- `TCP_NODELAY` is set on both ends — frames are small and latency-sensitive.

## Framing

Every message is:

```
+--------------------+------------------------------+
| u32 little-endian  | CBOR payload                 |
| payload length     | (length bytes)               |
+--------------------+------------------------------+
```

- Length **must not exceed 1 MiB** (`MAX_FRAME_LEN`). A larger prefix is a protocol error; the
  receiver closes the connection without allocating.
- The payload is a CBOR (RFC 8949) map. Encoders should use definite-length maps.

## Message envelope

Every payload map carries:

| key    | type   | notes                                        |
|--------|--------|----------------------------------------------|
| `v`    | uint   | protocol version — set to `1`                |
| `type` | text   | message kind (below)                         |

Unknown keys are ignored (forward compatibility). A receiver that sees a `v` it doesn't recognise
should still attempt to parse, log a warning, and continue.

## Messages: phone → desktop

### `hello` — sent once, immediately after connecting

| key           | type              | notes                                                        |
|---------------|-------------------|--------------------------------------------------------------|
| `device`      | text              | human-readable, e.g. `"Don's Pixel 7"`                       |
| `platform`    | text              | `"android"` \| `"ios"` \| `"other"`                          |
| `app_version` | text              | companion app version                                        |
| `signals`     | array of text     | which of `"face"`, `"pose"` the phone intends to send        |
| `rate_hz`     | float             | intended send rate; `0` = unspecified                        |

### `frame` — one per tracked frame

| key    | type   | notes                                                          |
|--------|--------|----------------------------------------------------------------|
| `t`    | uint   | milliseconds on the phone's **monotonic** clock (delta only — no cross-device sync) |
| `face` | map    | optional — omit the key entirely when there is no face this frame |
| `pose` | map    | optional — omit the key entirely when there is no body this frame |

`face`:

| key           | type                  | notes                                                     |
|---------------|-----------------------|-----------------------------------------------------------|
| `blendshapes` | map of text → float   | ARKit-style names (the 52 MediaPipe Face Landmarker emits) |
| `head`        | array of 4 floats     | unit quaternion `[x, y, z, w]`, see conventions below      |

`pose`:

| key         | type                       | notes                                                  |
|-------------|----------------------------|--------------------------------------------------------|
| `landmarks` | array of `[x, y, z]` floats | MediaPipe Pose Landmarker's 33 world landmarks, metres, hip-centred |

### `bye` — sent on a clean disconnect

No fields beyond the envelope. The desktop also handles an abrupt TCP close as a disconnect.

## Messages: desktop → phone

Both are advisory and occasional; a companion app may ignore them but should surface `status`.

### `status`

| key          | type  | notes                                        |
|--------------|-------|----------------------------------------------|
| `driving`    | text  | name of the avatar this phone is driving     |
| `fps`        | float | desktop render rate                          |
| `latency_ms` | float | desktop's estimate of end-to-end latency     |
| `note`       | text  | free text (e.g. `"pose ignored: model has no arms"`) |

### `config`

| key            | type          | notes                                              |
|----------------|---------------|----------------------------------------------------|
| `want_signals` | array of text | signals the desktop currently wants; empty = any   |
| `max_rate_hz`  | float         | requested upper bound on send rate; `0` = no limit |

## Coordinate & value conventions

These are the companion app's responsibility — the desktop applies user calibration on top but
does **not** try to guess handedness or axis order.

- **`head`** is a unit quaternion. Identity (`[0, 0, 0, 1]`) means the head faces the camera
  head-on. Apply **front-camera mirroring on the phone** so that turning your head to your own
  right turns the avatar the way a mirror would — this matches the desktop webcam path
  (`vts_tracking::mirror_horizontal`). Rotation axes follow the avatar's render space: +X is the
  subject's right, +Y is up, +Z is toward the camera (right-handed).
  - Android: decompose the MediaPipe `facial_transformation_matrix` to a quaternion on-device.
  - iOS: derive it from `ARFaceAnchor.transform` (already a rotation), then apply the mirror.
- **`blendshapes`** use ARKit coefficient names (`jawOpen`, `eyeBlinkLeft`, `mouthSmileRight`, …),
  range 0–1. MediaPipe's Face Landmarker already emits these names; ARKit's `blendShapes`
  dictionary keys map 1:1 after converting the enum to its string form.
- **`pose.landmarks`** must be in the same frame MediaPipe Pose Landmarker produces (world
  landmarks: metres, origin between the hips, +Y up). iOS ARKit body anchors need converting to
  this layout before sending, or send no `pose` on iOS for now.

## Versioning

- Additive changes (new optional keys, new message types) do **not** bump `v`.
- Removing/renaming a key, changing a type, or changing a coordinate convention bumps `v`.
- On a bump, the desktop supports the current and previous `v` for one release cycle where
  practical.
