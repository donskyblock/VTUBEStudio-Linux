# VTube Studio for Linux: launch video

**What it is:** a native Linux app that turns you into a 3D avatar and hands the result to OBS, Discord
or a browser as a normal webcam.
**For:** Linux users who want to VTube without Wine or a second machine.
**Angle:** the avatar introduces itself as your webcam. The joke is also the feature.
**Hook (first 2 s):** a face fills the frame, opens its eyes: "Hi. I'm your webcam now."
**Tone:** default (punchy, playful, clean). 22 s, 1920x1080, 60 fps, 120 BPM, one beat = 0.5 s.
**Identity:** the app's own: plum surfaces, pink #ff5c8a to violet #9a6bff, teal #46e0cf for live;
Unbounded, Figtree, JetBrains Mono.

| Time | Scene | On screen |
|---|---|---|
| 0-2 | Hook | The app's stage, zoomed until only the avatar shows. "Hi. I'm your webcam now." |
| 2-5 | Reveal | Pull out: the avatar was inside the app. "VTubing, native on Linux." |
| 5-9 | Tracking | Cursor opens Tracking. Face gauge, meters and avatar move together. "It copies your face." |
| 9-12 | Scene | A backdrop per beat. "Change the scene mid-stream." |
| 12-14 | Go live | Click. The stage gets its teal ring. "Go live." |
| 14-17 | Pay-off | A camera menu with "VTube Studio Linux" picked. "Other apps just see a webcam." |
| 17-22 | Outro | Avatar, hand up. Name, install line, vtube.donsb.xyz. |

**What's real:** scenes 0-14 are the actual app, rendered by `vts-app --capture`, one unbroken take. The
face signals are scripted instead of coming from someone's camera, and the live flag is set by the
script because the render has no loopback device. The camera menu at 14 s is a neutral illustration;
the picture in it is the app's stage.

**Not claimed:** Live2D, phone apps, Windows or macOS.
