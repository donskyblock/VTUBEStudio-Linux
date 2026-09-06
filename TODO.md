# TODO List: 

- [x] Fix the Arm up position to look more natural

- [x] Fix Inverted Head movement [Vertically not horizontally]

- [ ] Phone-as-tracking-source (Android/iOS companion apps) + desktop UI overhaul + mobile UI
      -- plan: ~/.claude/plans/phone-tracking-ui-overhaul.md
      - [x] vts-net crate (CBOR protocol, PhoneLink listener, adb tunnel) + mock_phone example
      - [x] wire into vts-app: TrackingSource selector, TrackingCalibration, Phone UI panel
            (run `VTS_TRACKING=phone` for headless testing with the mock)
      - [x] desktop UI overhaul (tabbed window, theme, status pills) + config persistence
            (settings saved to ~/.config/vts-studio/config.toml)
      - [x] scene presets + avatar library list (delete/switch) + Wi-Fi IP hint in Phone tab
      - [x] avatar thumbnails (rendered on first load, cached in models/avatars/.thumbnails/)
      - [x] body-follows-head + idle breathing/sway (BodyDynamics, "Body motion" panel)
      - [ ] mDNS discovery for Wi-Fi
      - [ ] embedded font
      - [ ] Android companion app (separate repo - needs Android toolchain, not available here)
      - [ ] iOS companion app (separate repo - needs Xcode, not available here)

- [x] Write Clean & Usable documentation (README.md + docs/user-guide.md + docs/phone-protocol.md)

- [x] Add better error handelling (startup failures now surface a clear message + exit code
      instead of a panic; App::fatal_error / try_resume)
      - [x] GPU device-lost mid-session: was spinning forever logging the same Vulkan error
            60x/s. Now: log the first few, then after ~1s of sustained failure exit cleanly
            with a "GPU stopped responding / check driver" message (App::render_stall,
            RENDER_STALL_LIMIT). Full device recreation would be nicer but is future work.

- [x] Improve usability of the UI To osme degree (tabbed panel, theming, calibration, presets)

- [ ] Prepare final step for release