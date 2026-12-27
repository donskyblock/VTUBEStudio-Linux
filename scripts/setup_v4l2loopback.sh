#!/usr/bin/env bash
# One-time setup for the OBS-visible virtual camera device (Milestone 5).
#
# This needs a real kernel module (v4l2loopback) loaded system-wide, which the app itself is
# NOT allowed to do on your behalf - installing a package and loading a kernel module are
# privileged, system-affecting actions, unlike everything else this project sets up (which stays
# inside this repo or a local venv). Run this script yourself, with sudo:
#
#   sudo scripts/setup_v4l2loopback.sh
#
# Idempotent: safe to re-run (e.g. after a kernel update rebuilds the dkms module).
#
# What it does:
#   1. Installs the v4l2loopback module with pacman, apt or dnf (from RPM Fusion), built for the
#      kernel you're running.
#   2. Loads the module with fixed parameters so the device is predictable across reboots:
#      video_nr=42 (so it shows up as /dev/video42, unlikely to collide with a real webcam),
#      card_label="VTube Studio Linux" (what OBS will show in its source list),
#      exclusive_caps=1 (needed for most consumers, OBS/Chrome included, to recognize it as a
#      capture device at all rather than refusing to list it).
#   3. Writes /etc/modprobe.d and /etc/modules-load.d entries so the same device comes back with
#      the same parameters on every subsequent boot, without needing to re-run this script.
#
# vts-vcam (the Rust side) only ever *writes* to the resulting /dev/video42 - it never creates,
# deletes, or reconfigures the device itself.
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "This needs root (it installs a package and loads a kernel module)." >&2
  echo "Re-run as: sudo $0" >&2
  exit 1
fi

VIDEO_NR=42
CARD_LABEL="VTube Studio Linux"
DEVICE_PATH="/dev/video${VIDEO_NR}"

if modinfo v4l2loopback >/dev/null 2>&1; then
  echo "v4l2loopback already installed."
elif command -v pacman >/dev/null; then
  echo "Installing v4l2loopback-dkms..."
  pacman -S --needed --noconfirm v4l2loopback-dkms
elif command -v apt-get >/dev/null; then
  echo "Installing v4l2loopback-dkms..."
  apt-get install -y v4l2loopback-dkms "linux-headers-$(uname -r)"
elif command -v dnf >/dev/null; then
  if ! dnf -q list --available akmod-v4l2loopback >/dev/null 2>&1; then
    echo "Fedora ships v4l2loopback through RPM Fusion, which isn't enabled here." >&2
    echo "Enable the free repository (https://rpmfusion.org/Configuration), then re-run this script." >&2
    exit 1
  fi
  echo "Installing akmod-v4l2loopback and building it for the running kernel..."
  dnf install -y akmod-v4l2loopback "kernel-devel-$(uname -r)"
  akmods --force --kernels "$(uname -r)"
else
  echo "Don't know this distribution. Install the v4l2loopback kernel module, then re-run this script." >&2
  exit 1
fi

if lsmod | grep -q '^v4l2loopback'; then
  if [ -e "$DEVICE_PATH" ]; then
    echo "v4l2loopback is already loaded and $DEVICE_PATH exists - nothing to do."
    echo "(If it's using different parameters than this script sets, run 'rmmod v4l2loopback' first, then re-run this script.)"
  else
    echo "v4l2loopback is loaded but not with video_nr=$VIDEO_NR." >&2
    echo "Run 'rmmod v4l2loopback' (this fails if anything currently has a loopback device open) and re-run this script." >&2
    exit 1
  fi
else
  echo "Loading v4l2loopback (video_nr=$VIDEO_NR, card_label=\"$CARD_LABEL\", exclusive_caps=1)..."
  modprobe v4l2loopback video_nr="$VIDEO_NR" card_label="$CARD_LABEL" exclusive_caps=1
fi

echo "Writing /etc/modprobe.d and /etc/modules-load.d entries for persistence across reboots..."
cat > /etc/modprobe.d/vts-vcam.conf <<EOF
options v4l2loopback video_nr=$VIDEO_NR card_label="$CARD_LABEL" exclusive_caps=1
EOF
cat > /etc/modules-load.d/vts-vcam.conf <<EOF
v4l2loopback
EOF

if [ -e "$DEVICE_PATH" ]; then
  echo "Done. $DEVICE_PATH is ready - point vts-app's virtual camera output at it, and add"
  echo "\"$CARD_LABEL\" as a Video Capture Device source in OBS."
else
  echo "Module loaded, but $DEVICE_PATH doesn't exist yet - check 'dmesg | tail' for errors." >&2
  exit 1
fi
