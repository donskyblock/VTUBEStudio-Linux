#!/usr/bin/env bash
#
# VTube Studio for Linux installer.
#
#   curl -fsSL https://vtube.donsb.xyz/get | bash
#
# 1. Checks for the tools it needs and names the packages for anything missing.
# 2. Puts the source in ~/.local/share/vtube-studio-linux (or updates it).
# 3. Builds it with `cargo build --release`.
# 4. Adds a `vtube-studio` command, an icon and an app menu entry for your user.
#
# Nothing here uses sudo or writes outside your home folder. Run it again to update.
# `--uninstall` removes everything except avatars you imported.

set -euo pipefail

REPO="https://github.com/donskyblock/VTUBEStudio-Linux.git"
BRANCH="main"
MIN_RUST="1.95"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
SRC_DIR="$DATA/vtube-studio-linux"
BIN_DIR="$HOME/.local/bin"
BIN="$BIN_DIR/vtube-studio"
DESKTOP="$DATA/applications/vtube-studio.desktop"
ICON="$DATA/icons/hicolor/scalable/apps/vtube-studio.svg"

if [ -t 1 ]; then R=$'\033[0m' PINK=$'\033[38;5;211m' TEAL=$'\033[38;5;79m' GOLD=$'\033[38;5;215m'
else R="" PINK="" TEAL="" GOLD=""; fi
say()  { printf '%s\n' "${PINK}::${R} $*"; }
ok()   { printf '%s\n' "${TEAL}ok${R} $*"; }
warn() { printf '%s\n' "${GOLD}!!${R} $*" >&2; }
die()  { printf '%s\n' "${GOLD}xx${R} $*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# hint "apt packages" "dnf packages" "pacman packages"
hint() {
  if   have apt-get; then echo "     sudo apt install $1" >&2
  elif have dnf;     then echo "     sudo dnf install $2" >&2
  elif have pacman;  then echo "     sudo pacman -S $3" >&2
  else                    echo "     install: $1" >&2
  fi
}

refresh_menus() {
  if have update-desktop-database; then update-desktop-database "$DATA/applications" 2>/dev/null || true; fi
  if have gtk-update-icon-cache; then gtk-update-icon-cache -qtf "$DATA/icons/hicolor" 2>/dev/null || true; fi
}

uninstall() {
  say "Removing VTube Studio for Linux"
  rm -f "$BIN" "$DESKTOP" "$ICON"
  if [ -d "$SRC_DIR" ]; then
    if [ -n "$(find "$SRC_DIR/models/avatars" -maxdepth 1 -type f 2>/dev/null | head -n 1)" ]; then
      find "$SRC_DIR" -mindepth 1 -maxdepth 1 ! -name models -exec rm -rf {} +
      find "$SRC_DIR/models" -mindepth 1 -maxdepth 1 ! -name avatars -exec rm -rf {} +
      ok "Kept your imported avatars in $SRC_DIR/models/avatars"
    else
      rm -rf "$SRC_DIR"
    fi
  fi
  refresh_menus
  ok "Removed. Your settings are still in ${XDG_CONFIG_HOME:-$HOME/.config}/vts-studio,"
  ok "and the v4l2loopback module is untouched if you installed it."
}

has_libclang() {
  [ -n "${LIBCLANG_PATH:-}" ] && return 0
  if have ldconfig && [ -n "$(ldconfig -p 2>/dev/null | grep 'libclang[-.0-9]*\.so' || true)" ]; then return 0; fi
  if have llvm-config && ls "$(llvm-config --libdir)"/libclang*.so* >/dev/null 2>&1; then return 0; fi
  local f
  for f in /usr/lib{,64}/libclang*.so* /usr/lib{,64}/llvm*/lib{,64}/libclang*.so* /usr/lib/*-linux-gnu/libclang*.so*; do
    [ -e "$f" ] && return 0
  done
  return 1
}

check_tools() {
  local missing=0 lib libs="" rust

  if ! have git; then warn "git is missing."; hint git git git; missing=1; fi
  if ! have cc; then warn "A C compiler is missing."; hint build-essential gcc base-devel; missing=1; fi

  if ! have cargo; then
    warn "Rust is missing. Get it from https://rustup.rs"
    missing=1
  else
    rust="$(cargo --version | cut -d' ' -f2)"
    if [ "$(printf '%s\n' "$MIN_RUST" "$rust" | sort -V | head -n 1)" != "$MIN_RUST" ]; then
      warn "Rust $rust is too old, this needs $MIN_RUST or newer. Run: rustup update stable"
      warn "(or get rustup from https://rustup.rs if your distribution's Rust is older)"
      missing=1
    fi
  fi

  if ! have pkg-config; then
    warn "pkg-config is missing."; hint pkg-config pkgconf-pkg-config pkgconf; missing=1
  else
    for lib in libavformat libavcodec libavutil libswscale; do
      pkg-config --exists "$lib" || libs="$libs $lib"
    done
    if [ -n "$libs" ]; then
      warn "FFmpeg development files are missing:$libs"
      hint "libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libavfilter-dev libavdevice-dev" ffmpeg-free-devel ffmpeg
      missing=1
    fi
  fi

  if ! has_libclang; then
    warn "libclang is missing (it generates the FFmpeg and camera bindings)."
    hint "clang libclang-dev" clang-devel clang; missing=1
  fi
  if ! have glslc; then warn "glslc is missing (it compiles the shaders)."; hint glslc glslc shaderc; missing=1; fi

  # Needed to run, not to build.
  if have ldconfig && [ -z "$(ldconfig -p 2>/dev/null | grep 'libvulkan\.so\.1' || true)" ]; then
    warn "No Vulkan loader found. It builds without one, but you need one to run it."
    hint "libvulkan1 mesa-vulkan-drivers" "vulkan-loader mesa-vulkan-drivers" vulkan-icd-loader
  fi

  if [ "$missing" -ne 0 ]; then die "Install what's listed above, then run this again."; fi
}

fetch_source() {
  mkdir -p "$SRC_DIR"
  cd "$SRC_DIR"
  if [ -d .git ]; then say "Updating $SRC_DIR"; else say "Downloading into $SRC_DIR"; git init -q; fi
  # Older installs still point at a server that no longer answers.
  git remote set-url origin "$REPO" 2>/dev/null || git remote add origin "$REPO"
  git fetch -q --depth 1 origin "$BRANCH"
  if git rev-parse -q --verify HEAD >/dev/null && [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    git -c user.name=installer -c user.email=installer@localhost stash push -q
    warn "You had changed some files. They're saved: run 'git stash pop' in $SRC_DIR to get them back."
  fi
  git reset -q --hard FETCH_HEAD
}

install_files() {
  mkdir -p "$BIN_DIR" "$(dirname "$DESKTOP")" "$(dirname "$ICON")"
  # The app finds models/ and assets/ relative to where it starts.
  cat > "$BIN" <<EOF
#!/bin/sh
cd "$SRC_DIR" || exit 1
exec ./target/release/vts-app "\$@"
EOF
  chmod +x "$BIN"
  cat > "$ICON" <<'EOF'
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128"><defs><linearGradient id="g" y1=".3" x2="1" y2=".7"><stop stop-color="#ff5c8a"/><stop offset="1" stop-color="#9a6bff"/></linearGradient></defs><rect width="128" height="128" rx="30" fill="#17112a"/><circle cx="62" cy="67" r="30" fill="none" stroke="url(#g)" stroke-width="12"/><circle cx="91" cy="37" r="10" fill="#46e0cf"/></svg>
EOF
  cat > "$DESKTOP" <<EOF
[Desktop Entry]
Type=Application
Name=VTube Studio (Linux)
GenericName=VTuber Studio
Comment=Turn your webcam into a 3D avatar
Exec=$BIN
Icon=vtube-studio
Terminal=false
Categories=AudioVideo;Video;Recorder;
Keywords=vtuber;avatar;webcam;tracking;streaming;
StartupWMClass=vts-app
EOF
  refresh_menus
}

main() {
  case "${1:-}" in
    --uninstall) uninstall; return ;;
    "") ;;
    *) die "Unknown option: $1 (the only one is --uninstall)" ;;
  esac
  [ "$(uname -s)" = Linux ] || die "This is a Linux app."
  check_tools
  fetch_source
  say "Building. The first time takes a few minutes."
  cargo build --release --locked -p vts-app
  [ -x target/release/vts-app ] || die "The build finished without producing the app."
  install_files

  printf '\n'
  ok "Installed. Start it from your app menu, or run: vtube-studio"
  case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) warn "$BIN_DIR isn't on your PATH, so the command needs its full path: $BIN" ;;
  esac
  printf '\n'
  say "Two optional extras, once each:"
  echo "   Webcam tracking:  $SRC_DIR/scripts/setup_mediapipe.sh"
  echo "   Virtual camera:   sudo $SRC_DIR/scripts/setup_v4l2loopback.sh"
  echo "   Guide:            https://vtube.donsb.xyz/docs/"
}

# Everything runs from here, so a download that stops halfway does nothing.
main "$@"
