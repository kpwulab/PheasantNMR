#!/usr/bin/env bash
# "Pheasant NMR.app" for an installed Pheasant NMR environment on macOS (2026-12-14). Double-click: if Pheasant NMR already runs on this computer (port 8765) the
# page opens; otherwise Pheasant NMR starts in a new Terminal window (it opens the page itself; close that window or press Ctrl-C there to stop it).
#
#   mac_app.sh [--prefix DIR] [--dest DIR]
#
#   --prefix DIR   the environment (default ~/.venvs/pheasant)
#   --dest DIR     where the app goes (default ~/Applications: Launchpad, Spotlight and the Dock find it there)
#
# Run by install_mac.sh; can be run on its own (again at any time: the app is made new). To remove: delete the app.
set -euo pipefail

PREFIX="$HOME/.venvs/pheasant"
DEST="$HOME/Applications"
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2 ;;
    --dest) DEST="$2"; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

if [ "$(uname -s)" != "Darwin" ] && [ -z "${PHEASANT_INSTALL_ANY_OS:-}" ]; then
  die "this script is for macOS"
fi
VPY="$PREFIX/bin/python"
[ -x "$VPY" ] || die "no environment at $PREFIX (install Pheasant NMR first: install_mac.sh)"
"$VPY" -c 'import pheasant_nmr' 2>/dev/null || die "Pheasant NMR is not installed in $PREFIX"

APP="$DEST/Pheasant NMR.app"
mkdir -p "$DEST"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

# the script Terminal runs (a .command file opens in Terminal by itself: no permission to control Terminal is needed)
CMD="$APP/Contents/Resources/pheasant.command"
cat > "$CMD" <<EOF
#!/bin/bash
# opened by Pheasant NMR.app: Pheasant NMR runs in this window; close it or press Ctrl-C to stop Pheasant NMR
exec "$VPY" -m pheasant_nmr.cli
EOF
chmod 755 "$CMD"

# the program of the app
cat > "$APP/Contents/MacOS/PheasantNMR" <<'EOF'
#!/bin/bash
# the app can be moved: its Terminal script is found next to this program
RES="$(cd "$(dirname "$0")/../Resources" && pwd)"
if /usr/bin/curl -s -m 2 -o /dev/null "http://127.0.0.1:8765/api/info"; then
  /usr/bin/open "http://127.0.0.1:8765/"
else
  /usr/bin/open -a Terminal "$RES/pheasant.command"
fi
EOF
chmod 755 "$APP/Contents/MacOS/PheasantNMR"

VER=$("$VPY" -c 'import pheasant_nmr; print(pheasant_nmr.__version__)')
cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Pheasant NMR</string>
  <key>CFBundleDisplayName</key><string>Pheasant NMR</string>
  <key>CFBundleIdentifier</key><string>org.pheasant-nmr.launcher</string>
  <key>CFBundleVersion</key><string>$VER</string>
  <key>CFBundleShortVersionString</key><string>$VER</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>PheasantNMR</string>
  <key>CFBundleIconFile</key><string>pheasant</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
</dict>
</plist>
EOF

# the icon, from the package's mark (sips and iconutil come with macOS)
PNG=$("$VPY" -c 'import os, pheasant_nmr; print(os.path.join(os.path.dirname(pheasant_nmr.__file__), "assets", "mark.png"))')
if [ -f "$PNG" ] && command -v sips >/dev/null 2>&1 && command -v iconutil >/dev/null 2>&1; then
  SET="$(mktemp -d)/pheasant.iconset"
  mkdir -p "$SET"
  for s in 16 32 64 128 256; do
    sips -z $s $s "$PNG" --out "$SET/icon_${s}x${s}.png" >/dev/null
  done
  cp "$SET/icon_32x32.png" "$SET/icon_16x16@2x.png"
  cp "$SET/icon_64x64.png" "$SET/icon_32x32@2x.png"
  cp "$SET/icon_256x256.png" "$SET/icon_128x128@2x.png"
  rm -f "$SET/icon_64x64.png"
  iconutil -c icns "$SET" -o "$APP/Contents/Resources/pheasant.icns" || echo "note: no icon (iconutil failed)"
  rm -rf "$(dirname "$SET")"
else
  echo "note: no icon (sips / iconutil not found)"
fi
touch "$APP"
echo "app: $APP (double-click it, or find \"Pheasant NMR\" in Launchpad / Spotlight; drag it to the Dock to keep it there)"
