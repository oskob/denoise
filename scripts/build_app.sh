#!/bin/bash
# Builds Denoise.app (release) into ./build
set -euo pipefail
cd "$(dirname "$0")/.."
swift build -c release --product NeatDenoise
swift build -c release --product dncli
BIN="$(swift build -c release --show-bin-path)"
APP="build/Denoise.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/NeatDenoise" "$APP/Contents/MacOS/Denoise"
cp "$BIN/dncli" build/dncli
# app icon (regenerate with: swiftc -O scripts/make_icon.swift -o build/mkicon, then iconutil; see README)
[ -f Resources/AppIcon.icns ] && cp Resources/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"
# Neural Detail model builder (run by the app to build the model from HYPIR's published weights)
cp scripts/neural/convert_hypir.py scripts/neural/requirements.txt "$APP/Contents/Resources/"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Denoise</string>
  <key>CFBundleDisplayName</key><string>Denoise</string>
  <key>CFBundleIdentifier</key><string>local.denoise.app</string>
  <key>CFBundleExecutable</key><string>Denoise</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
  <key>CFBundleDocumentTypes</key>
  <array>
    <dict>
      <key>CFBundleTypeRole</key><string>Viewer</string>
      <key>LSItemContentTypes</key><array><string>public.movie</string></array>
    </dict>
  </array>
</dict>
</plist>
PLIST
codesign --force --sign - "$APP" >/dev/null 2>&1 || true
echo "Built $APP"
