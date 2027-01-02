#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/bin/tinyasr-note"

if [[ ! -x "$BIN" ]]; then
  echo "error: $BIN not found. Run scripts/build-and-deploy.sh first." >&2
  exit 1
fi

mkdir -p "$HOME/.config/systemd/user" "$HOME/.local/share/applications" "$HOME/Documents/meeting-notes"

cat > "$HOME/.config/systemd/user/tinyasr-note.service" <<EOF
[Unit]
Description=tinyasr-note meeting bridge (low-memory Go daemon)
After=graphical-session.target pipewire.service sound.target

[Service]
Type=simple
ExecStart=$BIN serve
Restart=on-failure
RestartSec=3
MemoryMax=128M

[Install]
WantedBy=default.target
EOF

systemctl --user import-environment DISPLAY WAYLAND_DISPLAY DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR 2>/dev/null || true

cat > "$HOME/.local/share/applications/tinyasr-record.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=TinyASR Toggle Record
Comment=Start or stop meeting recording on PC + Mi A2
Exec=$BIN toggle
Icon=media-record
Terminal=false
Categories=AudioVideo;Utility;
EOF

cat > "$HOME/.local/share/applications/tinyasr-ui.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=TinyASR Note UI
Comment=Open meeting notes, live transcript, and LLM summary UI
Exec=xdg-open http://127.0.0.1:8765
Icon=text-editor
Terminal=false
Categories=AudioVideo;Utility;
EOF

systemctl --user daemon-reload
systemctl --user enable --now tinyasr-note.service

echo ""
echo "Installed and started tinyasr-note.service"
echo "  Control UI: http://127.0.0.1:8765"
echo "  Live view:  http://127.0.0.1:8765/live"
echo "  Toggle CLI: $BIN toggle"
echo "  Notes dir:  $HOME/Documents/meeting-notes"
echo ""
echo "Optional GNOME hotkey (Super+Shift+R):"
echo "  Open Settings -> Keyboard -> View and Customize Shortcuts -> Custom Shortcuts"
echo "  Name:    TinyASR Toggle Record"
echo "  Command: $BIN toggle"
echo "  Key:     Super+Shift+R"
