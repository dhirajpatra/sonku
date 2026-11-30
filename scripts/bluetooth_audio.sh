#!/usr/bin/env bash
# Bluetooth mic + speaker setup for Sonku (Raspberry Pi OS Bookworm).
# Brings up the PipeWire user session, enables linger + bluetooth, and pairs/trusts a headset.
# Safe to re-run. Run as your normal user (not sudo); sudo is used only where needed.
# Usage:
#   ./scripts/bluetooth_audio.sh              # setup + show devices
#   ./scripts/bluetooth_audio.sh AA:BB:CC:DD:EE:FF   # setup + pair/trust/connect that MAC
#   ./scripts/bluetooth_audio.sh --restart     # also restart the PipeWire user units (repairs stuck audio)
set -euo pipefail
ME="$(id -un)"
UID_NUM="$(id -u)"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$UID_NUM}"

MAC=""
RESTART=false
for arg in "$@"; do
  case "$arg" in
    --restart) RESTART=true ;;
    --help|-h)
      sed -n '2,8p' "$0" | sed 's/^# //;s/^#//'
      echo "Interactive pairing: bluetoothctl  (then: power on, agent on, default-agent, scan on, pair MAC, trust MAC, connect MAC)"
      exit 0 ;;
    *) MAC="$arg" ;;
  esac
done

say() { echo "$1"; }
warn() { echo "!! $1"; }

if [ -n "$MAC" ] && [[ ! "$MAC" =~ ^([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}$ ]]; then
  warn "not a MAC address: $MAC (expected AA:BB:CC:DD:EE:FF)"
  exit 1
fi

# 1. Linger: keeps the user's PipeWire session alive so sonku.service sees Bluetooth audio at boot.
if loginctl show-user "$ME" 2>/dev/null | grep -q 'Linger=yes'; then
  say "linger already enabled for $ME"
else
  sudo loginctl enable-linger "$ME" && say "linger enabled for $ME" || warn "could not enable linger"
fi

# 2. System bluetooth service.
if command -v bluetoothctl >/dev/null; then
  sudo systemctl enable --now bluetooth 2>/dev/null && say "bluetooth service running" || warn "could not start bluetooth service"
else
  warn "bluetoothctl not found: sudo apt install bluetooth bluez"
fi

# 3. PipeWire user units (mic + speaker only appear once these run).
if systemctl --user enable --now pipewire pipewire-pulse wireplumber 2>/dev/null; then
  say "pipewire pipewire-pulse wireplumber enabled"
else
  warn "could not enable PipeWire user units (are you on the Pi with systemd --user?)"
fi

if [ "$RESTART" = true ]; then
  systemctl --user restart wireplumber pipewire pipewire-pulse 2>/dev/null \
    && say "pipewire user units restarted" \
    || warn "pipewire restart failed"
  sleep 2
fi

# 4. Pair / trust / connect a headset when a MAC is given; otherwise print how.
if [ -n "$MAC" ]; then
  if ! command -v bluetoothctl >/dev/null; then
    warn "bluetoothctl missing, cannot pair $MAC"
  else
    say "pairing $MAC ..."
    bluetoothctl power on >/dev/null 2>&1 || true
    bluetoothctl agent on >/dev/null 2>&1 || true
    bluetoothctl default-agent >/dev/null 2>&1 || true
    bluetoothctl trust "$MAC" || warn "trust $MAC failed"
    bluetoothctl pair "$MAC" || warn "pair $MAC failed (put the headset in pairing mode and retry)"
    bluetoothctl connect "$MAC" || warn "connect $MAC failed"
    sleep 2
  fi
else
  echo "To pair a new headset, put it in pairing mode and run:"
  echo "  bluetoothctl   # then: power on, agent on, default-agent, scan on, pair <MAC>, trust <MAC>, connect <MAC>"
  echo "or in one step:  ./scripts/bluetooth_audio.sh <MAC>"
fi

# 5. Status: show what PipeWire sees now.
echo "---"
if command -v pactl >/dev/null; then
  echo "sources (microphones):"
  pactl list short sources 2>/dev/null || warn "pactl sources failed"
  echo "sinks (speakers):"
  pactl list short sinks 2>/dev/null || warn "pactl sinks failed"
  if pactl list short sources 2>/dev/null | grep -qi bluez; then
    say "Bluetooth microphone visible"
  else
    echo "No bluez source yet: the headset may be in music (A2DP) mode, which hides the mic."
    echo "Switch it to headset (HSP/HFP) mode, or run with --restart and reconnect."
  fi
else
  warn "pactl not found: sudo apt install pipewire-pulse"
fi
