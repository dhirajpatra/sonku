#!/usr/bin/env bash
# Sonku one-shot installer for Raspberry Pi OS (Bookworm, 64-bit).
# Installs everything and gets the robot ready: system packages, Python venv,
# face models, .env, Ollama + local models, and the systemd service.
# Safe to re-run: every step skips work that is already done.
# Usage: ./install_dependencies.sh   (as your normal user, not sudo)
set -euo pipefail
APP_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-$HOME/robot_env}"
ME="$(id -un)"
cd "$APP_DIR"
source ~/robot_env/bin/activate

if [ "$(id -u)" = 0 ]; then
  echo "Run as your normal user (not sudo); the script uses sudo itself when needed."
  exit 1
fi

echo "[1/7] System packages"
sudo apt-get update
sudo apt-get install -y \
  curl python3-venv python3-pip python3-full python3-picamera2 \
  libportaudio2 portaudio19-dev alsa-utils sox libsox-fmt-mp3 libcamera-apps \
  libcap-dev libopenblas-dev \
  pipewire-pulse libspa-0.2-bluetooth pipewire-audio-client-libraries pipewire-alsa \
  bluetooth bluez libasound2-plugins \
  redis-server
sudo systemctl enable --now redis-server 2>/dev/null || echo "!! could not start redis-server (search caching still works in memory)"
sudo systemctl enable --now bluetooth 2>/dev/null || echo "!! could not start bluetooth (needed for a Bluetooth mic/speaker)"
# PipeWire user session: Bluetooth mics/speakers only appear once these run
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
systemctl --user enable --now pipewire pipewire-pulse wireplumber 2>/dev/null \
  || echo "!! could not enable PipeWire user units; run ./scripts/bluetooth_audio.sh after install"

echo "[2/7] Python environment at $VENV"
# --system-site-packages lets the venv see apt's picamera2 / libcamera bindings
[ -d "$VENV" ] || python3 -m venv --system-site-packages "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install -r requirements.txt

echo "[3/7] Face models"
"$VENV/bin/python" scripts/download_models.py || echo "!! download the face models manually (see README)"

echo "[4/7] Configuration"
if [ ! -f .env ]; then
  cp .env.example .env
  chmod 600 .env
  echo "Created .env - set ADMIN_PASSWORD and MODEL_API_KEY in it (nano .env)."
fi

echo "[5/7] Ollama (local LLM fallback)"
if ! command -v ollama >/dev/null; then
  echo "Installing Ollama..."
  curl -fsSL https://ollama.com/install.sh | sh
fi
sudo systemctl enable --now ollama 2>/dev/null || echo "!! could not start ollama via systemd; start it, then re-run this script"
for i in $(seq 1 6); do
  if curl -fsS -m 2 http://localhost:11434/api/tags >/dev/null 2>&1; then break; fi
  if [ "$i" = 6 ]; then echo "!! ollama API still not up; check: systemctl status ollama"; else sleep 5; fi
done
OLLAMA_MODEL="$(grep -E '^OLLAMA_MODEL=' .env | cut -d= -f2-)"
DECISION_MODEL="$(grep -E '^DECISION_MODEL=' .env | cut -d= -f2-)"
if [ -n "$OLLAMA_MODEL" ]; then ollama pull "$OLLAMA_MODEL" || echo "!! ollama pull $OLLAMA_MODEL failed"; fi
if [ -n "$DECISION_MODEL" ]; then ollama pull "$DECISION_MODEL" || echo "!! ollama pull $DECISION_MODEL failed"; fi

echo "[6/7] systemd service"
sed -e "s#@USER@#$ME#g" -e "s#@APP_DIR@#$APP_DIR#g" -e "s#@VENV@#$VENV#g" -e "s#@UID@#$(id -u)#g" \
  "$APP_DIR/systemd/sonku.service" | sudo tee /etc/systemd/system/sonku.service >/dev/null
if systemctl list-unit-files | grep -q '^tabletop-robot.service'; then
  echo "Disabling old tabletop-robot.service"
  sudo systemctl disable --now tabletop-robot.service || true
fi
if pgrep -f robot_main.py >/dev/null; then
  echo "Stopping leftover old program (robot_main.py)"
  pkill -f robot_main.py || true
fi
sudo loginctl enable-linger "$ME" || true  # service must reach your PipeWire session for Bluetooth audio
systemctl --user restart wireplumber pipewire pipewire-pulse 2>/dev/null || true  # pick up fresh Bluetooth/MediaSession state
command -v pactl >/dev/null && pactl set-sink-volume @DEFAULT_SINK@ 100% 2>/dev/null || true
command -v pactl >/dev/null && pactl set-source-volume @DEFAULT_SOURCE@ 100% 2>/dev/null || true
# If you use a Bluetooth headset, pair + trust it once so it reconnects at boot:
#   ./scripts/bluetooth_audio.sh <MAC>   (or: bluetoothctl -> power on, scan on, pair <MAC>, trust <MAC>, connect <MAC>)
sudo systemctl daemon-reload
sudo systemctl enable sonku.service
sudo systemctl restart sonku.service

echo "[7/7] Checks"
"$VENV/bin/python" scripts/check_install.py || true
echo
echo "Done. Next steps:"
echo "  1. nano .env   (ADMIN_PASSWORD, MODEL_API_KEY, AUDIO_* , FAMILY_PIN)"
echo "  2. $VENV/bin/python scripts/diagnose.py all"
echo "  3. Admin panel: http://$(hostname -I | awk '{print $1}'):$(grep -E '^WEB_PORT=' .env | cut -d= -f2-)"
echo "  4. Follow the log: ./logs.sh"
