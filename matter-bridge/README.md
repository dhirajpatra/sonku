# Sonku Matter bridge

Makes Sonku itself appear in the Google Home app as two Matter devices:

| Google Home shows | Controls in Sonku |
|---|---|
| **Sonku Speaker** volume slider | voice volume 0–100% |
| **Sonku Speaker** mute | pause / resume listening |
| **Sonku Robot** on/off | resume / pause listening |

State syncs both ways (app → Sonku instantly, Sonku → app every 10 s).

## Run

```bash
npm install
npm run check   # validate + print pairing code (no networking)
npm start       # serve Matter on :5541, health on 127.0.0.1:5542
npm test        # unit tests (node --test)
```

Env: `SONKU_URL` (default `http://127.0.0.1:8000`), `SONKU_USER`, `SONKU_PASS`,
`MATTER_PORT` (5541), `HEALTH_PORT` (5542), `PASSCODE`, `DISCRIMINATOR`
(first run only — then persisted). Flags: `--storage-path`, `--no-ble`, `--check`,
`--storage-clear` (factory reset: new codes, fabrics forgotten).

Pairing codes also land in `pairing.json` + `pairing.png` for the admin panel.

## Phone flow

Google Home → **+ Add → Matter device** → scan the Home tab QR (Bluetooth on,
same Wi-Fi) or type the manual code. First run needs Bluetooth on the Pi
(`sudo setcap 'cap_net_raw,cap_net_admin+eip' $(readlink -f $(which node))`)
and IPv6 on the LAN; without an adapter the bridge still runs and pairs by
manual code over the LAN.

Uses Matter's test vendor ID: fine for personal use, not certified (the
Works with Google Home badge needs CSA certification).
