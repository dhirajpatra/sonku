# Sonku — tabletop conversational robot (Raspberry Pi 5)

A voice robot that recognises faces, greets people it knows without a wake word, waits for
"sonku" / "hi sonku" for everyone else, and talks in 11 Indian languages. Includes a web
admin panel to see and delete what it remembers.

```
camera ─► presence watcher ─► face match (YuNet + SFace) ─┐
mic ─► VAD ─► speech-to-text ─► orchestrator ◄────────────┘
                                   │  decision rules/0.8B model (needs camera? name?)
                                   ▼
          Meta API ──(fail/timeout)──► Ollama qwen3.5:2b ─► sentence chunks ─► gTTS ─► speaker
                                   │
                          SQLite memory (people, face templates, chats)  ◄── FastAPI admin panel :8000
```

## Layout
| Path | Purpose |
|---|---|
| `app/core/` | `orchestrator.py` (conversation logic), `intents.py` (wake word, yes/no, names), `maintenance.py` (memory limit, compression) |
| `app/vision/` | camera, face engine, presence watcher |
| `app/audio/` | microphone + VAD, speech-to-text backends, gTTS speech |
| `app/llm/` | Meta client, Ollama client, router with fallback, decision helper |
| `app/memory/store.py` | SQLite storage |
| `app/cloud/gdrive.py` | optional Google Drive backup (OAuth + upload, `requests` only) |
| `app/smarthome/` | Cast TVs/speakers + Hue + Matter: voice commands, admin Home tab, Google-side webhook |
| `app/automation/` | routines: time/presence triggers, device/speech/HTTP actions |
| `app/safety/` | smoke/CO alarm + glass-break listening, alerts, safety report |
| `matter-bridge/` | Node.js sidecar: Sonku itself as Matter Speaker + Robot switch (BLE pairing, Google Home app) |
| `app/web/` | admin API (`server.py`) and page (`static/index.html`) |
| `scripts/` | `download_models.py`, `diagnose.py`, `check_install.py`, `bluetooth_audio.sh` (Bluetooth mic/speaker setup), `install_mithi.sh` (optional local TTS) |
| `systemd/sonku.service` | service template |
| `tests/` | `pytest` suite (no hardware needed) |

## Install (on the Pi)
```bash
cd ~/sonku                       # copy this folder to the Pi first
./install_dependencies.sh        # apt packages, venv (~/robot_env), pip, face models, .env, Ollama + models, sonku.service
nano .env                        # set ADMIN_PASSWORD and MODEL_API_KEY at minimum
~/robot_env/bin/python scripts/diagnose.py all    # check camera, faces, speaker, LLMs one by one
```
`diagnose.py devices` lists audio devices; put part of the mic name in `AUDIO_INPUT_MATCH` and the
speaker (e.g. `plughw:2,0` for the Jabra) in `AUDIO_OUTPUT_DEVICE`.

## Run / stop
```bash
./start.sh          # restart service and follow the log (Ctrl+C leaves it running)
./stop.sh           # stop
./logs.sh           # follow the log
sudo systemctl enable sonku    # start on boot (install_dependencies.sh already does this)
~/robot_env/bin/python -m app  # run in the foreground for debugging (stop the service first)
```
Admin panel: `http://<pi-ip>:8000` (user `ADMIN_USER`, password `ADMIN_PASSWORD`). It is HTTP on your LAN, so do not expose the port to the internet.

## How it behaves
0. **Startup hello.** On every start Sonku tells the room it may need a few seconds per question — to understand it, search for the right answer, and remember the person and earlier conversations (`STARTUP_ANNOUNCE=false` turns it off).
1. **Known face**: greeted by name in that person's last language once recognised (usually within ~10 s of being noticed) and keeps listening, no wake word. Not greeted again within `GREET_COOLDOWN_MIN`.
2. **Unknown face**: after `UNKNOWN_CONFIRM_SEC` (3 s) in view Sonku offers to remember them (see Strangers below), or just say "sonku". It asks the name, asks permission ("may I remember your face?"), and stores face templates. Say "forget me" to delete your face and conversations. To enrol the whole household up front, say "remember my family". When the family list is full, strangers are ignored until spoken to (see Full house below).
3. **Conversation** ends after `SESSION_TIMEOUT_SEC` of silence, on "goodbye", or when the person walks away.
4. **Camera frame** goes to the LLM only when the question is about what Sonku can see.
5. **Faces are overwritten monthly**: when a person is recognised and their newest template is older than `FACE_REFRESH_DAYS` (30), a fresh one is stored and the oldest is dropped (max `FACES_PER_PERSON`). Templates not refreshed for `FACE_MAX_AGE_DAYS` (90) are deleted.
6. **Memory limit** (`MAX_MEMORY_GB`, 5): the whole `data/` folder is measured. At 80% the dashboard and log warn; at 100% the oldest conversations are deleted down to 90%. Old conversations are also compressed into a short per-person summary.

Only 128-number face templates are stored — no photos, no audio.

## Speech models
- **STT** (`STT_BACKEND`, comma-separated, tried in order): `google` (online, default), `whisper_cpp` (offline, build whisper.cpp and set `WHISPER_CPP_MODEL`), `indic` (`bodhan-ai/indic-transcribe-core`; gated model, `pip install -r requirements-indic.txt`, `hf auth login`). It is a 1.2B-parameter model: run `diagnose.py stt-bench google indic` and check the real-time factor before switching.
- **TTS**: Google gTTS (online; needs `sox`). English uses an Indian accent (`GTTS_TLD=co.in`); Hindi, Bengali, Tamil, Telugu, Kannada, Malayalam, Marathi, Gujarati and Punjabi are spoken in those languages where gTTS supports them, and the log says if one is missing (Odia may be).
- The reply language follows the language you spoke. Language is detected from script, so Latin-script speech counts as English unless the Indic STT reports otherwise.

## Tuning for speed
`diagnose.py llm` shows the time to the first sentence per backend, and every turn logs `stt_ms`, `llm_first_sentence_ms`, `first_audio_ms`, `total_ms` (also on the dashboard). Lower `FALLBACK_TIMEOUT` so a slow Meta call falls back sooner; after two failures Meta is skipped for 60 s.

## Audio devices (Bluetooth, USB headset, built-in)
Sonku asks the sound server (PipeWire) which microphones and speakers exist, ranks them by `AUDIO_PRIORITY`
(default `bluetooth,usb,other`), makes the best ones the system defaults, and re-checks every 10 s, so a Bluetooth
headset that connects later is picked up and a disconnected one is dropped. The dashboard's **Audio devices** card
shows the choice and has a *Rescan* button. `diagnose.py audio` prints the same from the shell.

### Bluetooth mic + speaker setup (on the Pi)
```bash
./scripts/bluetooth_audio.sh            # enable linger + bluetooth + PipeWire user units, show devices
./scripts/bluetooth_audio.sh <MAC>      # pair + trust + connect one headset so it reconnects at boot
./scripts/bluetooth_audio.sh --restart  # restart PipeWire user units when audio gets stuck
```
This runs the four manual steps for you:
`sudo loginctl enable-linger $USER`, `sudo systemctl enable --now bluetooth`,
`systemctl --user enable --now pipewire pipewire-pulse wireplumber`, and (with `--restart`)
`systemctl --user restart wireplumber pipewire pipewire-pulse`. Manual pairing is
`bluetoothctl` → `power on`, `agent on`, `default-agent`, `scan on`, `pair <MAC>`, `trust <MAC>`, `connect <MAC>`.
- Set `AUDIO_PRIORITY=usb,bluetooth,other` to prefer the Jabra when both are connected.
- Bluetooth microphones need the headset (HFP) profile; in music (A2DP) mode only the speaker exists and the
  microphone is taken from the next device in the list.
- The service must reach your PipeWire session: `sudo loginctl enable-linger $USER` (the installer and the
  script both do this) and keep `Environment=XDG_RUNTIME_DIR=/run/user/<uid>` (`id -u`) in `sonku.service` (the template does this).
- No sound server? Set `AUDIO_BACKEND=alsa` and use `AUDIO_INPUT_MATCH` / `AUDIO_OUTPUT_DEVICE`.
- `AUDIO_OUTPUT_VOLUME` (100) scales Sonku's voice up/down; also adjustable live in Settings.

## Admin panel quick options and Google Drive backup (optional)
The dashboard has the primary controls in one place: a **Sound** slider (speaker volume 0-100%
with a test button), **Quick options** (LLM backend, greetings, web search, proactive chat,
reply length) and a **Google Drive** summary with a one-click backup. The **Cloud** tab holds
the full Drive flow, and **Settings** holds every live option including the Drive folder name
and automatic backups. Nothing here needs a restart.
Each backup uploads three files into the Drive folder (default `Sonku`): a database snapshot
(`sonku-<date>.db`), `people-<date>.json` and `conversations-<date>.json`. Only face templates
(numbers, never photos) are inside, and Sonku uses the narrow `drive.file` scope, so it can
only see files it uploaded itself. Tokens live in `data/gdrive_token.json` (mode 600).
To connect (once):
1. In [Google Cloud Console](https://console.cloud.google.com): enable the Drive API, create an
   OAuth client (Web application), and add `http://<pi-ip>:8000/api/gdrive/callback` as an
   authorized redirect URI.
2. In the Cloud tab: paste the Client ID + secret and save, then open the Google sign-in link
   and approve. (For a "Desktop app" client, paste the code Google shows instead.)
3. Press **Backup now**. Turn on automatic backups in Settings if you want a fresh upload
   every `GDRIVE_BACKUP_INTERVAL_HOURS` (24 h). Disconnect any time; online files stay.

## Google Home + smart devices
Talk to Sonku and it controls the room — no cloud account needed, everything runs over your Wi-Fi:
Chromecasts, Google TVs and Nest speakers (`pip install pychromecast`, in `requirements.txt`) plus
Philips Hue lights (no extra package). Just say **"connect to Google Home"**: Sonku scans, saves what
it finds, and tells you. For lights say **"pair my lights"**, press the round button on the Hue bridge,
say **"done"**. The admin panel's **Home** tab does the same with buttons, per-device controls
(on/off, brightness, volume, play-a-link, announce) and renaming.
Example voice commands: "turn on the bedroom light", "set it to 50 percent", "turn off everything",
"TV volume 30", "pause the TV", "play https://…/radio.mp3 on the kitchen speaker",
"announce dinner is ready". "Open YouTube/Netflix by name" is not supported yet — play direct links.
The other direction — talking to a Google speaker and reaching Sonku ("Hey Google, ask Sonku …") —
needs a bridge, because Google routines can't call Sonku directly. The Home tab shows a webhook
(`POST /api/home/hook`, bearer token) plus a Home Assistant example: device commands run instantly,
anything else is answered by Sonku's brain. Keep it on your LAN; do not expose it to the internet.
### Matter devices (lights, plugs, switches)
Sonku is a Matter controller, so devices carrying the Works with Google Home badge can join it:
1. Start the Matter Server once on the Pi (needs Docker and IPv6 on your LAN):
   `docker run -d --name matter-server --restart=unless-stopped --network=host ghcr.io/home-assistant-libs/python-matter-server:stable`,
   and `pip install python-matter-server` in the venv.
2. Commission the device with the Google Home app on your phone first (this is the step that uses
   Bluetooth: BLE carries the pairing session and Wi-Fi credentials, then drops away — verified
   against the Matter spec: everyday control runs over IPv6 on Wi-Fi/Thread, never over BLE).
3. In the Google Home app open the device → share/link to another app → copy the 11-digit code.
4. Paste it in the Home tab's Matter card (or read it to Sonku: "pair matter …"). The device stays
   in Google Home *and* joins Sonku (standard Matter multi-admin), and Sonku drives it locally.
Supported device kinds are listed at the [Matter supported devices](https://developers.home.google.com/matter/supported-devices)
page; Sonku currently controls the light/plug/switch kinds (on/off, brightness).
### Sonku itself in the Google Home app (bridge sidecar)
The `matter-bridge/` sidecar (Node.js + matter.js) exposes Sonku as two Matter devices, so the phone app
can pair over Bluetooth and control Sonku over Wi-Fi with no cloud account:
**Sonku Speaker** (volume slider = Sonku's voice volume, mute = pause listening) and **Sonku Robot**
(on/off = resume/pause listening). State syncs both ways every 10 s. Just say "pair with Google Home"
(or "show me the pairing code") and Sonku explains the phone flow; the Home tab shows the live QR + code.
Setup (once, on the Pi):
1. Node.js 20+ and BLE build tools: `curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -`,
   `sudo apt install -y nodejs build-essential`, then allow Bluetooth access:
   `sudo setcap 'cap_net_raw,cap_net_admin+eip' $(readlink -f $(which node))`.
2. `cd matter-bridge && npm install && npm run check` — validates the setup and prints the pairing code.
3. From the repo root, install the service (then set `SONKU_PASS` to match `ADMIN_PASSWORD` in `.env`):
   `sed -e "s#@USER@#$USER#g" -e "s#@APP_DIR@#$PWD#g" systemd/matter-bridge.service | sudo tee /etc/systemd/system/matter-bridge.service`,
   `sudo systemctl daemon-reload && sudo systemctl enable --now matter-bridge`.
4. Phone (same Wi-Fi, Bluetooth on): Google Home → **+ Add → Matter device** → scan the QR in the Home tab
   (or type the manual code). The speaker and switch appear as Sonku Speaker / Sonku Robot.
Notes: the bridge uses Matter's test vendor ID — fine for personal use, but the Works with Google Home
badge needs CSA certification. Pairing codes persist across restarts (no re-pair); wipe with
`node bridge.mjs --storage-clear` (also forgets fabrics). Without a Bluetooth adapter the bridge still
runs: pair with the manual code over the LAN. It uses port 5541 (the Matter *controller* server uses
5540) and needs IPv6 on the LAN, like all Matter.

## Routines (automations)
The **Routines** tab (or API) builds automations: a trigger — daily time + weekdays, someone comes
home (camera face), everyone left (no face for `ROUTINE_AWAY_MIN`) — runs actions: device control,
speaker announcements, speech, volume, pause/resume, Drive backup, or plain HTTP calls to bridge
anything else (e.g. Home Assistant). Routines can be limited to home/away, run on demand from the
panel, or by voice ("run good night", "list my routines"). Every run is logged with its result.
## Device-state memory ("did I leave it on?")
Sonku logs every switch and brightness change it makes, plus changes it spots elsewhere (a light
flipped in the Google Home app). Ask "did I leave the bedroom light on?", "what's on?", "what's on
in the bedroom?", "when did the hall light turn on?" — lights and switches are re-read live before
answering, TVs report their player state, and stale answers say so. The Home tab shows last-known
state per device with a Check-now button.
## Safety listening (smoke/CO alarms, breaking glass)
Sonku samples the room between conversations (never its own voice) and checks every captured
utterance for Temporal-3/Temporal-4 alarm beeps (~3.2 kHz rhythm) and glass-break crashes. On a hit
it speaks a warning, logs the event, shows a red dashboard banner, and (by default) announces on
Google speakers; repeats cool down for `SAFETY_COOLDOWN_MIN`. Say "are we safe" for a 24 h report.
Honest limits: repeating alarms are reliably caught, but a single crash can fall between samples
(glass reports say "possible"), and loud claps can false-positive — there is no emergency calling.

## Behaving like a family member
- **Everyone in view.** Every face (up to `FACE_MAX_PEOPLE`, 6) is recognised each time, not just the biggest. Several known people arriving
  together get one greeting ("Hello Asha and Ravi!"); someone who arrives later is greeted alone. The language model is told who
  is in view, so it can talk to the right people. The dashboard shows "3 face(s): Asha, Ravi, 1 unknown".
- **Strangers** (`UNKNOWN_FACE_MODE`, also in Settings): `ask_photo` (default) asks "May I take your photo so I can remember
  you?", takes it on "yes", then asks the name. `capture_first` takes the photo straight away, says so, and asks the name; the
  photo is held in memory and saved only once a name is given, and dropped if they say no or give no name. `ask_name` asks who
  they are first. `wake_word` stays quiet until "sonku". An unknown face must stay in view `UNKNOWN_CONFIRM_SEC` (3 s), and after
  asking one stranger Sonku waits `UNKNOWN_PROMPT_COOLDOWN_MIN` (20 min) before asking again.
- **Family setup.** Say "remember my family" (or use Guided 3-angle capture in the admin panel): Sonku asks each person's
  name, then speaks straight / turn-left / turn-right prompts and saves one template per angle, and keeps going until you
  say there is nobody else. People enrolled earlier can gain angled views from the People tab (*Add angles*), which refuses
  if the posing face matches someone else.
- **Full house.** At `FAMILY_MAX_MEMBERS` (6, 0 for unlimited) Sonku stops approaching strangers on its own: they stay
  silent until they say the wake word, and then Sonku offers to replace one saved member's face with theirs. The swap needs
  the member's saved name plus the family security word (`FAMILY_PIN`, set in `.env` only, never in the admin panel);
  without it, replacing is refused. The old name and conversations stay, only the face templates are swapped.
- **Talking first.** After greeting someone, if they stay quiet for `PROACTIVE_IDLE_SEC` (6 s), Sonku takes a camera frame and
  says something like a family member would: what it can see (people, what they are doing or wearing, the table, the room) and a
  friendly question or offer of help, asking who an unknown person is. It is dropped if the person speaks first.
  `PROACTIVE_ENABLED=false` turns it off. These frames go to Meta like any other photo question.
- **Less waiting.** If an answer is slower than `THINKING_CUE_AFTER_SEC` (2.5 s) Sonku says "Hmm, let me think." Short casual
  turns use the lightest Meta reasoning level; real questions and photos keep `META_REASONING_EFFORT`
  (`META_ADAPTIVE_EFFORT=false` turns that off). Every turn logs `stt_ms`, `llm_first_sentence_ms`, `first_audio_ms`, `effort`.
- **Short replies, tail questions.** Every spoken reply is capped at `MAX_REPLY_SENTENCES` (3, 0 for no cap, live in Settings):
  longer answers give the most important part first and offer to continue. Replies end with a short follow-up question when
  it fits the conversation.
- **Age-aware tone.** Each person gets an age group — child, adult or senior — estimated once from the camera
  (`AGE_ESTIMATE=false` turns it off) and correctable in the People tab. Sonku talks to a young student like a caring
  parent, to an adult like a friend and guide, and to an older person like a respectful guide and guardian.

## Recognition: how faces are followed
Frames are captured at the highest resolution the camera supports (`CAMERA_HIGH_RES`, capped at `CAMERA_MAX_SIDE`, 1920),
so faces are recognised from sharp pixels; detection itself still runs on a small copy to stay fast on the Pi.
Each face in view is tracked from frame to frame and identified on its own, so several people are recognised at the same
time (`FACE_MAX_PEOPLE`, default 6). A new face is sampled every `PRESENCE_IDENTIFY_SEC` (10 s) while it is being
identified; one strong match is enough, a weaker one needs two samples that agree, and the last few frames are averaged to
smooth out blur. A known face is re-checked every `PRESENCE_VERIFY_SEC` (10 s) and a stranger
every `PRESENCE_UNKNOWN_RECHECK_SEC` (10 s), so a different person sitting in the same spot is still noticed while the Pi idles.
Faces are tried from `FACE_MIN_WIDTH_PX` (48 at 640 px wide), but a face is only called a *stranger* if it is at least
`FACE_UNKNOWN_MIN_WIDTH_PX` (70) wide, because small faces are unreliable and a known family member at the back of the room should
not be asked for a photo. Say "remember my family" (or use Guided 3-angle capture in the admin panel) to enrol each person with
straight, left and right views; quick enrolment instead stores `ENROLL_TEMPLATES` (5) templates 0.7 s apart. People enrolled
earlier can gain angled views from the People tab (*Add angles*). Further looks are learned automatically up to
`FACES_PER_PERSON` (6). With nobody in view the loop idles at `PRESENCE_INTERVAL_SEC`.
`python scripts/diagnose.py faces` prints every face it sees, how wide it is, who it matches and the score.
For people far from the camera use `CAMERA_WIDTH=1280`, `CAMERA_HEIGHT=720`: faces are found on a smaller copy
(`FACE_DETECT_MAX_SIDE`) but recognised from the sharp full-size pixels.

## Listening, answers, models and memory
- **Long sentences.** After a sentence that sounds unfinished (it ends on "and", "because", "the"... or "wait, let me think"),
  Sonku keeps listening for up to `PATIENCE_SEC` (8) seconds and joins the parts into one question. A finished sentence is
  answered after the normal short pause, so replies stay quick. `MAX_UTTERANCE_SEC` (30) caps one question. Google's free
  recogniser may refuse very long clips; the offline `whisper_cpp` / `indic` backends do not have that limit.
- **Full-length answers.** Casual chat stays short; explanations, plans and study questions get a complete answer. If a model
  hits its token limit, the unfinished last sentence is dropped instead of being spoken half-way, and the log says which limit
  to raise (`MAX_OUTPUT_TOKENS`, `OLLAMA_NUM_PREDICT`). Very long sentences are split before speech synthesis.
- **Meta model.** `META_MODEL=muse-spark-1.3-contributor` is the same model as `muse-spark-1.3` at a deep discount, but Meta may
  train on prompts, replies and camera frames. Use `muse-spark-1.3` if that is not acceptable. `muse-wonder-1.0` is Meta's
  frontier model at roughly 40x the price. Reasoning is always on: `META_REASONING_EFFORT` is one of minimal, low, medium, high, xhigh.
- **Gemini (optional).** Set `GEMINI_API_KEY` and either pick `LLM_BACKEND=gemini` in Settings or leave Meta first:
  a failed Meta call tries Gemini (`GEMINI_MODEL`, default `gemini-2.5-flash`) before local Ollama. The dashboard
  shows both keys and per-backend token counts.
- **Images.** The photo goes to Meta as an `input_image` block next to the question, the rules go in a `developer` message
  (Meta's recommended layout; it falls back to one text prompt if Meta rejects it). Frames are shrunk to `VISION_MAX_SIDE`.
  For sharper text reading use `CAMERA_WIDTH=1280`, `CAMERA_HEIGHT=720` and double `FACE_MIN_WIDTH_PX`.
- **Person cache.** The last `PERSON_CACHE_SIZE` people (minimum 3) are kept in memory with their face templates, a compact
  summary and their last turns. Recognition tries them first, replies read their notes from memory, and the cache updates itself
  whenever the database changes. The dashboard shows who is hot and the hit/miss counts.
- **Web search.** Fresh or factual questions (weather, news, scores, prices, "who is...") are answered with Tavily web search
  (`TAVILY_API_KEY`). Sonku always says it is searching *before* the search starts. Each question and each result page is cached
  in Redis for `SEARCH_CACHE_TTL_SEC` (24 h), so repeats and shared links cost nothing; without a Redis server an in-process
  cache is used automatically. Toggle: `SEARCH_ENABLED`.
- **Semantic cache.** A paraphrased repeat ("what's the weather today?" after "what is the weather today?") is answered from
  cache without calling the search or the LLM at all. Lookups use ANN (an HNSW graph via faiss when installed) instead of
  comparing against every cached question, so they stay fast as the cache grows; without faiss an exact scan is used.
  Entries live `SEMANTIC_CACHE_TTL_SEC` (24 h) in Redis and the index rebuilds from them after a restart.

## Troubleshooting
First run `~/robot_env/bin/python scripts/check_install.py`: it checks the code version, `.env`, libraries, face models, the service and Ollama, and prints PASS / WARN / FAIL per line.

| Symptom | Check |
|---|---|
| "camera unavailable" | `diagnose.py camera`; the old service may still hold the camera: `sudo systemctl status tabletop-robot` |
| face models missing | `python scripts/download_models.py`, or download the two `.onnx` files into `models/` |
| never hears you | `diagnose.py devices`, then `mic`; lower `VAD_MIN_RMS` |
| no sound | `AUDIO_OUTPUT_DEVICE`, `aplay -l`; test with `diagnose.py speaker` |
| wrong person recognised | raise `FACE_MATCH_THRESHOLD` (stricter) in Settings, or add angled templates (People tab) |
| forgot the admin password | read the generated one in `./logs.sh`, or set `ADMIN_PASSWORD` |

## Development (no hardware)
```bash
pip install -r requirements-dev.txt
SONKU_HEADLESS=true ADMIN_PASSWORD=test python -m app    # panel + LLM only
python -m pytest -q
```
