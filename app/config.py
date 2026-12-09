"""All configuration comes from environment variables / .env.

A small whitelist (EDITABLE) can be changed at runtime from the admin panel; those
overrides are persisted in the database and applied on top of .env at startup.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _s(key: str, default: str = "") -> str:
    v = os.getenv(key)
    return default if v is None or not v.strip() else v.strip()


def _i(key: str, default: int) -> int:
    try:
        return int(float(_s(key, str(default))))
    except ValueError:
        return default


def _f(key: str, default: float) -> float:
    try:
        return float(_s(key, str(default)))
    except ValueError:
        return default


def _b(key: str, default: bool) -> bool:
    return _s(key, "true" if default else "false").lower() in ("1", "true", "yes", "on")


def _effort() -> str:
    v = _s("META_REASONING_EFFORT", "low").lower()
    return v if v in ("minimal", "low", "medium", "high", "xhigh") else "low"  # Muse reasoning is always on


def _mode() -> str:
    v = _s("UNKNOWN_FACE_MODE", "ask_photo").lower()
    return v if v in ("ask_photo", "capture_first", "ask_name", "wake_word") else "ask_photo"


def _p(key: str, default: str) -> Path:
    p = Path(os.path.expanduser(_s(key, default)))
    return p if p.is_absolute() else BASE_DIR / p


# key -> (type, label, choices)
EDITABLE: dict[str, tuple[str, str, list[str] | None]] = {
    "llm_backend": ("str", "LLM backend", ["meta_api", "gemini", "ollama"]),
    "ollama_model": ("str", "Local model (Ollama tag)", None),
    "greeting_enabled": ("bool", "Greet known people", None),
    "greet_cooldown_min": ("float", "Greeting cooldown (minutes)", None),
    "presence_identify_sec": ("float", "Loop pace while identifying a new face (seconds)", None),
    "presence_verify_sec": ("float", "Re-check interval for known faces (seconds)", None),
    "presence_unknown_recheck_sec": ("float", "Re-check interval for unknown faces (seconds)", None),
    "session_timeout_sec": ("int", "Conversation timeout (seconds)", None),
    "require_face_consent": ("bool", "Ask before remembering a face", None),
    "face_match_threshold": ("float", "Face match threshold (cosine, higher is stricter)", None),
    "face_refresh_days": ("int", "Overwrite a stored face after (days)", None),
    "face_max_age_days": ("int", "Delete faces not refreshed for (days, 0 = never)", None),
    "max_memory_gb": ("float", "Memory limit (GB)", None),
    "meta_read_timeout": ("float", "Meta API timeout before fallback (seconds)", None),
    "wake_words": ("str", "Wake words (comma separated)", None),
    "unknown_face_mode": ("str", "Unknown face: what to do", ["ask_photo", "capture_first", "ask_name", "wake_word"]),
    "unknown_prompt_cooldown_min": ("float", "Minutes before asking a stranger again", None),
    "family_max_members": ("int", "Maximum family members remembered (0 = unlimited)", None),
    "proactive_enabled": ("bool", "Start conversations by itself (offer help, comment on the scene)", None),
    "thinking_cue": ("bool", "Say \"let me think\" while a slow answer is on its way", None),
    "adaptive_effort": ("bool", "Lighter thinking for short casual questions", None),
    "audio_priority": ("str", "Audio device priority (bluetooth, usb, other)", None),
    "audio_output_volume": ("int", "Speaker volume for Sonku's voice (0-100)", None),
    "search_enabled": ("bool", "Search the internet (Tavily) for fresh/factual questions", None),
    "max_reply_sentences": ("int", "Maximum sentences per spoken reply", None),
    "gdrive_folder_name": ("str", "Google Drive backup folder name", None),
    "gdrive_auto_backup": ("bool", "Back up memory to Google Drive automatically (when connected)", None),
    "gdrive_backup_interval_hours": ("int", "Hours between automatic Drive backups", None),
    "home_enabled": ("bool", "Smart home control (Chromecast, Google speakers, Hue lights)", None),
    "home_announce_volume": ("int", "Announcement volume on Google speakers (0-100)", None),
    "automation_enabled": ("bool", "Routines: run scheduled and presence-triggered automations", None),
    "routine_away_min": ("int", "Minutes with no face before 'everyone left' routines fire", None),
    "safety_enabled": ("bool", "Listen for smoke/CO alarms and breaking glass", None),
    "safety_announce": ("bool", "Also announce safety alerts on Google speakers", None),
    "safety_cooldown_min": ("int", "Minutes between repeat alerts for the same sound", None),
}


@dataclass
class Settings:
    # LLM
    llm_backend: str
    meta_api_key: str
    meta_api_url: str
    meta_model: str
    meta_connect_timeout: float
    meta_read_timeout: float
    meta_cooldown_sec: int
    max_output_tokens: int
    meta_reasoning_effort: str
    meta_structured: bool
    gemini_api_key: str
    gemini_api_url: str
    gemini_model: str
    gemini_timeout: float
    ollama_base_url: str
    ollama_model: str
    decision_model: str
    decision_use_llm: bool
    ollama_keep_alive: str
    ollama_num_ctx: int
    ollama_num_predict: int
    ollama_vision: bool
    history_turns: int
    # internet search (Tavily) + caches
    search_enabled: bool
    tavily_api_key: str
    tavily_max_results: int
    tavily_search_depth: str
    tavily_timeout: float
    tavily_extract_top: int
    redis_url: str
    redis_enabled: bool
    search_cache_ttl_sec: int
    semantic_enabled: bool
    semantic_threshold: float
    semantic_ttl_sec: int
    semantic_max_entries: int
    # speech
    stt_backend: str
    google_stt_lang: str
    whisper_cpp_bin: str
    whisper_cpp_model: str
    indic_stt_model: str
    gtts_tld: str
    audio_input_match: str
    audio_output_device: str
    audio_backend: str
    audio_priority: str
    audio_output_volume: int
    vad_min_rms: float
    vad_silence_sec: float
    max_utterance_sec: float
    patience_sec: float
    # vision
    camera_backend: str
    camera_width: int
    camera_height: int
    camera_rotate_180: bool
    camera_high_res: bool
    camera_max_side: int
    vision_max_side: int
    presence_interval_sec: float
    presence_identify_sec: float
    presence_verify_sec: float
    presence_unknown_recheck_sec: float
    absence_sec: float
    face_min_width_px: int
    face_unknown_min_width_px: int
    face_max_people: int
    face_detect_max_side: int
    enroll_templates: int
    face_match_threshold: float
    face_refresh_days: int
    face_max_age_days: int
    faces_per_person: int
    models_dir: Path
    # behaviour
    wake_words: str
    greeting_enabled: bool
    greet_cooldown_min: float
    session_timeout_sec: int
    session_absent_sec: int
    require_face_consent: bool
    unknown_face_mode: str
    family_max_members: int
    family_pin: str
    unknown_confirm_sec: float
    unknown_prompt_cooldown_min: float
    stage_timeout_sec: int
    proactive_enabled: bool
    proactive_idle_sec: float
    thinking_cue: bool
    thinking_cue_after_sec: float
    adaptive_effort: bool
    startup_announce: bool
    max_reply_sentences: int
    age_estimate: bool
    # memory
    data_dir: Path
    db_path: Path
    max_memory_gb: float
    compression_threshold_mb: int
    check_interval_sec: int
    summary_keep_recent: int
    summary_every_turns: int
    resume_turns: int
    person_cache_size: int
    # Google Drive (optional online backup; client secret may also live in data/gdrive_credentials.json)
    gdrive_client_id: str
    gdrive_client_secret: str
    gdrive_redirect_uri: str
    gdrive_folder_name: str
    gdrive_auto_backup: bool
    gdrive_backup_interval_hours: int
    # smart home (Chromecast + Hue over the LAN; Hue key lives in data/hue.json)
    home_enabled: bool
    home_announce_volume: int
    cast_discovery_sec: int
    hue_bridge_ip: str
    matter_server_url: str
    matter_bridge_url: str
    automation_enabled: bool
    routine_away_min: int
    safety_enabled: bool
    safety_announce: bool
    safety_cooldown_min: int
    safety_sample_sec: float
    safety_every_sec: float
    # web / misc
    web_host: str
    web_port: int
    admin_user: str
    admin_password: str
    headless: bool
    log_level: str

    @classmethod
    def from_env(cls) -> "Settings":
        base = _s("OLLAMA_BASE_URL")
        if not base:  # accept the legacy OLLAMA_URL=http://host:11434/api/generate
            legacy = _s("OLLAMA_URL")
            if legacy:
                u = urlsplit(legacy)
                base = f"{u.scheme}://{u.netloc}"
            else:
                base = "http://localhost:11434"
        data_dir = _p("DATA_DIR", "data")
        depth = _s("TAVILY_SEARCH_DEPTH", "basic").lower()
        if depth not in ("basic", "advanced"):
            depth = "basic"
        return cls(
            llm_backend=_s("LLM_BACKEND", "meta_api").lower(),
            meta_api_key=_s("MODEL_API_KEY"),
            meta_api_url=_s("META_API_URL", "https://api.meta.ai/v1/responses"),
            meta_model=_s("META_MODEL", "muse-spark-1.3-contributor"),
            meta_connect_timeout=_f("META_CONNECT_TIMEOUT", 4.0),
            meta_read_timeout=_f("FALLBACK_TIMEOUT", 25.0),
            meta_cooldown_sec=_i("META_COOLDOWN_SEC", 60),
            max_output_tokens=_i("MAX_OUTPUT_TOKENS", 1500),
            meta_reasoning_effort=_effort(),
            meta_structured=_b("META_STRUCTURED_INPUT", True),
            gemini_api_key=_s("GEMINI_API_KEY"),
            gemini_api_url=_s("GEMINI_API_URL", "https://generativelanguage.googleapis.com/v1beta"),
            gemini_model=_s("GEMINI_MODEL", "gemini-2.5-flash"),
            gemini_timeout=_f("GEMINI_TIMEOUT", 25.0),
            ollama_base_url=base.rstrip("/"),
            ollama_model=_s("OLLAMA_MODEL", "qwen3.5:2b-q4_K_M"),
            decision_model=_s("DECISION_MODEL", "qwen3.5:0.8b"),
            decision_use_llm=_b("DECISION_USE_LLM", True),
            ollama_keep_alive=_s("OLLAMA_KEEP_ALIVE", "30m"),
            ollama_num_ctx=_i("OLLAMA_NUM_CTX", 2048),
            ollama_num_predict=_i("OLLAMA_NUM_PREDICT", 400),
            ollama_vision=_b("OLLAMA_VISION", True),
            history_turns=_i("HISTORY_TURNS", 6),
            search_enabled=_b("SEARCH_ENABLED", True),
            tavily_api_key=_s("TAVILY_API_KEY"),
            tavily_max_results=_i("TAVILY_MAX_RESULTS", 5),
            tavily_search_depth=depth,
            tavily_timeout=_f("TAVILY_TIMEOUT", 15.0),
            tavily_extract_top=_i("TAVILY_EXTRACT_TOP", 1),
            redis_url=_s("REDIS_URL", "redis://localhost:6379/0"),
            redis_enabled=_b("REDIS_ENABLED", True),
            search_cache_ttl_sec=_i("SEARCH_CACHE_TTL_SEC", 86400),
            semantic_enabled=_b("SEMANTIC_CACHE_ENABLED", True),
            semantic_threshold=_f("SEMANTIC_CACHE_THRESHOLD", 0.88),
            semantic_ttl_sec=_i("SEMANTIC_CACHE_TTL_SEC", 86400),
            semantic_max_entries=_i("SEMANTIC_CACHE_MAX", 500),
            stt_backend=_s("STT_BACKEND", "google").lower(),
            google_stt_lang=_s("GOOGLE_STT_LANG", "en-IN"),
            whisper_cpp_bin=_s("WHISPER_CPP_BIN", "whisper-cli"),
            whisper_cpp_model=_s("WHISPER_CPP_MODEL"),
            indic_stt_model=_s("INDIC_STT_MODEL", "bodhan-ai/indic-transcribe-core"),
            gtts_tld=_s("GTTS_TLD", "co.in"),
            audio_input_match=_s("AUDIO_INPUT_MATCH", "Jabra"),
            audio_output_device=_s("AUDIO_OUTPUT_DEVICE", "default"),
            audio_backend=_s("AUDIO_BACKEND", "auto").lower(),
            audio_priority=_s("AUDIO_PRIORITY", "bluetooth,usb,other").lower().replace(" ", ""),
            audio_output_volume=_i("AUDIO_OUTPUT_VOLUME", 100),
            vad_min_rms=_f("VAD_MIN_RMS", 350.0),
            vad_silence_sec=_f("VAD_SILENCE_SEC", 0.9),
            max_utterance_sec=_f("MAX_UTTERANCE_SEC", 30.0),
            patience_sec=_f("PATIENCE_SEC", 8.0),
            camera_backend=_s("CAMERA_BACKEND", "auto").lower(),
            camera_width=_i("CAMERA_WIDTH", 640),
            camera_height=_i("CAMERA_HEIGHT", 480),
            camera_rotate_180=_b("CAMERA_ROTATE_180", True),
            camera_high_res=_b("CAMERA_HIGH_RES", True),
            camera_max_side=_i("CAMERA_MAX_SIDE", 1920),
            vision_max_side=_i("VISION_MAX_SIDE", 1024),
            presence_interval_sec=_f("PRESENCE_INTERVAL_SEC", 0.7),
            presence_identify_sec=_f("PRESENCE_IDENTIFY_SEC", 10.0),
            presence_verify_sec=_f("PRESENCE_VERIFY_SEC", 2.0),
            presence_unknown_recheck_sec=_f("PRESENCE_UNKNOWN_RECHECK_SEC", 2.0),
            absence_sec=_f("ABSENCE_SEC", 8.0),
            face_min_width_px=_i("FACE_MIN_WIDTH_PX", 48),
            face_unknown_min_width_px=_i("FACE_UNKNOWN_MIN_WIDTH_PX", 70),
            face_max_people=_i("FACE_MAX_PEOPLE", 6),
            face_detect_max_side=_i("FACE_DETECT_MAX_SIDE", 640),
            enroll_templates=_i("ENROLL_TEMPLATES", 5),
            face_match_threshold=_f("FACE_MATCH_THRESHOLD", 0.363),
            face_refresh_days=_i("FACE_REFRESH_DAYS", 30),
            face_max_age_days=_i("FACE_MAX_AGE_DAYS", 90),
            faces_per_person=_i("FACES_PER_PERSON", 6),
            models_dir=_p("MODELS_DIR", "models"),
            wake_words=_s("WAKE_WORDS", "sonku"),
            greeting_enabled=_b("GREETING_ENABLED", True),
            greet_cooldown_min=_f("GREET_COOLDOWN_MIN", 10.0),
            session_timeout_sec=_i("SESSION_TIMEOUT_SEC", 120),
            session_absent_sec=_i("SESSION_ABSENT_SEC", 45),
            require_face_consent=_b("REQUIRE_FACE_CONSENT", True),
            unknown_face_mode=_mode(),
            family_max_members=_i("FAMILY_MAX_MEMBERS", 6),
            family_pin=_s("FAMILY_PIN"),
            unknown_confirm_sec=_f("UNKNOWN_CONFIRM_SEC", 3.0),
            unknown_prompt_cooldown_min=_f("UNKNOWN_PROMPT_COOLDOWN_MIN", 20.0),
            stage_timeout_sec=_i("STAGE_TIMEOUT_SEC", 60),
            proactive_enabled=_b("PROACTIVE_ENABLED", True),
            proactive_idle_sec=_f("PROACTIVE_IDLE_SEC", 6.0),
            thinking_cue=_b("THINKING_CUE", True),
            thinking_cue_after_sec=_f("THINKING_CUE_AFTER_SEC", 2.5),
            adaptive_effort=_b("META_ADAPTIVE_EFFORT", True),
            startup_announce=_b("STARTUP_ANNOUNCE", True),
            max_reply_sentences=_i("MAX_REPLY_SENTENCES", 3),
            age_estimate=_b("AGE_ESTIMATE", True),
            data_dir=data_dir,
            db_path=_p("DB_PATH", str(data_dir / "sonku.db")),
            max_memory_gb=_f("MAX_MEMORY_GB", 5.0),
            compression_threshold_mb=_i("COMPRESSION_THRESHOLD_MB", 50),
            check_interval_sec=_i("CHECK_INTERVAL_SEC", 600),
            summary_keep_recent=_i("SUMMARY_KEEP_RECENT", 10),
            summary_every_turns=_i("SUMMARY_EVERY_TURNS", 20),
            resume_turns=_i("RESUME_TURNS", 6),
            person_cache_size=_i("PERSON_CACHE_SIZE", 5),
            gdrive_client_id=_s("GDRIVE_CLIENT_ID"),
            gdrive_client_secret=_s("GDRIVE_CLIENT_SECRET"),
            gdrive_redirect_uri=_s("GDRIVE_REDIRECT_URI", "http://localhost:8000/api/gdrive/callback"),
            gdrive_folder_name=_s("GDRIVE_FOLDER_NAME", "Sonku"),
            gdrive_auto_backup=_b("GDRIVE_AUTO_BACKUP", False),
            gdrive_backup_interval_hours=_i("GDRIVE_BACKUP_INTERVAL_HOURS", 24),
            home_enabled=_b("HOME_ENABLED", True),
            home_announce_volume=_i("HOME_ANNOUNCE_VOLUME", 60),
            cast_discovery_sec=_i("CAST_DISCOVERY_SEC", 5),
            hue_bridge_ip=_s("HUE_BRIDGE_IP"),
            matter_server_url=_s("MATTER_SERVER_URL", "ws://localhost:5580/ws"),
            matter_bridge_url=_s("MATTER_BRIDGE_URL", "http://127.0.0.1:5542"),
            automation_enabled=_b("AUTOMATION_ENABLED", True),
            routine_away_min=_i("ROUTINE_AWAY_MIN", 5),
            safety_enabled=_b("SAFETY_ENABLED", True),
            safety_announce=_b("SAFETY_ANNOUNCE", True),
            safety_cooldown_min=_i("SAFETY_COOLDOWN_MIN", 10),
            safety_sample_sec=_f("SAFETY_SAMPLE_SEC", 6.0),
            safety_every_sec=_f("SAFETY_EVERY_SEC", 25.0),
            web_host=_s("WEB_HOST", "0.0.0.0"),
            web_port=_i("WEB_PORT", 8000),
            admin_user=_s("ADMIN_USER", "admin"),
            admin_password=_s("ADMIN_PASSWORD"),
            headless=_b("SONKU_HEADLESS", False),
            log_level=_s("LOG_LEVEL", "INFO").upper(),
        )

    # -- runtime-editable subset ------------------------------------------------
    @property
    def wake_word_list(self) -> list[str]:
        return [w.strip().lower() for w in self.wake_words.split(",") if w.strip()]

    def set_value(self, key: str, raw: Any) -> Any:
        if key not in EDITABLE:
            raise ValueError(f"'{key}' cannot be changed at runtime")
        kind, _label, choices = EDITABLE[key]
        if kind == "bool":
            val: Any = raw if isinstance(raw, bool) else str(raw).strip().lower() in ("1", "true", "yes", "on")
        elif kind == "int":
            val = int(float(raw))
        elif kind == "float":
            val = float(raw)
        else:
            val = str(raw).strip()
        if choices and val not in choices:
            raise ValueError(f"{key} must be one of {choices}")
        if kind in ("int", "float") and val < 0:
            raise ValueError(f"{key} must not be negative")
        if key == "face_match_threshold" and not (0.1 <= val <= 0.9):
            raise ValueError("face_match_threshold must be between 0.1 and 0.9")
        if key == "audio_output_volume" and not (0 <= val <= 100):
            raise ValueError("audio_output_volume must be between 0 and 100")
        if key == "max_memory_gb" and val <= 0:
            raise ValueError("max_memory_gb must be positive")
        if key == "wake_words" and not val:
            raise ValueError("at least one wake word is required")
        if key == "gdrive_folder_name" and not val:
            raise ValueError("gdrive_folder_name must not be empty")
        if key == "gdrive_backup_interval_hours" and val < 1:
            raise ValueError("gdrive_backup_interval_hours must be at least 1")
        if key == "home_announce_volume" and not (0 <= val <= 100):
            raise ValueError("home_announce_volume must be between 0 and 100")
        if key == "routine_away_min" and val < 1:
            raise ValueError("routine_away_min must be at least 1")
        if key == "safety_cooldown_min" and val < 1:
            raise ValueError("safety_cooldown_min must be at least 1")
        if key == "audio_priority":
            parts = [x.strip() for x in str(val).lower().split(",") if x.strip()]
            if not parts or any(x not in ("bluetooth", "usb", "other") for x in parts):
                raise ValueError("audio_priority must be a comma list of: bluetooth, usb, other")
            val = ",".join(parts)
        setattr(self, key, val)
        return val

    def editable_view(self) -> list[dict]:
        return [
            {"key": k, "type": t, "label": label, "choices": ch, "value": getattr(self, k)}
            for k, (t, label, ch) in EDITABLE.items()
        ]


assert all(f.name for f in fields(Settings))
