"""The conversation loop.

 known people arrive -> greet them by name (everyone in view), open a session, no wake word needed
 unknown face        -> offer to take a photo / ask the name (UNKNOWN_FACE_MODE), or wait for the wake word
 "remember my family"-> guided setup: a name, then 3 angled photos (straight/left/right) per person
 full family list   -> strangers stay silent until the wake word, then may replace a saved face by name + PIN
 quiet after greeting-> start talking by itself: comment on what it sees and offer help
 session open        -> every utterance is a turn until SESSION_TIMEOUT_SEC of silence
`handle_utterance` holds all the conversation logic and takes plain text, so it is testable without hardware.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from app.config import Settings
from app.core import intents
from app.core.phrases import join_names, phrase, phrase_lang, setup_pose_prompts
from app.llm import prompts
from app.llm.router import LLMUnavailable
from app.search.tavily_client import TavilyError
from app.smarthome.commands import parse_home_command
from app.utils.lang import detect_lang, normalize_lang
from app.utils.text import split_sentences

log = logging.getLogger("sonku.orchestrator")


@dataclass
class Session:
    person_id: int | None = None
    name: str | None = None
    lang: str = "en"
    can_enroll: bool = False
    started: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    history: list = field(default_factory=list)  # [(role, text)]
    # chat | await_name | await_consent | await_photo_consent | await_name_final | setup_name | setup_more
    #      | await_replace_offer | await_replace_name | await_replace_pin | await_hue_link
    stage: str = "chat"
    pending_name: str | None = None
    pending_pid: int | None = None  # family member whose saved face is about to be replaced
    pending_embs: list = field(default_factory=list)  # photo templates held in memory until a name is given
    intro_offered: bool = False
    name_attempts: int = 0
    consent_attempts: int = 0
    stage_seen: str = "chat"
    stage_since: float = field(default_factory=time.time)


class Orchestrator(threading.Thread):
    def __init__(self, rt):
        super().__init__(daemon=True, name="orchestrator")
        self.rt = rt
        self.s: Settings = rt.s
        self.session: Session | None = None
        self.state = "idle"
        self.paused = False
        self.metrics: dict = {}
        self._stop_evt = threading.Event()
        self._turn_lock = threading.RLock()
        self._announced: dict[int, float] = {}  # known people already greeted while in view
        self._gone_since: dict[int, float] = {}
        self._last_user_speech = 0.0
        self._last_robot_speech = 0.0
        self._last_stranger_prompt = 0.0
        self._want_opener: dict | None = None
        self._opener: dict | None = None
        self._age_pending: set[int] = set()  # people whose age group is being estimated right now

    # ------------------------------------------------------------------ thread
    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        log.info("orchestrator started")
        while not self._stop_evt.is_set():
            try:
                if self.paused or self.rt.recorder is None:
                    self.state = "paused" if self.paused else "idle"
                    time.sleep(0.5)
                    continue
                self._tick()
            except Exception:
                log.exception("orchestrator loop error")
                time.sleep(1.0)

    def _tick(self) -> None:
        self.rt.audio.refresh()  # picks up Bluetooth/USB devices connected or removed while running
        self._check_session_expiry()
        self._social_tick()
        self.state = "listening" if self.session else "idle"
        audio = self.rt.recorder.listen(wait_sec=2.0)
        if audio is None:
            return
        self._last_user_speech = time.time()
        self.state = "transcribing"
        hint = self.session.lang if self.session else None
        t0 = time.time()
        text, lang = self.rt.stt.transcribe(audio, hint)
        stt_ms = int((time.time() - t0) * 1000)
        total_sec = len(audio) / 16000
        # The sentence sounds unfinished ("... and", "wait, let me think"): keep listening for the rest
        for _ in range(3):
            if (not text or total_sec >= self.s.max_utterance_sec - 1 or not intents.looks_incomplete(text)
                    or not self._engaged(text)):
                break
            log.info("[heard so far] %s  (waiting up to %.0fs for the rest)", text, self.s.patience_sec)
            self.state = "listening"
            more = self.rt.recorder.listen(wait_sec=self.s.patience_sec, max_sec=self.s.max_utterance_sec - total_sec)
            if more is None:
                break
            self._last_user_speech = time.time()
            audio = np.concatenate([audio, np.zeros(int(0.3 * 16000), dtype=np.int16), more])
            total_sec = len(audio) / 16000
            self.state = "transcribing"
            t1 = time.time()
            new_text, new_lang = self.rt.stt.transcribe(audio, hint)
            stt_ms += int((time.time() - t1) * 1000)
            if not new_text:
                break
            text, lang = new_text, new_lang
        try:
            self.rt.safety.check_audio(audio, 16000)  # an alarm sounding mid-chat still alerts
        except Exception:
            log.exception("safety utterance check failed")
        if not text:
            log.info("[mic] captured %.1fs of sound (loudest %d, threshold %d) but speech-to-text returned nothing",
                     len(audio) / 16000, self.rt.recorder.last_peak, self.rt.recorder.last_thr)
            return
        log.info("[heard %s] %s", lang, text)
        self.handle_utterance(text, lang, stt_ms=stt_ms)

    def _engaged(self, text: str) -> bool:
        """Only wait for more speech when someone is actually talking to the robot."""
        return (self.session is not None or intents.find_wake_word(text, self.s.wake_word_list)[0]
                or self._known_person_nearby() is not None)

    # ------------------------------------------------------------------ who is in view
    @staticmethod
    def _people_of(p) -> list[dict]:
        if p.people:
            return list(p.people)
        if p.status == "known" and p.person_id is not None:
            return [{"id": p.person_id, "name": p.name}]
        return []

    def _scene_text(self, p) -> str:
        parts = [f"{x['name']} (someone you know)" for x in self._people_of(p)]
        if p.unknown:
            parts.append(f"{p.unknown} person{'s' if p.unknown > 1 else ''} you do not know yet")
        return ", ".join(parts)

    def _known_person_nearby(self) -> dict | None:
        w = self.rt.watcher
        p = w.snapshot() if w else None
        if not p or not p.face_present:
            return None
        people = self._people_of(p)
        return self.rt.store.get_person(people[0]["id"]) if people else None

    def _n_templates(self) -> int:
        return max(1, min(self.s.enroll_templates, self.s.faces_per_person))

    def _family_full(self) -> bool:
        """No free family slots left (0 means unlimited)."""
        return self.s.family_max_members > 0 and self.rt.store.count_people() >= self.s.family_max_members

    def _unknown_in_view(self) -> bool:
        w = self.rt.watcher
        return bool(w and w.snapshot().unknown > 0)

    def _should_offer_replace(self) -> bool:
        """A stranger talking to Sonku while the family list is full and no known person is in view."""
        if not self._family_full() or not (self.rt.watcher and self.rt.faces):
            return False
        p = self.rt.watcher.snapshot()
        return p.unknown > 0 and not self._people_of(p)

    def _offer_replace(self, sess: Session, lang: str) -> None:
        sess.consent_attempts = 0
        self._set_stage(sess, "await_replace_offer")
        n = self.rt.store.count_people()
        self._say(phrase("replace_offer", phrase_lang("replace_offer", lang), n=n), lang)

    # ---------------------------------------------------------------- sessions
    def _end_session(self, reason: str = "") -> None:
        if self.session:
            log.info("session ended (%s)", reason or "done")
            maint = getattr(self.rt, "maint", None)
            if maint and self.session.person_id:
                maint.kick()  # write a fresh summary soon if this person has enough new turns
        self.session = None
        self._want_opener = None

    def _resume_history(self, pid: int) -> list:
        """Earlier turns with this person, so a new conversation continues where the last one stopped."""
        if self.s.resume_turns <= 0:
            return []
        entry = self.rt.cache.get(pid)  # served from memory; the cache refreshes itself after new turns
        return list(entry.history) if entry and entry.history else []

    def _new_session(self, person: dict) -> Session:
        return Session(person_id=person["id"], name=person["name"], lang=person["language"],
                       history=self._resume_history(person["id"]))

    @staticmethod
    def _set_stage(sess: Session, stage: str) -> None:
        """Enter a question stage with a fresh answer timer. Plain assignment cannot do this: when a stage is
        re-entered inside one utterance (setup_more -> setup_name -> setup_more during a blocking photo capture),
        no tick ever sees the middle value, so the expiry check would keep the stale timer and drop the new
        question almost immediately."""
        sess.stage, sess.stage_seen, sess.stage_since = stage, stage, time.time()

    def _check_session_expiry(self) -> None:
        sess = self.session
        if not sess:
            return
        now = time.time()
        if sess.stage != sess.stage_seen:
            sess.stage_seen, sess.stage_since = sess.stage, now
        if sess.stage != "chat" and now - sess.stage_since > self.s.stage_timeout_sec:
            log.info("no answer to the %s question; carrying on without it", sess.stage)
            sess.stage, sess.stage_seen, sess.pending_embs, sess.pending_name = "chat", "chat", [], None
        limit = self.s.session_timeout_sec * (1 if sess.stage == "chat" else 2)  # more time to answer a question
        if now - sess.last_activity > limit:
            self._end_session("timeout")
            return
        w = self.rt.watcher
        if w and sess.person_id:
            p = w.snapshot()
            if p.status == "none" and now - p.last_face_ts > self.s.session_absent_sec:
                self._end_session("person left")

    # ------------------------------------------------------------------ social behaviour
    def _social_tick(self) -> None:
        w = self.rt.watcher
        if not w:
            return
        p = w.snapshot()
        self._maybe_greet(p)
        self._maybe_meet_stranger(p)
        self._maybe_proactive(p)

    def _maybe_greet(self, p=None) -> None:
        """Greet known people when they come into view: one hello for everyone who just arrived."""
        w = self.rt.watcher
        if not w:
            return
        p = p or w.snapshot()
        now = time.time()
        people = self._people_of(p)
        present = {x["id"] for x in people}
        for pid in list(self._announced):  # forget people who stayed away a while, so they are greeted on return
            if pid in present:
                self._gone_since.pop(pid, None)
            elif now - self._gone_since.setdefault(pid, now) > self.s.absence_sec + 20:
                self._announced.pop(pid, None)
                self._gone_since.pop(pid, None)
        newcomers = [x for x in people if x["id"] not in self._announced]
        if not newcomers:
            with self._turn_lock:  # nobody new, but the person in view may have changed: keep the session honest
                sess = self.session
                if sess and sess.person_id is not None and sess.person_id not in present and people:
                    primary = self.rt.store.get_person(people[0]["id"])
                    if primary:
                        self._end_session("another person arrived")
                        self.session = self._new_session(primary)
            return
        for x in newcomers:
            self._announced[x["id"]] = now
        with self._turn_lock:
            primary = self.rt.store.get_person(people[0]["id"])  # the largest known face: probably the closest person
            if not primary:
                return
            sess = self.session
            if sess and sess.person_id is None and sess.stage == "chat":
                # a conversation started with the wake word before the face was recognised carries on as this person
                sess.person_id, sess.name = primary["id"], primary["name"]
                if not sess.history:
                    sess.history = self._resume_history(primary["id"])
                log.info("conversation continues with %s", primary["name"])
            elif sess and sess.person_id not in present:
                self._end_session("another person arrived")
                self.session = self._new_session(primary)
            elif not sess:
                self.session = self._new_session(primary)
            to_greet = []
            for x in newcomers:
                person = self.rt.store.get_person(x["id"])
                recently = person and person["last_greeted"] and now - person["last_greeted"] < self.s.greet_cooldown_min * 60
                if person and not recently:
                    to_greet.append(person)
            if self.s.greeting_enabled and to_greet:
                for person in to_greet:
                    self.rt.store.mark_greeted(person["id"])
                lang = to_greet[0]["language"]
                if len(to_greet) == 1:
                    text = phrase("greet_known", phrase_lang("greet_known", lang), name=to_greet[0]["name"])
                else:
                    gl = phrase_lang("greet_many", lang)
                    text = phrase("greet_many", gl, names=join_names([x["name"] for x in to_greet], gl))
                self._say(text, lang)
                self._want_opener = {"ts": time.time()}
            for x in people:
                self._maybe_estimate_age(x["id"])
            log.info("people in view: %s (greeted=%s)", [x["name"] for x in people], [x["name"] for x in to_greet])

    def _maybe_meet_stranger(self, p) -> None:
        """A face nobody recognises has stayed in view: offer to remember it (UNKNOWN_FACE_MODE)."""
        if self._family_full():
            return  # full house: stay silent until the person uses the wake word, then offer a replace
        mode = self.s.unknown_face_mode
        if mode == "wake_word" or not (self.rt.watcher and self.rt.faces):
            return
        now = time.time()
        if p.unknown <= 0 or not p.unknown_since or now - p.unknown_since < self.s.unknown_confirm_sec:
            return
        if now - self._last_stranger_prompt < self.s.unknown_prompt_cooldown_min * 60:
            return
        if now - self._last_user_speech < 4.0:  # somebody is talking right now
            return
        with self._turn_lock:
            sess = self.session
            if sess and sess.stage != "chat":
                return
            self._last_stranger_prompt = now
            group = bool(self._people_of(p))
            if not sess:
                sess = self.session = Session(can_enroll=True)
            lang = sess.lang
            sess.last_activity = now
            if mode == "capture_first":
                embs = self.rt.watcher.capture_embeddings(self._n_templates(), spacing=0.7, unknown_only=True)
                if not embs:  # they moved away: try again soon
                    self._last_stranger_prompt = now - self.s.unknown_prompt_cooldown_min * 60 + 30
                    return
                sess.pending_embs, sess.name_attempts = embs, 0
                self._set_stage(sess, "await_name_final")
                self._say(phrase("stranger_photo_taken", phrase_lang("stranger_photo_taken", lang)), lang)
            elif mode == "ask_name":
                sess.intro_offered, sess.can_enroll, sess.name_attempts = True, True, 0
                self._set_stage(sess, "await_name")
                self._say(phrase("stranger_ask_name", phrase_lang("stranger_ask_name", lang)), lang)
            else:  # ask_photo
                key = "stranger_ask_photo_group" if group else "stranger_ask_photo"
                sess.consent_attempts = 0
                self._set_stage(sess, "await_photo_consent")
                self._say(phrase(key, phrase_lang(key, lang)), lang)
            log.info("stranger in view: asked (%s mode)", mode)

    def _maybe_proactive(self, p) -> None:
        """After a greeting, if the person stays quiet, start talking: comment on the scene and offer help."""
        if not self.s.proactive_enabled:
            return
        now = time.time()
        op = self._opener
        if op is not None:
            if op["text"] is None:
                return  # still being composed in the background
            self._opener = None
            sess = self.session
            if self._last_user_speech > op["ts"] or not sess or sess.stage != "chat":
                return  # the person started talking meanwhile: the remark is stale
            with self._turn_lock:
                sess.history.append(("assistant", op["text"]))
                self._say(op["text"], sess.lang)
                sess.last_activity = time.time()
            return
        want = self._want_opener
        sess = self.session
        if not want or not sess or sess.stage != "chat":
            return
        if self._last_user_speech > want["ts"]:
            self._want_opener = None  # they already started talking
            return
        if now - want["ts"] < self.s.proactive_idle_sec or now - self._last_robot_speech < 2.0:
            return
        self._want_opener = None
        self._opener = {"ts": now, "text": None}
        threading.Thread(target=self._compose_opener, args=(self._opener, sess, self._scene_text(p)),
                         daemon=True, name="opener").start()

    def _compose_opener(self, holder: dict, sess: Session, scene: str) -> None:
        text = ""
        try:
            image = self.rt.camera.jpeg_b64() if self.rt.camera else None
            entry = self.rt.cache.get(sess.person_id)
            system = (prompts.system_prompt(sess.lang, sess.name, entry.summary if entry else "",
                                            has_image=bool(image), scene=scene,
                                            age_group=entry.age_group if entry else "unknown")
                      + "\n" + prompts.OPENER_RULES)
            text = " ".join(self.rt.router.reply_stream(system, list(sess.history)[-4:], "(Start the conversation now.)",
                                                        image, effort="minimal"))
        except LLMUnavailable:
            pass
        except Exception:
            log.exception("could not compose an opener")
        holder["text"] = text.strip() or phrase("offer_help", phrase_lang("offer_help", sess.lang))

    def _open_session_from_wake(self) -> None:
        p = self.rt.watcher.snapshot() if self.rt.watcher else None
        if p:
            people = self._people_of(p)
            person = self.rt.store.get_person(people[0]["id"]) if people else None
            if person:
                self.session = self._new_session(person)
                return
        can_enroll = bool(p and p.face_present and p.status in ("unknown", "checking") and self.rt.faces)
        self.session = Session(can_enroll=can_enroll)

    # -------------------------------------------------------------------- turns
    def handle_utterance(self, text: str, lang: str = "en", stt_ms: int = 0) -> str | None:
        with self._turn_lock:
            self._last_user_speech = time.time()
            if self.session is None:
                heard, rest = intents.find_wake_word(text, self.s.wake_word_list)
                if heard:
                    self._open_session_from_wake()
                else:
                    person = self._known_person_nearby()
                    if not person:
                        return None  # nobody known in front of the robot: only the wake word starts a conversation
                    self.session = self._new_session(person)
                    rest = text
                    log.info("conversation resumed with %s (known face, no wake word)", person["name"])
                sess = self.session
                if not rest:
                    if self._should_offer_replace():
                        self._offer_replace(sess, lang)
                    elif sess.can_enroll:
                        sess.intro_offered = True
                        self._set_stage(sess, "await_name")
                        self._say(phrase("meet_ask_name", phrase_lang("meet_ask_name", lang)), lang)
                    else:
                        self._say(phrase("listening", phrase_lang("listening", lang)), lang)
                    return None
                text = rest
            sess = self.session
            sess.last_activity = time.time()
            self._want_opener = None
            lang = self._pick_lang(sess, text, lang)
            if sess.stage == "await_name":
                return self._stage_name(sess, text, lang)
            if sess.stage == "await_consent":
                return self._stage_consent(sess, text, lang)
            if sess.stage == "await_photo_consent":
                return self._stage_photo_consent(sess, text, lang)
            if sess.stage == "await_name_final":
                return self._stage_name_final(sess, text, lang)
            if sess.stage == "setup_name":
                return self._stage_setup_name(sess, text, lang)
            if sess.stage == "setup_more":
                return self._stage_setup_more(sess, text, lang)
            if sess.stage == "await_replace_offer":
                return self._stage_replace_offer(sess, text, lang)
            if sess.stage == "await_replace_name":
                return self._stage_replace_name(sess, text, lang)
            if sess.stage == "await_replace_pin":
                return self._stage_replace_pin(sess, text, lang)
            if sess.stage == "await_hue_link":
                return self._stage_hue_link(sess, text, lang)
            if intents.is_forget(text):
                return self._forget(sess, lang)
            auto_reply = self._try_automation(sess, text, lang, stt_ms)
            if auto_reply is not None:
                sess.last_activity = time.time()
                return auto_reply
            safe_reply = self._try_safety(sess, text, lang, stt_ms)
            if safe_reply is not None:
                sess.last_activity = time.time()
                return safe_reply
            if intents.is_goodbye(text):
                self._say(phrase("bye", phrase_lang("bye", lang)), lang)
                self._end_session("goodbye")
                return None
            home_reply = self._try_home(sess, text, lang, stt_ms)
            if home_reply is not None:
                sess.last_activity = time.time()
                return home_reply
            if intents.is_setup_family(text):
                return self._setup_start(sess, lang)
            reply = self._chat(sess, text, lang, stt_ms=stt_ms)
            if sess.person_id is None and not sess.intro_offered and self._unknown_in_view():
                sess.intro_offered = True
                if self._family_full():
                    self._offer_replace(sess, lang)
                elif sess.can_enroll:
                    self._set_stage(sess, "await_name")
                    self._say(phrase("ask_name", phrase_lang("ask_name", lang)), lang)
            sess.last_activity = time.time()
            return reply

    def _pick_lang(self, sess: Session, text: str, stt_lang: str) -> str:
        lang = normalize_lang(stt_lang if stt_lang != "en" else detect_lang(text, "en"))
        if sess.person_id and lang != sess.lang and len(text.split()) >= 2:
            self.rt.store.set_language(sess.person_id, lang)  # remember each person's language for the next greeting
        sess.lang = lang
        return lang

    # -- wake-word enrolment: name -> permission -> photo ---------------------------
    def _stage_name(self, sess: Session, text: str, lang: str) -> None:
        name = self.rt.decision.extract_name(text)
        if not name:
            sess.name_attempts += 1
            if sess.name_attempts >= 2:
                sess.stage = "chat"
                self._say(phrase("skip_name", phrase_lang("skip_name", lang)), lang)
            else:
                self._say(phrase("ask_name_again", phrase_lang("ask_name_again", lang)), lang)
            return None
        sess.pending_name = name
        if self.s.require_face_consent and not intents.implies_consent(text):
            self._set_stage(sess, "await_consent")
            self._say(phrase("ask_consent", phrase_lang("ask_consent", lang), name=name), lang)
            return None
        self._enroll(sess, name, lang)
        return None

    def _stage_consent(self, sess: Session, text: str, lang: str) -> None:
        if intents.is_yes(text) or intents.implies_consent(text):
            self._enroll(sess, sess.pending_name or "Friend", lang)
        elif intents.is_no(text) or sess.consent_attempts >= 1:
            sess.stage = "chat"
            self._say(phrase("declined", phrase_lang("declined", lang)), lang)
        else:
            sess.consent_attempts += 1
            self._say(phrase("consent_retry", phrase_lang("consent_retry", lang)), lang)
        return None

    def _enroll(self, sess: Session, name: str, lang: str) -> None:
        sess.stage = "chat"
        w = self.rt.watcher
        embs = w.capture_embeddings(self._n_templates(), spacing=0.7, unknown_only=True) if w else []
        if not embs:
            self._say(phrase("enroll_fail", phrase_lang("enroll_fail", lang)), lang)
            return
        self._save_person(sess, name, embs, lang)

    # -- stranger enrolment: photo permission -> photo -> name ---------------------
    def _stage_photo_consent(self, sess: Session, text: str, lang: str) -> None:
        if intents.is_yes(text) or intents.implies_consent(text):
            w = self.rt.watcher
            embs = w.capture_embeddings(self._n_templates(), spacing=0.7, unknown_only=True) if w else []
            if not embs:
                sess.stage = "chat"
                self._say(phrase("enroll_fail", phrase_lang("enroll_fail", lang)), lang)
                return None
            sess.pending_embs, sess.name_attempts = embs, 0
            self._set_stage(sess, "await_name_final")
            self._say(phrase("photo_taken_ask_name", phrase_lang("photo_taken_ask_name", lang)), lang)
        elif intents.is_no(text) or sess.consent_attempts >= 1:
            sess.stage = "chat"
            self._say(phrase("declined", phrase_lang("declined", lang)), lang)
        else:
            sess.consent_attempts += 1
            self._say(phrase("photo_consent_retry", phrase_lang("photo_consent_retry", lang)), lang)
        return None

    def _stage_name_final(self, sess: Session, text: str, lang: str) -> None:
        if intents.is_no(text) and not intents.extract_name(text):
            sess.pending_embs, sess.stage = [], "chat"
            self._say(phrase("declined", phrase_lang("declined", lang)), lang)
            return None
        name = self.rt.decision.extract_name(text)
        if not name:
            sess.name_attempts += 1
            if sess.name_attempts >= 2:
                sess.pending_embs, sess.stage = [], "chat"  # never stored: the photo is simply dropped
                self._say(phrase("name_final_skip", phrase_lang("name_final_skip", lang)), lang)
            else:
                self._say(phrase("ask_name_again", phrase_lang("ask_name_again", lang)), lang)
            return None
        embs, sess.pending_embs = sess.pending_embs, []
        sess.stage = "chat"
        self._save_person(sess, name, embs, lang)
        return None

    def _save_person(self, sess: Session, name: str, embs: list, lang: str) -> None:
        faces, store = self.rt.faces, self.rt.store
        known, _score = faces.match(embs[0], store.gallery())
        if known:  # never create a duplicate profile for someone already stored
            person = store.get_person(known)
            if sess.person_id is None:
                sess.person_id, sess.name = known, person["name"]
            self._maybe_estimate_age(known)
            self._say(phrase("already_known", phrase_lang("already_known", lang), name=person["name"]), lang)
            return
        pid = store.add_person(name, lang)
        for e in embs:
            store.add_face(pid, e)
        store.mark_greeted(pid)
        self._maybe_estimate_age(pid)
        self._announced[pid] = time.time()  # the watcher will confirm them soon: no second greeting
        if sess.person_id is None:  # a newcomer talking to Sonku; a known person's conversation stays theirs
            sess.person_id, sess.name = pid, name
        log.info("enrolled %s with %d face templates", name, len(embs))
        self._say(phrase("enrolled", phrase_lang("enrolled", lang), name=name), lang)

    # -- family setup: "remember my family" -> name, then 3 angled photos per person ---------------
    def _setup_start(self, sess: Session, lang: str) -> None:
        if not (self.rt.watcher and self.rt.faces):
            self._say(phrase("setup_no_camera", phrase_lang("setup_no_camera", lang)), lang)
            return None
        if self._family_full():
            self._offer_replace(sess, lang)
            return None
        sess.name_attempts, sess.pending_name = 0, None
        self._set_stage(sess, "setup_name")
        self._say(phrase("setup_intro", phrase_lang("setup_intro", lang)), lang)
        return None

    def _stage_setup_name(self, sess: Session, text: str, lang: str) -> None:
        if intents.is_stop(text) or intents.is_goodbye(text):
            sess.stage = "chat"
            self._say(phrase("setup_cancelled", phrase_lang("setup_cancelled", lang)), lang)
            return None
        name = self.rt.decision.extract_name(text)
        if not name:
            sess.name_attempts += 1
            if sess.name_attempts >= 2:
                sess.stage = "chat"
                self._say(phrase("skip_name", phrase_lang("skip_name", lang)), lang)
            else:
                self._say(phrase("ask_name_again", phrase_lang("ask_name_again", lang)), lang)
            return None
        prompts = setup_pose_prompts(name, lang)
        embs = self.rt.watcher.capture_guided(prompts, say=lambda t: self._say(t, lang))
        if not embs:  # they walked away mid-setup
            sess.stage = "chat"
            self._say(phrase("enroll_fail", phrase_lang("enroll_fail", lang)), lang)
            return None
        self._save_person(sess, name, embs, lang)  # says "already known" instead of duplicating
        sess.name_attempts = 0
        self._set_stage(sess, "setup_more")
        self._say(phrase("setup_more", phrase_lang("setup_more", lang)), lang)
        return None

    def _stage_setup_more(self, sess: Session, text: str, lang: str) -> None:
        if intents.is_no(text) or intents.is_goodbye(text) or intents.is_stop(text):
            sess.stage = "chat"
            self._say(phrase("setup_done", phrase_lang("setup_done", lang)), lang)
            return None
        if intents.is_yes(text):
            sess.name_attempts = 0
            self._set_stage(sess, "setup_name")
            self._say(phrase("setup_who_next", phrase_lang("setup_who_next", lang)), lang)
            return None
        if self.rt.decision.extract_name(text):  # they just said the next name
            self._set_stage(sess, "setup_name")
            return self._stage_setup_name(sess, text, lang)
        sess.name_attempts += 1
        if sess.name_attempts >= 2:
            sess.stage = "chat"
            self._say(phrase("setup_done", phrase_lang("setup_done", lang)), lang)
        else:
            self._say(phrase("setup_more", phrase_lang("setup_more", lang)), lang)
        return None

    # -- full house: replace a saved member's face, gated by the family security word ----
    def _stage_replace_offer(self, sess: Session, text: str, lang: str) -> None:
        if intents.is_yes(text):
            if not self.s.family_pin:
                sess.stage = "chat"
                self._say(phrase("replace_no_pin", phrase_lang("replace_no_pin", lang)), lang)
                return None
            sess.name_attempts = 0
            self._set_stage(sess, "await_replace_name")
            self._say(phrase("replace_ask_name", phrase_lang("replace_ask_name", lang)), lang)
        elif intents.is_no(text) or sess.consent_attempts >= 1:
            sess.stage = "chat"
            self._say(phrase("replace_declined", phrase_lang("replace_declined", lang)), lang)
        else:
            sess.consent_attempts += 1
            n = self.rt.store.count_people()
            self._say(phrase("replace_offer", phrase_lang("replace_offer", lang), n=n), lang)
        return None

    def _stage_replace_name(self, sess: Session, text: str, lang: str) -> None:
        name = self.rt.decision.extract_name(text)
        target = self.rt.store.find_person_by_name(name) if name else None
        if not target:
            sess.name_attempts += 1
            if sess.name_attempts >= 2:
                sess.stage = "chat"
                self._say(phrase("replace_declined", phrase_lang("replace_declined", lang)), lang)
            else:
                self._say(phrase("replace_unknown_name", phrase_lang("replace_unknown_name", lang)), lang)
            return None
        sess.pending_pid, sess.pending_name = target["id"], target["name"]
        sess.consent_attempts = 0
        self._set_stage(sess, "await_replace_pin")
        self._say(phrase("replace_ask_pin", phrase_lang("replace_ask_pin", lang)), lang)
        return None

    def _stage_replace_pin(self, sess: Session, text: str, lang: str) -> None:
        if not intents.pin_matches(text, self.s.family_pin):
            sess.consent_attempts += 1
            if sess.consent_attempts >= 2:
                sess.stage, sess.pending_pid = "chat", None
                self._say(phrase("replace_pin_wrong", phrase_lang("replace_pin_wrong", lang)), lang)
            else:
                self._say(phrase("replace_pin_retry", phrase_lang("replace_pin_retry", lang)), lang)
            return None
        person = self.rt.store.get_person(sess.pending_pid) if sess.pending_pid else None
        if not person:  # deleted from the admin panel mid-flow
            sess.stage, sess.pending_pid = "chat", None
            self._say(phrase("replace_declined", phrase_lang("replace_declined", lang)), lang)
            return None
        prompts = setup_pose_prompts(person["name"], lang)
        embs = self.rt.watcher.capture_guided(prompts, say=lambda t: self._say(t, lang), unknown_only=True)
        if not embs:  # they walked away mid-setup
            sess.stage, sess.pending_pid = "chat", None
            self._say(phrase("enroll_fail", phrase_lang("enroll_fail", lang)), lang)
            return None
        self.rt.store.delete_faces(person["id"])
        for e in embs:
            self.rt.store.add_face(person["id"], e)
        self.rt.store.mark_greeted(person["id"])
        self.rt.watcher.reset_identity()
        self._announced[person["id"]] = time.time()
        sess.person_id, sess.name = person["id"], person["name"]
        sess.pending_pid, sess.stage = None, "chat"
        log.info("replaced faces for %s with %d templates", person["name"], len(embs))
        self._say(phrase("replace_done", phrase_lang("replace_done", lang), name=person["name"]), lang)
        return None

    def _forget(self, sess: Session, lang: str) -> None:
        if sess.person_id:
            self.rt.store.delete_person(sess.person_id)
            if self.rt.watcher:
                self.rt.watcher.reset_identity()
            log.info("person %s asked to be forgotten and was deleted", sess.person_id)
            self._say(phrase("forgot", phrase_lang("forgot", lang)), lang)
        else:
            self._say(phrase("forgot_none", phrase_lang("forgot_none", lang)), lang)
        self._end_session("forgotten")

    # -- smart home: instant local commands, no LLM --------------------------------
    def _try_home(self, sess: Session, text: str, lang: str, stt_ms: int = 0) -> str | None:
        """Run a smart-home command. None = not a command (or declined), talk to the LLM."""
        cmd = parse_home_command(text)
        if cmd is None:
            return None
        if not self.s.home_enabled:
            reply = phrase("home_disabled", phrase_lang("home_disabled", lang))
            self._say(reply, lang)
            return reply
        t0 = time.time()
        if cmd.kind == "hue":
            return self._hue_start(sess, lang, t0, text)
        if cmd.kind == "scan":
            self._say(phrase("home_working", phrase_lang("home_working", lang)), lang)
        try:
            reply = self.rt.home.execute(cmd, lang)
        except Exception as exc:
            log.exception("home command failed")
            reply = phrase("home_error", phrase_lang("home_error", lang), detail=exc)
        if reply is None:
            return None
        self._say(reply, lang)
        total = int((time.time() - t0) * 1000)
        self.metrics = {"stt_ms": stt_ms, "total_ms": total, "backend": "home",
                        "vision": False, "search_used": False, "semantic_hit": False}
        sess.history += [("user", text), ("assistant", reply)]
        limit = self.s.history_turns * 2
        if len(sess.history) > limit:
            del sess.history[: limit // 2]
        self.rt.store.add_interaction(sess.person_id, lang, text, reply, "home", total, False)
        self._last_robot_speech = time.time()
        self.state = "listening" if self.session else "idle"
        return reply

    def _try_safety(self, sess: Session, text: str, lang: str, stt_ms: int = 0) -> str | None:
        t0 = time.time()
        try:
            reply = self.rt.safety.handle_text(text, lang)
        except Exception:
            log.exception("safety voice report failed")
            return None
        if reply is None:
            return None
        self._say(reply, lang)
        total = int((time.time() - t0) * 1000)
        self.metrics = {"stt_ms": stt_ms, "total_ms": total, "backend": "safety",
                        "vision": False, "search_used": False, "semantic_hit": False}
        sess.history += [("user", text), ("assistant", reply)]
        limit = self.s.history_turns * 2
        if len(sess.history) > limit:
            del sess.history[: limit // 2]
        self.rt.store.add_interaction(sess.person_id, lang, text, reply, "safety", total, False)
        self._last_robot_speech = time.time()
        self.state = "listening" if self.session else "idle"
        return reply

    def _hue_start(self, sess: Session, lang: str, t0: float, text: str) -> str:
        reply, needs_button = self.rt.home.hue_quick(lang)
        if needs_button:
            sess.name_attempts = 0
            self._set_stage(sess, "await_hue_link")
            reply = phrase("home_hue_press", phrase_lang("home_hue_press", lang))
        self._say(reply, lang)
        total = int((time.time() - t0) * 1000)
        self.rt.store.add_interaction(sess.person_id, lang, text, reply, "home", total, False)
        return reply

    def _stage_hue_link(self, sess: Session, text: str, lang: str) -> None:
        if intents.is_no(text) or intents.is_stop(text):
            sess.stage = "chat"
            self.rt.home.pending_hue_ip = ""
            self._say(phrase("home_hue_cancelled", phrase_lang("home_hue_cancelled", lang)), lang)
            return None
        if intents.is_yes(text) or re.search(r"\b(done|pressed|did it|ready)\b", text, re.I):
            reply, paired = self.rt.home.hue_button_done(lang)
            if paired:
                sess.stage = "chat"
            self._say(reply, lang)
            return None
        sess.name_attempts += 1
        if sess.name_attempts >= 3:
            sess.stage = "chat"
            self.rt.home.pending_hue_ip = ""
            self._say(phrase("home_hue_cancelled", phrase_lang("home_hue_cancelled", lang)), lang)
        else:
            self._say(phrase("home_hue_waiting", phrase_lang("home_hue_waiting", lang)), lang)
        return None

    def run_home_text(self, text: str, lang: str = "en") -> dict | None:
        """One home command with no session (Google-side webhook). None = not a command."""
        if not self.s.home_enabled:
            return None
        with self._turn_lock:
            try:
                reply = self.rt.home.handle_text(text, lang)
            except Exception as exc:
                log.exception("home webhook command failed")
                reply = phrase("home_error", "en", detail=exc)
        return {"reply": reply, "command": True} if reply is not None else None

    # -- routines ------------------------------------------------------------------
    def _try_automation(self, sess: Session, text: str, lang: str, stt_ms: int = 0) -> str | None:
        t0 = time.time()
        try:
            reply = self.rt.automation.handle_text(text, lang)
        except Exception as exc:
            log.exception("routine voice command failed")
            reply = phrase("routine_error", phrase_lang("routine_error", lang), detail=exc)
        if reply is None:
            return None
        self._say(reply, lang)
        total = int((time.time() - t0) * 1000)
        self.metrics = {"stt_ms": stt_ms, "total_ms": total, "backend": "routine",
                        "vision": False, "search_used": False, "semantic_hit": False}
        sess.history += [("user", text), ("assistant", reply)]
        limit = self.s.history_turns * 2
        if len(sess.history) > limit:
            del sess.history[: limit // 2]
        self.rt.store.add_interaction(sess.person_id, lang, text, reply, "routine", total, False)
        self._last_robot_speech = time.time()
        self.state = "listening" if self.session else "idle"
        return reply

    # --------------------------------------------------------------------- chat
    def _speech_ready(self) -> bool:
        return bool(self.rt.tts and self.rt.tts.ready)

    def _say(self, text: str, lang: str = "en") -> None:
        self.state = "speaking"
        if self._speech_ready():
            self.rt.tts.speak_stream([text], lang)
        else:
            log.info("[Sonku %s] (no speaker) %s", lang, text)
        self._last_robot_speech = time.time()
        if self.session:  # the idle timer starts when the robot stops talking, not when the person did
            self.session.last_activity = time.time()

    def _semantic_lookup(self, text: str):
        """A cached reply for a paraphrased repeat, or None. Never raises: a broken cache must not break a turn."""
        sem = getattr(self.rt, "semantic", None)
        if sem is None:
            return None
        try:
            return sem.get(text)
        except Exception as exc:
            log.debug("semantic lookup failed: %s", exc)
            return None

    def _cap_sentences(self, sentences):
        """At most MAX_REPLY_SENTENCES sentences per reply (0 = no cap)."""
        cap = int(self.s.max_reply_sentences)
        if cap <= 0:
            yield from sentences
            return
        for i, sent in enumerate(sentences):
            if i >= cap:
                break
            yield sent

    # -- age-aware tone: parent for the young, friend for adults, guardian for elders --
    def estimate_age_group(self, image_b64: str | None) -> str:
        """One-word age verdict for a photo. Never raises: failures stay 'unknown' and retry later."""
        if not image_b64:
            return "unknown"
        try:
            text = " ".join(self.rt.router.reply_stream(
                prompts.AGE_SYSTEM, [], prompts.AGE_ASK, image_b64, effort="minimal"))
        except Exception as exc:
            log.debug("age estimation failed: %s", exc)
            return "unknown"
        return prompts.parse_age_group(text)

    def _maybe_estimate_age(self, pid: int | None) -> None:
        """Learn a known person's age group once, in the background (their tone depends on it)."""
        if not self.s.age_estimate or pid is None or pid in self._age_pending or not self.rt.camera:
            return
        person = self.rt.store.get_person(pid)
        if not person or person.get("age_group", "unknown") != "unknown":
            return
        self._age_pending.add(pid)
        threading.Thread(target=self._age_worker, args=(pid,), daemon=True, name="age-estimate").start()

    def _age_worker(self, pid: int) -> None:
        try:
            person = self.rt.store.get_person(pid)
            if person is not None and person.get("age_group", "unknown") == "unknown":
                image = self.rt.camera.jpeg_b64() if self.rt.camera else None
                group = self.estimate_age_group(image)
                if group != "unknown":
                    self.rt.store.set_age_group(pid, group)
                    log.info("age group for %s: %s", person["name"], group)
        except Exception:
            log.debug("age estimation failed", exc_info=True)
        finally:
            self._age_pending.discard(pid)

    def _chat(self, sess: Session, text: str, lang: str, stt_ms: int = 0, speak: bool = True, persist: bool = True) -> str:
        t0 = time.time()
        self.state = "thinking"
        image = None
        t_dec = time.time()
        if self.rt.camera and self.rt.decision.needs_vision(text) and not self.rt.decision.needs_search(text):
            image = self.rt.camera.jpeg_b64()
        decision_ms = int((time.time() - t_dec) * 1000)
        # A paraphrased repeat skips the search and the LLM entirely (text turns only: a photo makes each question unique)
        cached = self._semantic_lookup(text) if image is None else None
        entry = self.rt.cache.get(sess.person_id)  # compact notes, no database read when the person is hot
        w = self.rt.watcher
        scene = self._scene_text(w.snapshot()) if w else ""
        system = prompts.system_prompt(lang, sess.name, entry.summary if entry else "", has_image=bool(image), scene=scene,
                                       age_group=entry.age_group if entry else "unknown")
        search_used, search_cached = False, False
        if cached is None and self.rt.decision.needs_search(text):
            search_used = True
            if speak:  # the person hears this BEFORE the search starts, so the pause feels explained
                self._say(phrase("searching_web", phrase_lang("searching_web", lang)), lang)
            else:
                log.info("web search for %r (text mode: no spoken cue)", text)
            try:
                res = self.rt.internet.search(text)
                search_cached = res.from_cache
                extra = prompts.search_context(res.context())
                if extra:
                    system += "\n" + extra
            except TavilyError as exc:
                log.warning("web search failed (%s): answering from knowledge", exc)
            except Exception:
                log.exception("web search crashed: answering from knowledge")
        history = list(sess.history)
        effort = self.rt.decision.reasoning_effort(text, bool(image))
        marks: dict = {}

        def sentences():
            if cached is not None:
                marks["first"] = time.time()
                yield from split_sentences(cached[0])
                return
            for sent in self.rt.router.reply_stream(system, history, text, image, effort=effort):
                marks.setdefault("first", time.time())
                yield sent

        llm_failed = False
        try:
            if speak and self._speech_ready():
                self.state = "speaking"
                reply = self.rt.tts.speak_stream(self._cap_sentences(sentences()), lang, cue=True)
            else:
                reply = " ".join(self._cap_sentences(sentences()))
        except LLMUnavailable:
            llm_failed = True
            reply = phrase("llm_down", phrase_lang("llm_down", lang))
            if speak:
                self._say(reply, phrase_lang("llm_down", lang))
        total = int((time.time() - t0) * 1000)
        first_audio = self.rt.tts.first_audio_ts if (speak and self.rt.tts) else 0.0
        self.metrics = {
            "stt_ms": stt_ms,
            "decision_ms": decision_ms,
            "llm_first_sentence_ms": int((marks["first"] - t0) * 1000) if "first" in marks else None,
            "first_audio_ms": int((first_audio - t0) * 1000) if first_audio else None,
            "total_ms": total,
            "backend": "semantic_cache" if cached is not None else self.rt.router.last_backend,
            "vision": bool(image),
            "effort": effort or self.s.meta_reasoning_effort,
            "search_used": search_used,
            "search_cached": search_cached,
            "semantic_hit": cached is not None,
            "semantic_score": round(cached[1], 3) if cached is not None else None,
        }
        log.info("turn timing: %s", self.metrics)
        if reply and persist:
            if cached is None and not llm_failed and image is None:
                try:
                    self.rt.semantic.put(text, reply, lang)
                except Exception as exc:
                    log.debug("semantic store failed: %s", exc)
            sess.history += [("user", text), ("assistant", reply)]
            limit = self.s.history_turns * 2
            if len(sess.history) > limit:  # drop the oldest half in one go: a sliding window would change the prefix every turn
                del sess.history[: limit // 2]
            self.rt.store.add_interaction(sess.person_id, lang, text, reply, self.rt.router.last_backend, total, bool(image))
        self._last_robot_speech = time.time()
        sess.last_activity = time.time()
        self.state = "listening" if self.session else "idle"
        return reply

    # ------------------------------------------------------------ admin helpers
    def text_turn(self, text: str, speak: bool = False) -> dict:
        """Run one turn from text (admin panel test). Uses a throwaway session and stores nothing."""
        with self._turn_lock:
            lang = normalize_lang(detect_lang(text, "en"))
            reply = self._chat(Session(lang=lang), text, lang, speak=speak, persist=False)
            return {"reply": reply, "lang": lang, "metrics": self.metrics}

    def say(self, text: str, lang: str = "en") -> None:
        with self._turn_lock:
            self._say(text, normalize_lang(lang))

    def end_session(self) -> None:
        with self._turn_lock:
            self._end_session("admin")

    def describe(self) -> dict:
        s = self.session
        return {
            "state": self.state,
            "paused": self.paused,
            "session": None if not s else {
                "person_id": s.person_id, "name": s.name, "lang": s.lang, "stage": s.stage,
                "idle_sec": round(time.time() - s.last_activity), "turns": len(s.history) // 2,
            },
            "last_turn": self.metrics,
        }
