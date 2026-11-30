"""Cheap rule-based understanding (wake word, yes/no, names, commands). No model calls, so no latency."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

CANON = "sonku"
# Common mis-hearings plus the name written in the Indic scripts the Indic STT backend uses.
ALIASES = {
    "sonko", "sanku", "sonkoo", "sunku", "sonkhu", "songku", "songko", "sonkku", "son ku", "sun ku",
    "सोनकू", "सोनकु", "सोन्कू", "সোনকু", "સોનકુ", "ಸೋನ್ಕು", "சோன்கு", "సోంకు", "സോൻകു",
}
GREET_WORDS = {"hi", "hey", "hello", "ok", "okay", "hai", "namaste", "yo"}
_PUNCT = re.compile(r"[^\w\s'\u0900-\u0DFF]", re.U)  # keep apostrophes: what's, don't

YES = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "please", "fine", "haan", "han", "ha", "ji", "of course",
       "हाँ", "हां", "जी", "ठीक", "হ্যাঁ", "હા", "ಹೌದು", "ஆம்", "అవును", "അതെ"}
NO = {"no", "nope", "nah", "dont", "don't", "do not", "never", "nahi", "nahin", "na",
      "नहीं", "नही", "না", "ના", "ಇಲ್ಲ", "இல்லை", "కాదు", "വേണ്ട"}

_FORGET = re.compile(r"\b(forget (me|my face|who i am)|delete (me|my (face|data|profile))|remove (me|my (face|data)))\b", re.I)
_BYE = re.compile(r"\b(good ?bye|bye( bye)?|good night|that'?s all|stop listening|see you( later)?|alvida)\b", re.I)
_STOP = re.compile(r"\b(stop|cancel|never ?mind|forget it)\b", re.I)
_SETUP = re.compile(
    r"\b(remember my family|add (a )?family member|family setup|family enrolment|"
    r"setup (our |my |the )?faces?|set ?up (our |my |the )?(family|faces?)|"
    r"remember (me|this person|this face)|add (me|a new person|someone new)|"
    r"new family member|learn (my|our|this|the) faces?)\b", re.I)
_SETUP_QUESTION = re.compile(r"\b(do you remember|did you (forget|remember)|have we met|who am i)\b", re.I)
_VISION = re.compile(
    r"\b(see|look|looking|show|showing|holding|wearing|picture|photo|camera|in front of me|"
    r"what is this|what'?s this|read (this|that)|how do i look|who is (this|that))\b", re.I)
_NAME_PATTERNS = [
    re.compile(r"\b(?:my name is|my name's|name is|name's)\s+([^\W\d_]+(?:\s+[^\W\d_]+)?)", re.I | re.U),
    re.compile(r"\b(?:i am|i'm|im|this is|call me|it's|it is)\s+([^\W\d_]+(?:\s+[^\W\d_]+)?)", re.I | re.U),
]
_NAME_STOP = {"fine", "good", "great", "ok", "okay", "here", "back", "sorry", "ready", "not", "the", "a", "an", "your", "so", "just",
              "and", "but", "or", "then", "also", "please", "can", "could", "would", "will", "because", "from", "is", "are", "yeah", "yes",
              "hello", "hi", "hey", "hai", "yo", "namaste", "thanks", "thankyou", "thank"}
# Words that must never act as wake words even if someone lists them in WAKE_WORDS (they are normal speech).
_GENERIC = GREET_WORDS | {"yes", "no", "please", "thanks", "thankyou", "sorry", "excuseme", "goodmorning", "goodafternoon",
                          "goodevening", "goodnight", "yeah", "okay"}
_YES_PHRASES = re.compile(r"\b(go ahead|do it|of course|why not|remember (me|my face)|that'?s fine|sounds good)\b", re.I)
_CONSENT = re.compile(
    r"\b(remember|recogni[sz]e|save|store|capture|scan)\b.{0,30}\b(me|my face|face|photo|photos|picture)\b"
    r"|\b(take|taking)\b.{0,20}\b(photo|photos|picture|face)\b", re.I)


_HOLD_ON = re.compile(r"\b(wait|hold on|hang on|one (second|moment|sec)|just a (second|moment|sec)|give me a (second|moment)|"
                      r"let me (think|see|remember))\W*$", re.I)
# Words a finished sentence rarely ends on. ("so" is left out: "I don't think so.")
_TRAILING = {"and", "or", "but", "because", "cause", "then", "if", "when", "while", "that", "which", "who", "whose",
             "to", "of", "for", "with", "in", "on", "at", "about", "from", "into", "the", "a", "an", "my", "your", "his",
             "her", "our", "their", "is", "are", "was", "were", "am", "i", "um", "uh", "umm", "hmm", "also", "plus", "as",
             "और", "लेकिन", "क्योंकि", "कि", "का", "की", "के", "में", "से", "को", "पर"}


def looks_incomplete(text: str) -> bool:
    """True when the person probably paused mid-sentence ("... and", "wait, let me think")."""
    toks = _tokens(text)
    if not toks:
        return False
    return bool(_HOLD_ON.search(text.strip())) or toks[-1] in _TRAILING


def _tokens(text: str) -> list[str]:
    return _PUNCT.sub(" ", text.lower()).split()


def _norm(tok: str) -> str:
    """Collapse spelling differences recognisers produce for the same sound (Shanku/Sonku/Sanko)."""
    tok = tok.replace("sh", "s").replace("kh", "k").replace("oo", "u").replace("ou", "u")
    return tok.replace("o", "a")


def find_wake_word(text: str, wake_words: list[str]) -> tuple[bool, str]:
    """Return (heard, remainder). Fuzzy because speech recognisers mangle an unusual name like 'Sonku'."""
    raw = text.strip()
    toks = _tokens(raw)
    targets = {CANON, *[w.replace(" ", "") for w in wake_words if w.replace(" ", "") not in _GENERIC]}
    norm_targets = {_norm(x) for x in targets}
    hit = None
    for i, tok in enumerate(toks[:6]):
        cands = [(tok, 1)]
        if i + 1 < len(toks):
            cands.append((tok + toks[i + 1], 2))  # "son ku" -> "sonku"
        for cand, width in cands:
            if cand in ALIASES or any(SequenceMatcher(None, _norm(cand), t).ratio() >= 0.8 for t in norm_targets):
                hit = (i, width)
                break
        if hit:
            break
    if not hit:
        return False, ""
    i, width = hit
    start = i - 1 if i > 0 and toks[i - 1] in GREET_WORDS else i
    rest = toks[:start] + toks[i + width:]
    return True, " ".join(rest).strip(" ,.")


def is_yes(text: str) -> bool:
    t = set(_tokens(text)) | {" ".join(_tokens(text))}
    return (bool(t & YES) or bool(_YES_PHRASES.search(text))) and not is_no(text)


def implies_consent(text: str) -> bool:
    """True when the person already asked Sonku to remember their face ("please remember my face")."""
    return bool(_CONSENT.search(text)) and not is_no(text)


def is_no(text: str) -> bool:
    t = set(_tokens(text)) | {" ".join(_tokens(text))}
    return bool(t & NO)


def is_forget(text: str) -> bool:
    return bool(_FORGET.search(text))


def is_goodbye(text: str) -> bool:
    return bool(_BYE.search(text))


def is_stop(text: str) -> bool:
    return bool(_STOP.search(text))


def is_setup_family(text: str) -> bool:
    """True for an explicit 'learn our faces' request. 'Do you remember me?' is a question, not setup."""
    return bool(_SETUP.search(text)) and not bool(_SETUP_QUESTION.search(text))


_PIN_NUMBERS = {"zero": "0", "oh": "0", "one": "1", "won": "1", "two": "2", "to": "2", "too": "2",
                "three": "3", "four": "4", "for": "4", "five": "5", "six": "6",
                "seven": "7", "eight": "8", "ate": "8", "nine": "9"}


def pin_matches(text: str, pin: str) -> bool:
    """Spoken PIN check: forgiving about case, spaces and digits heard as words ('one two' == '12')."""
    want = re.sub(r"\s+", "", pin.strip().lower())
    if not want:
        return False
    heard = text.lower()
    for word, digit in _PIN_NUMBERS.items():
        heard = re.sub(r"\b" + word + r"\b", digit, heard)
    return want in re.sub(r"\s+", "", heard)


def vision_hint(text: str) -> bool:
    return bool(_VISION.search(text))


_SEARCH_EXPLICIT = re.compile(
    r"\b(search( the (web|internet))?|google( it)?|look ?up|find (it |that |this )?(online|on the (web|internet))|"
    r"check (online|the (internet|web)|on the web)|browse( the (web|internet))?)\b", re.I)
_SEARCH_FRESH = re.compile(
    r"\b(weather|forecast|rain(ing|fall)?|news|headlines?|breaking( news)?|latest|"
    r"score(s|board)?|match result|stock(s| price)?|share price|price of|cost of|exchange rate|"
    r"petrol|diesel|gold rate|election result)\b", re.I)
_SEARCH_ENTITY = re.compile(
    r"\b(who (is|was|are)|tell me about|capital of|president of|prime minister|"
    r"how old is|population of|when did)\b", re.I)
_SEARCH_MATH = re.compile(
    r"\b(plus|minus|times|divided by|multiply|calculate|solving|square root|percent of|"
    r"two plus|three plus|what is \d)\b|\d\s*[+\-*/×÷]\s*\d", re.I)


def search_hint(text: str) -> bool:
    """True when the question needs fresh or factual web knowledge (Tavily search).

    Math ("what is two plus two"), camera questions ("what is this") and clock questions
    ("what day is today") are answered locally and never trigger a search.
    """
    if _SEARCH_EXPLICIT.search(text):  # "look up the score" is a search request, not a camera question
        return True
    if _SEARCH_MATH.search(text) or vision_hint(text):
        return False
    return bool(_SEARCH_FRESH.search(text) or _SEARCH_ENTITY.search(text))


def extract_name(text: str) -> str | None:
    """Pull a first name from 'my name is Asha' / 'I'm Asha' / just 'Asha'. None if unclear."""
    for pat in _NAME_PATTERNS:
        m = pat.search(text)
        if m:
            words = []
            for w in m.group(1).split():  # stop at the first filler word: "Dheeraj and can you..." -> Dheeraj
                if w.lower() in _NAME_STOP:
                    break
                words.append(w)
            if words:
                return " ".join(w.capitalize() for w in words[:2])
    toks = _PUNCT.sub(" ", text).split()
    if 1 <= len(toks) <= 2 and all(t.lower() not in _NAME_STOP | YES | NO for t in toks):
        return " ".join(t.capitalize() for t in toks)
    return None
