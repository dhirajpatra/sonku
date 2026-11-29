import time

import numpy as np

from app.vision.presence import Presence, PresenceWatcher, Track
from tests.test_orchestrator import FakeWatcher, stub_llm
from tests.test_social import GridFaces, recorder, row, vectors
from tests.test_tracking import watcher


def unit(seed):
    rng = np.random.RandomState(seed)
    v = rng.randn(128).astype(np.float32)
    return v / np.linalg.norm(v)


class SetupWatcher(FakeWatcher):
    """Guided capture that returns a distinct face per call, like different family members."""

    def __init__(self, presence):
        super().__init__(presence)
        self.calls = 0

    def capture_guided(self, prompts, say=None, **kw):
        if say is not None:
            for p in prompts:
                say(p)
        self.calls += 1
        return [unit(self.calls) for _ in prompts]


class GuidedFaces:
    def match(self, emb, gallery):
        for pid, ref in gallery:
            if np.allclose(np.asarray(emb, dtype=np.float32), ref, atol=1e-6):
                return pid, 0.95
        return None, 0.0


def setup_rt(rt):
    rt.watcher = SetupWatcher(Presence(face_present=True, status="unknown", faces=1, unknown=1))
    rt.faces = GuidedFaces()
    return recorder(rt)


# ---------------------------------------------------------------- voice wizard
def test_family_setup_enrolls_two_people_with_three_angles(rt):
    said = setup_rt(rt)
    rt.orch.handle_utterance("sonku remember my family", "en")
    assert rt.orch.session.stage == "setup_name" and "family" in said[0]
    rt.orch.handle_utterance("Asha", "en")
    people = rt.store.list_people()
    assert [p["name"] for p in people] == ["Asha"] and people[0]["face_count"] == 3
    assert rt.orch.session.stage == "setup_more"
    assert any("straight at me" in s for s in said) and any("left" in s for s in said) and any("right" in s for s in said)
    rt.orch.handle_utterance("yes", "en")
    assert rt.orch.session.stage == "setup_name" and "Who's next" in said[-1]
    rt.orch.handle_utterance("Ravi", "en")
    assert [p["name"] for p in rt.store.list_people()] == ["Asha", "Ravi"]
    rt.orch.handle_utterance("no", "en")
    assert rt.orch.session.stage == "chat" and "All done" in said[-1]


def test_setup_says_already_known_instead_of_duplicating(rt):
    said = setup_rt(rt)
    pid = rt.store.add_person("Asha")
    rt.store.add_face(pid, unit(1))  # the face the fake camera is about to show
    rt.orch.handle_utterance("sonku remember my family", "en")
    rt.orch.handle_utterance("Asha", "en")
    people = rt.store.list_people()
    assert [p["name"] for p in people] == ["Asha"] and people[0]["face_count"] == 1
    assert any("already know" in s for s in said) and rt.orch.session.stage == "setup_more"


def test_next_name_can_be_said_directly_and_setup_cancels(rt):
    said = setup_rt(rt)
    rt.orch.handle_utterance("sonku remember my family", "en")
    rt.orch.handle_utterance("Asha", "en")
    rt.orch.handle_utterance("Ravi", "en")  # no "yes" needed: a name is the next person
    assert [p["name"] for p in rt.store.list_people()] == ["Asha", "Ravi"]
    assert rt.orch.session.stage == "setup_more"
    rt.orch.handle_utterance("hmm let me think about it", "en")
    assert rt.orch.session.stage == "setup_more"  # unclear: asked again, not dropped
    rt.orch.handle_utterance("stop", "en")
    assert rt.orch.session.stage == "chat" and "All done" in said[-1]


def test_setup_without_camera_and_person_walking_away(rt):
    rt.watcher, rt.faces = None, GuidedFaces()
    said = recorder(rt)
    rt.orch.handle_utterance("sonku remember my family", "en")
    assert rt.orch.session.stage == "chat" and "can't see" in said[-1]
    rt.watcher = SetupWatcher(Presence(face_present=True, status="unknown"))
    rt.watcher.capture_guided = lambda *a, **k: []  # nobody in front of the camera
    rt.orch.handle_utterance("remember my family", "en")
    rt.orch.handle_utterance("Asha", "en")
    assert rt.store.list_people() == [] and rt.orch.session.stage == "chat"
    assert "couldn't see your face" in said[-1]


# ---------------------------------------------------------------- guided capture
class Cam:
    def read(self):
        return np.zeros((480, 640, 3), np.uint8)


def guided_watcher(rt):
    f = GridFaces(rt.s)
    return PresenceWatcher(rt.s, Cam(), f, rt.store), f


def test_guided_capture_returns_one_embedding_per_pose(rt):
    w, f = guided_watcher(rt)
    vec = vectors()
    f.rows, f.embs = [row(1, 100)], {1: vec[1]}
    out = w.capture_guided(["straight", "left", "right"], settle_sec=0)
    assert len(out) == 3 and all(np.allclose(e, vec[1]) for e in out)


def test_guided_capture_waits_for_a_different_angle(rt):
    vec = vectors()

    class TurningFaces(GridFaces):
        def __init__(self, s):
            super().__init__(s)
            self.n = 0

        def embed(self, frame, row):
            self.n += 1
            return vec[1] if self.n <= 2 else vec[2]  # the head turn shows up on the third frame

    f = TurningFaces(rt.s)
    f.rows = [row(1, 100)]
    w = PresenceWatcher(rt.s, Cam(), f, rt.store)
    out = w.capture_guided(["straight", "left"], settle_sec=5, per_pose_timeout=8)
    assert np.allclose(out[0], vec[1]) and np.allclose(out[1], vec[2])


def test_guided_capture_empty_when_nobody_there_or_too_small(rt):
    w, f = guided_watcher(rt)
    f.rows = []
    assert w.capture_guided(["straight"], per_pose_timeout=0.5) == []
    f.rows, f.embs = [row(1, 40)], {1: vectors()[1]}  # below the 70px judging limit
    assert w.capture_guided(["straight"], per_pose_timeout=0.5) == []


def test_guided_capture_unknown_only_skips_known_faces(rt):
    w, f = guided_watcher(rt)
    vec = vectors()
    pid = rt.store.add_person("Asha")
    rt.store.add_face(pid, vec[1])
    f.rows, f.embs = [row(1, 100)], {1: vec[1]}
    assert w.capture_guided(["straight"], per_pose_timeout=0.5, unknown_only=True) == []
    assert len(w.capture_guided(["straight"], per_pose_timeout=2, unknown_only=False)) == 1


# ---------------------------------------------------------------- intervals
def test_recheck_intervals_follow_settings(rt):
    w, _f, _vec, _ids = watcher(rt)
    w.s.presence_verify_sec = 10.0
    w.s.presence_unknown_recheck_sec = 10.0

    def track(state, first_seen, last_sample):
        return Track(tid=1, cx=0, cy=0, w=100, h=100, first_seen=first_seen,
                     last_seen=100.0, state=state, pid=1, last_sample=last_sample)

    assert w._due(track("known", 0.0, 100.0), 105.0) is False
    assert w._due(track("known", 0.0, 100.0), 110.0) is True
    assert w._due(track("unknown", 0.0, 100.0), 105.0) is False
    assert w._due(track("unknown", 0.0, 100.0), 110.0) is True
    assert w._due(track("new", 0.0, 100.0), 105.0) is False  # old new-track follows the unknown interval
    assert w._due(track("new", 109.5, 100.0), 109.6) is True  # a fresh face is still sampled every frame


# ---------------------------------------------------------------- full house: replace
def make_full(rt, n=2):
    rt.s.family_max_members = n
    pids = {}
    for i, name in enumerate(["Asha", "Ravi", "Meera"][:n]):
        pid = rt.store.add_person(name)
        rt.store.add_face(pid, unit(10 + i))
        pids[name] = pid
    return pids


def test_stranger_prompt_suppressed_when_family_full(rt):
    rt.s.unknown_face_mode = "ask_photo"
    make_full(rt)
    p = Presence(face_present=True, status="unknown", faces=1, unknown=1, unknown_since=time.time() - 10)
    rt.watcher = SetupWatcher(p)
    rt.faces = GuidedFaces()
    said = recorder(rt)
    rt.orch._maybe_meet_stranger(p)
    assert said == [] and rt.orch.session is None


def test_wake_word_when_full_offers_replace(rt):
    make_full(rt)
    said = setup_rt(rt)
    rt.orch.handle_utterance("sonku", "en")
    assert rt.orch.session.stage == "await_replace_offer" and "full with 2 members" in said[-1]


def test_replace_happy_path_swaps_faces(rt):
    pids = make_full(rt)
    rt.s.family_pin = "mango"
    said = setup_rt(rt)
    rt.orch.handle_utterance("sonku", "en")
    rt.orch.handle_utterance("yes", "en")
    assert rt.orch.session.stage == "await_replace_name"
    rt.orch.handle_utterance("Ravi", "en")
    assert rt.orch.session.stage == "await_replace_pin"
    rt.orch.handle_utterance("mango", "en")
    assert rt.orch.session.stage == "chat"
    assert [p["name"] for p in rt.store.list_people()] == ["Asha", "Ravi"]  # nobody added or lost
    assert all(np.allclose(e, unit(1)) for e in rt.store.faces_for(pids["Ravi"]))
    assert np.allclose(rt.store.faces_for(pids["Asha"])[0], unit(10))
    assert rt.orch.session.person_id == pids["Ravi"] and "updated" in said[-1]


def test_replace_unknown_name_and_wrong_pin_change_nothing(rt):
    pids = make_full(rt)
    rt.s.family_pin = "mango"
    said = setup_rt(rt)
    rt.orch.handle_utterance("sonku", "en")
    rt.orch.handle_utterance("yes", "en")
    rt.orch.handle_utterance("Nobody", "en")
    assert rt.orch.session.stage == "await_replace_name"  # asked again
    rt.orch.handle_utterance("Asha", "en")
    rt.orch.handle_utterance("wrongword", "en")
    assert rt.orch.session.stage == "await_replace_pin"  # one more try
    rt.orch.handle_utterance("wrongword", "en")
    assert rt.orch.session.stage == "chat" and "won't change anything" in said[-1]
    assert np.allclose(rt.store.faces_for(pids["Asha"])[0], unit(10))


def test_replace_needs_pin_and_declines_cleanly(rt):
    make_full(rt)
    rt.s.family_pin = ""
    said = setup_rt(rt)
    rt.orch.handle_utterance("sonku", "en")
    rt.orch.handle_utterance("yes", "en")
    assert rt.orch.session.stage == "chat" and "No family security word" in said[-1]
    rt.orch._end_session("test")
    rt.orch.handle_utterance("sonku", "en")
    rt.orch.handle_utterance("no", "en")
    assert rt.orch.session.stage == "chat" and "leave everyone" in said[-1]


def test_question_answered_then_replace_offered(rt):
    make_full(rt)
    said = setup_rt(rt)
    calls = stub_llm(rt)
    rt.orch.handle_utterance("sonku what's the weather", "en")
    assert calls[0][2] == "what's the weather"
    assert rt.orch.session.stage == "await_replace_offer" and "full with 2 members" in said[-1]


def test_greeting_at_setup_more_is_not_enrolled_as_name(rt):
    said = setup_rt(rt)
    rt.orch.handle_utterance("sonku remember my family", "en")
    rt.orch.handle_utterance("Asha", "en")
    rt.orch.handle_utterance("hello", "en")
    assert [p["name"] for p in rt.store.list_people()] == ["Asha"]
    assert rt.orch.session.stage == "setup_more"  # asked again, still waiting for yes/no/name


def test_setup_more_reentry_resets_answer_timer(rt):
    setup_rt(rt)
    rt.orch.handle_utterance("sonku remember my family", "en")
    rt.orch.handle_utterance("Asha", "en")  # first "Anyone else?", timer starts
    sess = rt.orch.session
    sess.stage_since -= 61  # nearly expired when the next name arrives
    rt.orch.handle_utterance("Ravi", "en")  # direct name: setup_more -> setup_name -> setup_more in one utterance
    assert sess.stage == "setup_more" and time.time() - sess.stage_since < 5
    rt.orch._check_session_expiry()
    assert rt.orch.session is sess  # the re-asked question gets its full minute


def test_setup_wizard_routes_to_replace_when_full(rt):
    make_full(rt)
    said = setup_rt(rt)
    rt.orch.handle_utterance("sonku remember my family", "en")
    assert rt.orch.session.stage == "await_replace_offer" and "full with 2 members" in said[-1]
