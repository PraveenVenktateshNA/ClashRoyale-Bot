"""live.py on real frames from the phone. No device needed."""

import pathlib

import cv2
import numpy as np
import pytest

import live
from account import DECK, levels
from state import NOOP, OpponentModel, decode_action

FIX = pathlib.Path(__file__).parent / "fixtures"


def load(name, size=None):
    if not (FIX / name).exists():
        pytest.skip("fixture screenshots are kept out of git (they show player names)")
    img = cv2.cvtColor(cv2.imread(str(FIX / name)), cv2.COLOR_BGR2RGB)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA) if size else img


STREAM = (540, 1206)


@pytest.mark.parametrize("size", [None, STREAM])
def test_classify_real_frames(size):
    """Measured at both phone and stream resolution: the bot sees the stream."""
    assert live.classify(load("match_1080x2412.png", size)) == "match"
    assert live.classify(load("deploy_1080x2412.png", size)) == "match"
    assert live.classify(load("home_1080x2412.png", size)) == "home"


def test_classify_the_result_screen():
    assert live.classify(load("result_540x1206.png")) == "result"


def test_result_needs_the_banners_not_just_blue_where_ok_sits():
    """OK's spot is the top of the blue card tray during a match. Judging the
    result screen by the button alone ends matches early and taps slot 1."""
    img = load("match_1080x2412.png", STREAM).copy()
    h, w = img.shape[:2]
    img[int(0.93 * h):, :] = 0          # hide the elixir drop: not a match
    assert live.classify(img) != "result"


def test_ok_tap_lands_on_the_button():
    """The centre pixel is the white lettering; the area around it is button."""
    img = load("result_540x1206.png")
    x, y = live.OK_TAP
    button = lambda r, g, b: (b > 200) & (r < 140) & (g > 130)
    assert live._frac(img, (x - 0.03, x + 0.03, y - 0.004, y + 0.004), button) > 0.5


def test_classify_unknown_screens_are_other():
    assert live.classify(np.zeros((1206, 540, 3), np.uint8)) == "other"
    assert live.classify(np.full((1206, 540, 3), 255, np.uint8)) == "other"


def test_battle_tap_lands_on_the_button():
    img = load("home_1080x2412.png")
    h, w = img.shape[:2]
    r, g, b = img[int(live.BATTLE_TAP[1] * h), int(live.BATTLE_TAP[0] * w)].astype(int)
    assert live._yellow(np.array(r), np.array(g), np.array(b))


def test_the_upgrade_screen_is_not_a_match():
    """It has the elixir drop's pink and once started a match that never was."""
    assert live.really_a_match(load("match_1080x2412.png", STREAM))
    assert not live.really_a_match(np.full((1206, 540, 3), (40, 90, 170), np.uint8))


def test_a_spell_in_the_air_blocks_the_next_one():
    from cards import BY_NAME
    m = live.Mind()
    m.mine.append(dict(card=BY_NAME["Arrows"].id, x=3, y=10, t=10.0, slot=0, landed=None))
    assert not m.spells_ok(11.0) and m.spells_ok(13.0)


def test_a_refused_card_is_noticed():
    from cards import BY_NAME
    k, g = BY_NAME["Knight"].id, BY_NAME["Giant"].id
    m = live.Mind()
    m.mine.append(dict(card=k, x=3, y=20, t=10.0, slot=1, landed=None))
    assert m.pending([], 10.2)
    assert m.check_landed([g, k, g, g], 11.0)[0]["landed"] is False
    assert not m.pending([], 11.0)


def test_decide_on_a_real_frame_returns_a_playable_card():
    """The match fixture: 10 elixir, hand Arrows / Mini P.E.K.K.A / Archers /
    Minions. Whatever it picks must be in hand and tappable by slot."""
    img = load("match_1080x2412.png", STREAM)
    st, slots, p, blind = live.decide(img, 80.0, OpponentModel(), levels())
    assert st.own_elixir == pytest.approx(10.0, abs=0.3)
    assert len(slots) == 4 and None not in slots
    assert p is not None
    if p.action != NOOP:
        assert decode_action(p.action)[0] in slots
    assert blind is None, "every slot is named, nothing to play blind"


def test_decide_plays_an_unnamed_card_rather_than_waste_elixir():
    img = load("match_1080x2412.png", STREAM)
    st, slots, p, blind = live.decide(img, 80.0, OpponentModel(), levels())
    # Same frame with no templates at all: nothing can be planned.
    import perceive
    real = perceive.load_templates
    perceive.load_templates = lambda: {}
    try:
        st, slots, p, blind = live.decide(img, 80.0, OpponentModel(), levels())
    finally:
        perceive.load_templates = real
    assert slots == [None] * 4 and p is None
    assert blind == 0, "full elixir and an unnamed card: play it"


# ------------------------------------------------------------ match videos

def _fake_session(tmp_path, matches, length=30):
    import json, subprocess
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    f"testsrc=size=270x600:rate=30:duration={length}",
                    "-c:v", "libx264", "-g", "30", str(tmp_path / "video.mkv")],
                   check=True)
    with open(tmp_path / "log.jsonl", "w") as f:
        for n, a, b in matches:
            f.write(json.dumps({"kind": "match_start", "n": n,
                                "video": "video.mkv", "video_s": a}) + "\n")
            if b is not None:
                f.write(json.dumps({"kind": "match_end", "n": n,
                                    "video": "video.mkv", "video_s": b}) + "\n")
    return tmp_path


def test_each_match_gets_its_own_video(tmp_path):
    d = _fake_session(tmp_path, [(1, 10.0, 20.0)])
    clips = live.cut_matches(d)
    assert [c.name for c in clips] == ["match_01.mkv"]
    want = 10.0 + live.PRE_ROLL + live.POST_ROLL
    assert live._duration(clips[0]) == pytest.approx(want, abs=1.5)
    assert (d / "video.mkv").exists(), "the full run is kept by default"


def test_full_recording_removed_only_on_request(tmp_path):
    d = _fake_session(tmp_path, [(1, 10.0, 20.0)])
    assert live.cut_matches(d, keep_full=False)
    assert not (d / "video.mkv").exists()


def test_full_recording_kept_if_a_match_never_ended(tmp_path):
    """A crash mid-match leaves no end time; nothing may be thrown away."""
    d = _fake_session(tmp_path, [(1, 5.0, 12.0), (2, 18.0, None)])
    clips = live.cut_matches(d)
    assert [c.name for c in clips] == ["match_01.mkv"]
    assert (d / "video.mkv").exists()


def test_stream_records_parts_rather_than_overwriting():
    import stream
    s = stream.Stream(record="/nonexistent/video.mkv")
    first, second = s._record_args()[-1], s._record_args()[-1]
    assert first.endswith("video.mkv") and second.endswith("video_part2.mkv")
    assert stream.Stream()._record_args() == []


# ------------------------------------------- the whole loop, without a phone

class _Clock:
    """Virtual time for run(): sleeps and frame grabs advance it, so a
    two-match session replays in a second of real time."""
    def __init__(self):
        self.t = 0.0
    def perf_counter(self):
        return self.t
    def sleep(self, s):
        self.t += s
    def time(self):
        return 1.8e9 + self.t
    def strftime(self, fmt):
        import time
        return time.strftime(fmt)


def test_run_plays_back_to_back_matches(tmp_path, monkeypatch):
    import stream, capture
    clock = _Clock()
    home = load("home_1080x2412.png", STREAM)
    match = load("match_1080x2412.png", STREAM)
    result = cv2.resize(load("result_540x1206.png"), STREAM)
    blank = np.zeros_like(match)
    taps, plays = [], []
    script = {"phase": "home", "since": 0.0}

    def screen_now():
        """home -(Battle)-> 8s matchmaking -> 20s match -> 3s crowns ->
        result -(OK)-> 2s -> home. Taps drive the transitions, like the game."""
        t, ph = clock.t, script["phase"]
        dt = t - script["since"]
        nxt = {"queue": (8, "match"), "match": (20, "crowns"),
               "crowns": (3, "result"), "leaving": (2, "home")}
        if ph in nxt and dt > nxt[ph][0]:
            script.update(phase=nxt[ph][1], since=t)
        return {"home": home, "queue": blank, "match": match, "crowns": blank,
                "result": result, "leaving": blank}[script["phase"]]

    def tap(x, y):
        taps.append((script["phase"], x, y))
        if script["phase"] == "home":
            script.update(phase="queue", since=clock.t)
        elif script["phase"] == "result":
            script.update(phase="leaving", since=clock.t)

    class FakeStream:
        def __init__(self, record=None, **kw):
            self.parts, self.started = [pathlib.Path(record)], 0.0
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass
        def wait_first(self, timeout=0):
            return 0.0
        def latest(self):
            clock.t += 0.05
            return screen_now()

    monkeypatch.setattr(live, "time", clock)
    monkeypatch.setattr(stream, "Stream", FakeStream)
    monkeypatch.setattr(capture, "require_device", lambda: "fake")
    monkeypatch.setattr(capture, "tap", tap)
    monkeypatch.setattr(capture, "act", lambda a, s, sh: plays.append(a))
    monkeypatch.setattr(capture, "deploy", lambda *a, **k: plays.append(a))
    monkeypatch.setattr(live, "phone_shape", lambda: (2412, 1080))
    monkeypatch.setattr(live, "SESSIONS", tmp_path)
    monkeypatch.setattr(live.Recorder.__init__, "__defaults__", (tmp_path, None))

    d = live.run(matches=2, units=False, seconds=300, verbose=False)
    import json
    log = [json.loads(l) for l in open(d / "log.jsonl")]
    kinds = [r["kind"] for r in log if r["kind"] != "frame"]
    ends = [r for r in log if r["kind"] == "match_end"]

    assert [r["how"] for r in ends] == ["result screen", "result screen"]
    assert kinds.count("battle_pressed") == 2, "Battle once per match, no more"
    assert kinds.count("ok_pressed") == 1      # after the last match the result screen is left alone
    assert [p for p, *_ in taps] == ["home", "result", "home"], \
        "only ever taps Battle on home and OK on the result screen"
    assert plays, "it played cards during the matches"
    readings = [r for r in log if r["kind"] == "reading"]
    assert len(readings) >= len(plays) and all(r["frame"] for r in readings), \
        "every decision logs what it read, tied to a saved frame"
    assert script["phase"] == "result", "stopped on the result screen after the 2nd match, nothing pressed"


def test_run_stops_on_a_screen_it_does_not_know(tmp_path, monkeypatch):
    """A chest, an offer, a popup: wait, never tap blind, then save and stop."""
    import stream, capture
    clock = _Clock()
    blank = np.zeros((1206, 540, 3), np.uint8)
    taps = []

    class FakeStream:
        def __init__(self, record=None, **kw):
            self.parts, self.started = [pathlib.Path(record)], 0.0
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass
        def wait_first(self, timeout=0):
            return 0.0
        def latest(self):
            clock.t += 0.05
            return blank

    monkeypatch.setattr(live, "time", clock)
    monkeypatch.setattr(stream, "Stream", FakeStream)
    monkeypatch.setattr(capture, "require_device", lambda: "fake")
    monkeypatch.setattr(capture, "tap", lambda x, y: taps.append((x, y)))
    monkeypatch.setattr(live, "phone_shape", lambda: (2412, 1080))
    monkeypatch.setattr(live.Recorder.__init__, "__defaults__", (tmp_path, None))

    d = live.run(matches=0, units=False, seconds=600, verbose=False)
    assert taps == []
    assert list(d.glob("stuck_*.png")), "the unknown screen is saved to teach it"
    assert clock.t < live.STUCK_LIMIT + 5


def test_every_deck_card_has_a_hand_template():
    """Without one, the planner cannot see the card at all: Giant sat unplayed
    in slot 3 for most of the first two matches."""
    import perceive
    from cards import BY_ID
    assert {BY_ID[c].name for c in DECK} <= set(perceive.load_templates())
