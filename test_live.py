"""live.py on real frames from the phone. No device needed."""

import pathlib

import cv2
import numpy as np
import pytest

import live
from account import DECK, levels
from state import MATCH_LENGTH, NOOP, OpponentModel, decode_action

FIX = pathlib.Path(__file__).parent / "fixtures"


def load(name, size=None):
    img = cv2.cvtColor(cv2.imread(str(FIX / name)), cv2.COLOR_BGR2RGB)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA) if size else img


STREAM = (540, 1206)


@pytest.mark.parametrize("size", [None, STREAM])
def test_classify_real_frames(size):
    """Measured at both phone and stream resolution: the bot sees the stream."""
    assert live.classify(load("match_1080x2412.png", size)) == "match"
    assert live.classify(load("deploy_1080x2412.png", size)) == "match"
    assert live.classify(load("home_1080x2412.png", size)) == "home"


def test_classify_unknown_screens_are_other():
    assert live.classify(np.zeros((1206, 540, 3), np.uint8)) == "other"
    assert live.classify(np.full((1206, 540, 3), 255, np.uint8)) == "other"


def test_battle_tap_lands_on_the_button():
    img = load("home_1080x2412.png")
    h, w = img.shape[:2]
    r, g, b = img[int(live.BATTLE_TAP[1] * h), int(live.BATTLE_TAP[0] * w)].astype(int)
    assert live._yellow(np.array(r), np.array(g), np.array(b))


def test_planning_time_leaves_room_for_a_full_horizon():
    """In overtime an unclamped sim is already over, every rollout scores 0
    and the planner holds forever."""
    import plan
    assert live.planning_time(30.0) == 30.0
    assert live.planning_time(MATCH_LENGTH + 60) + plan.HORIZON < MATCH_LENGTH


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
