"""Checks on the perception layer. Run: python -m pytest test_perceive.py -q

Anchored on a real frame in fixtures/, captured from a OnePlus 11 mid-match.
Its true values are printed on the screen itself, which is what makes it a
test rather than a snapshot of whatever the code happened to output:

    our left   DESTROYED      enemy left   1400 / 1400
    our right   548 / 1400    enemy right  1400 / 1400
    our king   1851 / 2400    enemy king   undamaged (no bar drawn)
    elixir     10
"""

import pathlib

import numpy as np
import pytest
from PIL import Image

import perceive
from cards import BY_NAME
from perceive import (BARS, absolute_tower_hp, read_elixir, read_hand,
                      read_tower_fracs, save_templates)
from state import ELIXIR_MAX

FIX = pathlib.Path(__file__).parent / "fixtures" / "match_1080x2412.png"
TRUTH = {"our": [0.0, 548/1400, 1851/2400], "enemy": [1.0, 1.0, 1.0]}


@pytest.fixture(scope="module")
def frame():
    if not FIX.exists():
        pytest.skip("fixture screenshots are kept out of git (they show player names)")
    return np.asarray(Image.open(FIX).convert("RGB"))


# --------------------------------------------------------------- towers

def test_our_tower_fractions_match_the_printed_values(frame):
    got = read_tower_fracs(frame, ours=True)
    for name, g, t in zip(("left", "right", "king"), got, TRUTH["our"]):
        assert abs(g - t) < 0.03, f"{name}: read {g:.3f}, printed {t:.3f}"


def test_enemy_tower_fractions_match_the_printed_values(frame):
    got = read_tower_fracs(frame, ours=False)
    for name, g, t in zip(("left", "right", "king"), got, TRUTH["enemy"]):
        assert abs(g - t) < 0.03, f"{name}: read {g:.3f}, printed {t:.3f}"


def test_a_destroyed_princess_tower_reads_zero(frame):
    assert read_tower_fracs(frame, ours=True)[0] == 0.0


def test_an_undamaged_king_reads_full_not_destroyed(frame):
    """Clash Royale draws no bar on an undamaged King Tower. Reading that as
    0.0 would tell the bot it had already won."""
    assert read_tower_fracs(frame, ours=False)[2] == 1.0


def test_absolute_hp_uses_the_confirmed_maxima(frame):
    hp = absolute_tower_hp(read_tower_fracs(frame, ours=True))
    assert hp[0] == 0
    assert abs(hp[1] - 548) < 40, hp
    assert abs(hp[2] - 1851) < 60, hp
    assert absolute_tower_hp([1.0, 1.0, 1.0]) == [1400, 1400, 2400]


def test_king_scales_with_king_level():
    assert absolute_tower_hp([1.0, 1.0, 1.0], king_level=2) == [1540, 1540, 2640]


def test_every_bar_rect_is_inside_the_frame():
    for name, (x0, x1, y0, y1) in BARS.items():
        assert 0.0 <= x0 < x1 <= 1.0, name
        assert 0.0 <= y0 < y1 <= 1.0, name


def test_bar_rects_are_resolution_independent(frame):
    """Halving the frame must not change the reading by much; the rects are
    fractions, so a different phone resolution should still work."""
    small = np.asarray(Image.fromarray(frame).resize((540, 1206)))
    a = read_tower_fracs(frame, ours=True)
    b = read_tower_fracs(small, ours=True)
    for x, y in zip(a, b):
        assert abs(x - y) < 0.06, (a, b)


# --------------------------------------------------------------- elixir

def test_elixir_reads_full(frame):
    assert read_elixir(frame) == pytest.approx(10.0)


def test_elixir_is_clamped_and_quantised(frame):
    e = read_elixir(frame)
    assert 0.0 <= e <= ELIXIR_MAX
    assert e * 2 == int(e * 2), "half-elixir resolution"


def test_empty_frame_reads_no_elixir():
    assert read_elixir(np.zeros((2412, 1080, 3), np.uint8)) == 0.0


# --------------------------------------------------------------- hand

def test_hand_is_unknown_without_templates(frame, monkeypatch):
    monkeypatch.setattr(perceive, "load_templates", dict)
    ids, scores = read_hand(frame)
    assert ids == [None]*4 and scores == [0.0]*4


def test_templates_roundtrip_and_match_themselves(frame, tmp_path, monkeypatch):
    monkeypatch.setattr(perceive, "TEMPLATE_DIR", tmp_path)
    names = ["Knight", "Archers", "Giant", "Minions"]
    saved = save_templates(frame, names)
    assert saved == sorted(names)
    ids, scores = read_hand(frame)
    assert ids == [BY_NAME[n].id for n in names], "a frame must match itself"
    assert min(scores) > 0.95


def test_unknown_card_name_is_rejected(frame, tmp_path, monkeypatch):
    monkeypatch.setattr(perceive, "TEMPLATE_DIR", tmp_path)
    with pytest.raises(ValueError, match="unknown card"):
        save_templates(frame, ["Knight", "Hog Ridder", None, None])


def test_slots_have_distinguishable_signatures(frame):
    """If two slots produced the same signature, template matching could not
    tell any two cards apart."""
    sigs = [perceive._signature(perceive._slot_crop(frame, s)) for s in range(4)]
    for i in range(4):
        for j in range(i+1, 4):
            assert sigs[i] @ sigs[j] < 0.995, f"slots {i} and {j} look identical"


# --------------------------------------------------------------- units

def test_unit_detection_is_wired_to_the_detector(frame, monkeypatch):
    """perceive delegates to detect.py rather than inventing units. The
    detector itself needs weights that are not in the repo, so this checks
    the wiring, not the model."""
    import detect
    from state import Unit
    sentinel = [Unit(card_id=0, team=-1, x=5, y=5, hp_frac=1.0)]
    monkeypatch.setattr(detect, "detect", lambda img, **kw: sentinel)
    assert perceive.detect_units(frame) is sentinel


def test_perceive_with_units_uses_the_detector(frame, monkeypatch):
    import detect
    from state import Unit
    monkeypatch.setattr(detect, "detect",
                        lambda img, **kw: [Unit(0, -1, 5, 5, 1.0)])
    st = perceive.perceive(frame, t=1.0, with_units=True)
    assert len(st.units) == 1 and st.units[0].team == -1


# --------------------------------------------------------------- assembly

def test_perceive_builds_a_usable_state(frame):
    st = perceive.perceive(frame, t=42.0)
    assert st.t == 42.0
    assert st.own_elixir == pytest.approx(10.0)
    assert len(st.own_towers) == 3 and len(st.enemy_towers) == 3
    assert st.own_towers[0] == 0.0, "our left tower is destroyed in this frame"
    assert st.units == [], "units need a detector; perceive must not invent any"
    sp, v = st.to_tensor()
    assert sp.shape[0] > 0 and v.shape[0] > 0, "the policy can consume it"


def test_perceive_does_not_call_the_detector_by_default(frame):
    perceive.perceive(frame, t=0.0)          # must not raise NotImplementedError


def test_perceive_carries_the_opponent_model_across_frames(frame):
    from state import OpponentModel
    opp = OpponentModel(elixir=7.0)
    opp.observe_play(t=3.0, card_id=BY_NAME["Giant"].id)
    st = perceive.perceive(frame, t=10.0, enemy=opp)
    assert st.enemy is opp, "the opponent model is accumulated, not re-read"
    assert st.enemy.cards_seen == [BY_NAME["Giant"].id]


# ------------------------------------------------------- greyed-out cards

def _fix(name):
    import cv2, pathlib
    p = pathlib.Path(__file__).parent / "fixtures" / name
    if not p.exists():
        pytest.skip("fixture screenshots are kept out of git (they show player names)")
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def _names(ids):
    from cards import BY_ID
    return [BY_ID[i].name if i is not None else None for i in ids]


def test_greyed_cards_are_read_so_the_planner_knows_its_whole_hand():
    """Unaffordable cards are drawn grey. Read them anyway: the planner should
    know Giant is coming before it can pay for it, not discover it then.
    Hands read by eye off real frames from the bot's second match."""
    ids, _, grey = perceive.read_hand_detail(_fix("greyhand_b_540x1206.png"))
    assert _names(ids) == ["Knight", "Fireball", "Giant", "Mini P.E.K.K.A"]
    assert grey == [False, True, True, True]


def test_the_empty_deploying_slot_is_not_a_grey_card():
    ids, _, grey = perceive.read_hand_detail(_fix("greyhand_a_540x1206.png"))
    assert _names(ids) == ["Fireball", None, "Giant", "Arrows"]
    assert grey == [True, False, True, False]


def test_without_grey_templates_greyed_cards_are_unknown_not_guessed():
    ids, _, grey = perceive.read_hand_detail(_fix("greyhand_b_540x1206.png"), grey={})
    assert _names(ids)[0] == "Knight" and _names(ids)[1:] == [None] * 3


# ------------------------------------------------------- tower smoothing

def test_tower_filter_never_heals_and_locks_destruction():
    f = perceive.TowerFilter()
    for _ in range(5):
        f.update([0.0, 0.6, 1.0])          # left tower destroyed
    assert f.destroyed() == [True, False]
    # enemy troops' red HP bars over the rubble read as a full bar
    for _ in range(5):
        v = f.update([0.98, 0.6, 1.0])
    assert v[0] == 0.0 and f.destroyed() == [True, False]


def test_tower_filter_ignores_one_bad_frame():
    f = perceive.TowerFilter()
    for _ in range(4):
        f.update([0.8, 1.0, 1.0])
    v = f.update([0.0, 1.0, 1.0])          # one frame of a spell flash
    assert v[0] == 0.8


def test_dull_empty_bar_is_not_fill():
    """The empty part of our bar has a lighter strip, (89, 122, 160), that the
    old rule counted as fill: 87 HP read as 85%."""
    crop = np.zeros((18, 68, 3), np.uint8)
    crop[:] = (57, 77, 110)                # empty bar
    crop[12] = (89, 122, 160)              # highlight strip
    crop[4:10, :4] = (10, 154, 227)        # a sliver of real fill
    assert perceive._bar_fill(crop, ours=True) < 0.1


def test_tower_filter_does_not_kill_a_flashing_tower():
    f = perceive.TowerFilter()
    for v in (0.5, 0.0, 0.0, 0.5, 0.0, 0.5, 0.5):   # hit flashes read as empty
        out = f.update([1.0, v, 1.0])
    assert out[1] == 0.5 and f.destroyed() == [False, False]
