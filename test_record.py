"""Checks on the recorder. Run: python -m pytest test_record.py -q

No device and no stream: the pieces that decide whether a label is correct
are pure functions over frames and hands, so they are tested directly.
"""

import json
import pathlib

import numpy as np
import pytest
from PIL import Image

import record
from cards import BY_NAME
from capture import LAYOUT as L
from record import Play, _hand_change, locate_play

KNIGHT, GIANT = BY_NAME["Knight"].id, BY_NAME["Giant"].id
ARCHERS, ARROWS = BY_NAME["Archers"].id, BY_NAME["Arrows"].id


# --------------------------------------------------------------- hand diffs

def test_a_card_leaving_the_hand_is_a_play():
    before = [KNIGHT, GIANT, ARCHERS, ARROWS]
    after = [BY_NAME["Minions"].id, GIANT, ARCHERS, ARROWS]
    assert _hand_change(before, after) == [KNIGHT]


def test_no_change_is_no_play():
    hand = [KNIGHT, GIANT, ARCHERS, ARROWS]
    assert _hand_change(hand, list(hand)) == []


def test_reordering_the_hand_is_not_a_play():
    """Slots shuffle as cards cycle. Only a card actually LEAVING counts, or
    every cycle would be logged as a phantom deploy."""
    before = [KNIGHT, GIANT, ARCHERS, ARROWS]
    assert _hand_change(before, [ARROWS, ARCHERS, GIANT, KNIGHT]) == []


def test_unreadable_slots_do_not_invent_plays():
    """A slot perception could not identify comes back as None. That is
    missing information, not a played card."""
    assert _hand_change([KNIGHT, None, ARCHERS, None], [KNIGHT, ARCHERS]) == []
    assert _hand_change(None, [KNIGHT]) == []
    assert _hand_change([KNIGHT], None) == []


def test_two_cards_leaving_at_once_are_both_reported():
    before = [KNIGHT, GIANT, ARCHERS, ARROWS]
    after = [ARCHERS, ARROWS]
    assert sorted(_hand_change(before, after)) == sorted([KNIGHT, GIANT])


# --------------------------------------------------------------- locating

def _session_with(tmp_path, box=None, size=(1206, 540)):
    d = tmp_path / "s"
    (d / "frames").mkdir(parents=True)
    h, w = size
    a = np.full((h, w, 3), 90, np.uint8)
    a[:, :, 1] = 150                                  # flat green arena
    b = a.copy()
    if box:
        x0, y0, x1, y1 = box
        b[y0:y1, x0:x1] = (240, 30, 30)               # a unit appears
    Image.fromarray(a).save(d / "frames" / "00000.jpg", quality=95)
    Image.fromarray(b).save(d / "frames" / "00001.jpg", quality=95)
    return d


def test_a_new_unit_is_located_where_it_appeared(tmp_path):
    h, w = 1206, 540
    cx, cy = L.tile_px(9, 22, w, h)
    d = _session_with(tmp_path, box=(cx-18, cy-18, cx+18, cy+18))
    got = locate_play(d, {"frame_before": 0, "frame_after": 1})
    assert got is not None
    mx, my = (got[0]+got[2]) / 2, (got[1]+got[3]) / 2
    assert abs(mx - cx) < 25 and abs(my - cy) < 25, (got, (cx, cy))


def test_an_unchanged_board_locates_nothing(tmp_path):
    d = _session_with(tmp_path, box=None)
    assert locate_play(d, {"frame_before": 0, "frame_after": 1}) is None


def test_changes_outside_the_arena_are_ignored(tmp_path):
    """The elixir bar and the timer change constantly. A label drawn around
    the elixir bar would poison the dataset."""
    h, w = 1206, 540
    d = tmp_path / "s"
    (d / "frames").mkdir(parents=True)
    a = np.full((h, w, 3), 90, np.uint8); a[:, :, 1] = 150
    b = a.copy()
    b[int(0.95*h):, :] = (255, 0, 255)         # elixir bar, below the arena
    Image.fromarray(a).save(d / "frames" / "00000.jpg", quality=95)
    Image.fromarray(b).save(d / "frames" / "00001.jpg", quality=95)
    assert locate_play(d, {"frame_before": 0, "frame_after": 1}) is None


# --------------------------------------------------------------- bookkeeping

def test_play_records_what_a_label_needs():
    p = Play(t=12.5, card_id=KNIGHT, card="Knight", frame_before=3,
             frame_after=7)
    assert p.card_id == KNIGHT and p.source == "ours"
    assert p.frame_after > p.frame_before, "a card lands after it is played"
    assert p.tile is None, "position comes from differencing, not the hand"


def test_land_delay_matches_the_games_deploy_delay():
    from state import DEPLOY_DELAY
    assert record.LAND_DELAY == pytest.approx(DEPLOY_DELAY, abs=0.3), \
        "we wait for the card to actually appear before differencing"


def test_default_fps_is_not_the_stream_rate():
    """Saving all 60fps would be near-duplicate frames: disk cost without
    teaching the detector anything."""
    assert record.DEFAULT_FPS <= 10
