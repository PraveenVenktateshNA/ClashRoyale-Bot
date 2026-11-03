"""Checks on unit detection. Run: python -m pytest test_detect.py -q

The model weights are not in the repo (6.6MB, downloaded separately), so
these test the glue: the crop, the tile mapping, the class table and the
team rule. Those are where a silent error would put a real unit on the
wrong tile or the wrong side.
"""

import numpy as np
import pytest

import detect
from cards import BY_NAME, CARDS
from capture import LAYOUT as L
from state import ARENA_H, ARENA_W

SHAPE = (2412, 1080, 3)


def test_every_arena_1_card_has_a_detector_class():
    for c in CARDS:
        assert c.name in detect.CLASS_OF, c.name
    assert len(detect.CARD_OF) == 12


def test_class_table_round_trips_to_our_card_ids():
    for our, theirs in detect.CLASS_OF.items():
        assert detect.CARD_OF[theirs] == BY_NAME[our].id


def test_towers_and_ui_are_not_units():
    """`clock` is the circle under a landing card, not a troop. Treating it
    as a unit would put a phantom enemy wherever anyone deploys."""
    for n in ("clock", "elixir", "king-tower", "queen-tower"):
        assert n in detect.NOT_UNITS
    assert not (detect.NOT_UNITS & set(detect.CARD_OF)), "no overlap"


def test_allowed_classes_is_arena_1_only():
    allowed = detect.allowed_classes()
    assert "electro-giant" not in allowed, "impossible at 0-400 trophies"
    assert "giant" in allowed and "knight" in allowed
    assert len(allowed) == 12


def test_allowed_classes_narrows_with_a_deck():
    deck = [BY_NAME["Knight"].id, BY_NAME["Giant"].id]
    assert detect.allowed_classes(deck) == {"knight", "giant"}


def test_arena_box_covers_the_arena():
    x0, y0, x1, y1 = detect.arena_box(SHAPE, margin=(0.0, 0.0))
    h, w = SHAPE[:2]
    assert x0 == pytest.approx(L.arena_left * w, abs=2)
    assert y1 == pytest.approx(L.arena_bottom * h, abs=2)
    assert x1 > x0 and y1 > y0


def test_arena_box_margin_expands_and_clamps():
    big = detect.arena_box(SHAPE, margin=(0.10, 0.10))
    base = detect.arena_box(SHAPE, margin=(0.0, 0.0))
    assert big[0] <= base[0] and big[2] >= base[2]
    assert all(0 <= v for v in big)
    assert big[2] <= SHAPE[1] and big[3] <= SHAPE[0]


def test_negative_margin_shrinks_the_crop():
    tight = detect.arena_box(SHAPE, margin=(0.0, -0.05))
    base = detect.arena_box(SHAPE, margin=(0.0, 0.0))
    assert tight[1] > base[1] and tight[3] < base[3]


def test_team_is_decided_by_half():
    assert detect.team_by_half(ARENA_H - 1) == +1, "bottom is ours"
    assert detect.team_by_half(0) == -1, "top is theirs"
    assert detect.team_by_half(ARENA_H / 2) == +1
    assert detect.team_by_half(ARENA_H / 2 - 0.1) == -1


def test_missing_weights_say_how_to_get_them(monkeypatch, tmp_path):
    detect._model = None
    with pytest.raises(FileNotFoundError, match="huggingface"):
        detect.load(weights=tmp_path / "nope.pt")


def test_detect_maps_boxes_to_tiles(monkeypatch):
    """A box at the centre of the crop must land at the centre of the arena.
    An error here puts every unit on the wrong tile, and nothing downstream
    would notice."""
    class Boxes:
        xyxy = [np.array([284.0, 448.0, 300.0, 460.0])]   # centre-ish of 568x896
        cls = [0]
        conf = [0.9]
    class Res:
        boxes = Boxes()
    class FakeModel:
        names = {0: "knight"}
        def predict(self, *a, **k): return [Res()]
    monkeypatch.setattr(detect, "load", lambda *a, **k: FakeModel())

    img = np.zeros(SHAPE, np.uint8)
    units = detect.detect(img, margin=(0.0, 0.0))
    assert len(units) == 1
    u = units[0]
    assert u.card_id == BY_NAME["Knight"].id
    assert abs(u.x - (ARENA_W/2 - 0.5)) < 1.2, u.x
    assert abs(u.y - (ARENA_H/2 - 0.5)) < 1.5, u.y


def test_unfieldable_classes_are_recorded_not_silently_dropped(monkeypatch):
    """Filtering a wrong class deletes a REAL unit. On our test frame the
    card we had just deployed came back as `electro-giant` and restriction
    removed it outright. The loss must at least be visible."""
    class Boxes:
        xyxy = [np.array([284.0, 448.0, 300.0, 460.0])]
        cls = [0]
        conf = [0.72]
    class Res:
        boxes = Boxes()
    class FakeModel:
        names = {0: "electro-giant"}
        def predict(self, *a, **k): return [Res()]
    monkeypatch.setattr(detect, "load", lambda *a, **k: FakeModel())

    units = detect.detect(np.zeros(SHAPE, np.uint8))
    assert units == []
    assert detect.detect.last_dropped == [("electro-giant", pytest.approx(0.72))]
