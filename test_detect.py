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
    for c in CARDS[:12]:
        assert c.name in detect.CLASS_OF, c.name
    # Two vocabularies, pretrained and fine-tuned, both over our 12 cards.
    assert len(detect.CARD_OF) == 24
    assert set(detect.CARD_OF.values()) == {c.id for c in CARDS[:12]}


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
    assert {detect.CARD_OF[n] for n in allowed} == {c.id for c in CARDS[:12]}


def test_allowed_classes_narrows_with_a_deck():
    deck = [BY_NAME["Knight"].id, BY_NAME["Giant"].id]
    assert detect.allowed_classes(deck) == {"knight", "giant", "Knight", "Giant"}


def test_arena_box_without_an_aspect_is_our_arena_rect():
    x0, y0, x1, y1 = detect.arena_box(SHAPE, aspect=None)
    h, w = SHAPE[:2]
    assert x0 == pytest.approx(L.arena_left * w, abs=2)
    assert y1 == pytest.approx(L.arena_bottom * h, abs=2)
    assert x1 > x0 and y1 > y0


def test_arena_box_grows_to_the_training_aspect():
    """The detector trained on crops of aspect 0.647, read from the dataset's
    own layout.json. Our rect is 0.713, so it must grow vertically; feeding
    0.713 squashes every sprite by 10% in the resize."""
    x0, y0, x1, y1 = detect.arena_box(SHAPE)
    assert (x1 - x0) / (y1 - y0) == pytest.approx(detect.TRAIN_ASPECT, abs=0.01)
    base = detect.arena_box(SHAPE, aspect=None)
    assert (y1 - y0) > (base[3] - base[1]), "grew in height, not width"
    assert (x1 - x0) == pytest.approx(base[2] - base[0], abs=2)


def test_arena_box_stays_centred_on_the_arena():
    grown = detect.arena_box(SHAPE)
    base = detect.arena_box(SHAPE, aspect=None)
    assert (grown[1] + grown[3]) / 2 == pytest.approx((base[1] + base[3]) / 2, abs=2)


def test_arena_box_is_clamped_to_the_frame():
    for asp in (0.3, 0.647, 1.5):
        x0, y0, x1, y1 = detect.arena_box(SHAPE, aspect=asp)
        assert 0 <= x0 < x1 <= SHAPE[1]
        assert 0 <= y0 < y1 <= SHAPE[0]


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
    units = detect.detect(img, aspect=None)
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


def test_both_class_vocabularies_map_to_the_same_card():
    """The pretrained model says `mini-pekka`; our fine-tune says
    `Mini P.E.K.K.A`. Both must reach the same card id and pass the filter."""
    from cards import BY_NAME
    for ours, theirs in detect.CLASS_OF.items():
        assert detect.CARD_OF[ours] == detect.CARD_OF[theirs] == BY_NAME[ours].id
    allowed = detect.allowed_classes()
    assert "Mini P.E.K.K.A" in allowed and "mini-pekka" in allowed


# ------------------------------------------------------- team from badges

def _badge_frame(colour):
    img = np.full((896, 568, 3), (110, 170, 60), np.uint8)     # grass
    if colour is not None:
        img[188:202, 293:307] = colour                          # badge above
        img[192:198, 298:302] = (255, 255, 255)                 # level digit
    return img


def test_red_badge_means_enemy():
    assert detect.team_by_badge(_badge_frame((185, 40, 85)), (280, 205, 320, 255)) == -1


def test_blue_badge_means_ours():
    assert detect.team_by_badge(_badge_frame((45, 150, 230)), (280, 205, 320, 255)) == +1


def test_no_badge_means_ours():
    """Our units only show a badge once damaged; the enemy's always do."""
    assert detect.team_by_badge(_badge_frame(None), (280, 205, 320, 255)) == +1


def test_badge_rule_on_hand_labelled_match():
    """Measured against the hand-labelled sides of match 7 (session frames are
    local only, so this skips on a fresh clone)."""
    import json, pathlib
    from PIL import Image
    import label
    root = pathlib.Path(__file__).parent
    ses = root / "sessions" / "20261202-235752"
    if not ses.exists():
        pytest.skip("session frames are kept out of git")
    gt = json.loads((root / "labels" / "20261202-235752_match_07.json").read_text())
    right = total = 0
    for f, units in gt.items():
        if not units:
            continue
        crop = label.model_crop(np.asarray(Image.open(ses / f).convert("RGB")))
        for u in units:
            right += detect.team_by_badge(crop, u["box"]) == u["team"]
            total += 1
    assert total == 158 and right / total >= 0.85, f"{right}/{total}"


def test_side_tracker_outvotes_a_single_wrong_frame():
    from state import Unit
    tr = detect.SideTracker()
    giant = BY_NAME["Giant"].id
    seq = [-1, -1, +1, -1, +1, -1]          # badge misses on an enemy Giant
    for i, team in enumerate(seq):
        out = tr.update([Unit(card_id=giant, team=team, x=14.0, y=18.0 + 0.3 * i, hp_frac=1.0)])
        if i >= 2:
            assert out[0].team == -1


def test_side_tracker_does_not_merge_far_units():
    from state import Unit
    tr = detect.SideTracker()
    k = BY_NAME["Knight"].id
    tr.update([Unit(card_id=k, team=-1, x=3.0, y=10.0, hp_frac=1.0)])
    out = tr.update([Unit(card_id=k, team=+1, x=14.0, y=25.0, hp_frac=1.0)])
    assert out[0].team == +1
