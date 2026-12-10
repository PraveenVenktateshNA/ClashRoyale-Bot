"""Checks on the fine-tuning data and the weights switch. No training run."""

import json
import pathlib

import detect
import train_own

ROOT = pathlib.Path(__file__).parent


def test_live_class_list_is_a_prefix_of_the_permanent_one():
    """The head keeps its pretrained weights only if old ids stay valid."""
    live = train_own.class_names()
    full = [l.strip() for l in open(ROOT / "labels" / "classes.txt") if l.strip()]
    assert len(full) == 208 and full[:len(live)] == live


def test_every_training_label_is_a_live_class():
    names = set(train_own.class_names())
    frames = json.loads(train_own.LABELS.read_text())
    assert len(frames) == 178
    used = {l["cls"] for labs in frames.values() for l in labs}
    assert used <= names
    assert used == {"knight", "archer", "giant", "minion", "musketeer", "mini-pekka"}


def test_training_boxes_lie_inside_the_arena_crop():
    W, H = detect.MODEL_INPUT
    for labs in json.loads(train_own.LABELS.read_text()).values():
        for l in labs:
            x0, y0, x1, y1 = l["box"]
            assert -2 <= x0 < x1 <= W + 2 and -2 <= y0 < y1 <= H + 2


def test_test_match_is_never_in_training():
    """Match 7 is the held-out score; none of its frames may train."""
    test = set(json.loads(train_own.TEST.read_text()))
    assert not test & set(json.loads(train_own.LABELS.read_text()))


def test_weights_fall_back_to_the_public_model():
    want = detect.OWN_WEIGHTS if detect.OWN_WEIGHTS.exists() else detect.BASE_WEIGHTS
    assert detect.WEIGHTS == want
