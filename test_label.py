import label


def test_score_counts_box_and_class_hits_separately():
    gt = {"f": [{"box": [0, 0, 10, 10], "cls": "Knight", "team": 1},
                {"box": [50, 50, 60, 60], "cls": "Giant", "team": -1}]}
    preds = {"f": [([0, 0, 10, 10], "Knight", 0.9),      # right box, right class
                   ([50, 50, 60, 61], "Archers", 0.8),   # right box, wrong class
                   ([200, 200, 210, 210], "Giant", 0.7)]}  # nothing there
    s = label.score(preds, gt)
    assert (s["tp_box"], s["tp_cls"], s["n_gt"], s["n_pred"]) == (2, 1, 2, 3)
    assert s["per_class"] == {"Giant": "0/1", "Knight": "1/1"}


def test_one_prediction_cannot_claim_two_units():
    gt = {"f": [{"box": [0, 0, 10, 10], "cls": "Minions", "team": 1},
                {"box": [1, 0, 11, 10], "cls": "Minions", "team": 1}]}
    s = label.score({"f": [([0, 0, 10, 10], "Minions", 0.9)]}, gt)
    assert s["tp_cls"] == 1


def test_to_yolo_normalises_to_the_model_crop():
    out = label.to_yolo({"f": [{"box": [0, 0, 568, 896], "cls": "Giant"}]},
                        ["Knight", "Giant"])
    assert out["f"] == "1 0.500000 0.500000 1.000000 1.000000"


def test_tile_to_crop_puts_the_bridges_where_they_are():
    # Left bridge is tile x=3 at the river; on match 7's crop it sits at x~110.
    x, y = label.tile_to_crop((3, 16), (1206, 540, 3))
    assert 95 < x < 125 and 430 < y < 480


def test_size_prior_rejects_a_swarm_for_a_minion_and_a_giant_for_an_archer():
    assert label.fits("Giant", [0, 0, 98, 98])
    assert not label.fits("Archers", [0, 0, 98, 98])
    assert not label.fits("Giant", [0, 0, 35, 49])


def test_banner_text_is_white_and_units_are_not():
    import numpy as np
    crop = np.full((200, 200, 3), 90, np.uint8)
    assert label.whiteness(crop, [80, 100, 120, 150]) == 0.0
    crop[60:90, 50:150] = 255                      # name banner above the unit
    assert label.whiteness(crop, [80, 100, 120, 150]) > label.BANNER_WHITE


def test_giant_is_exempt_from_the_red_veto():
    assert label.team_ok("Giant", 0.3) and not label.team_ok("Knight", 0.3)
