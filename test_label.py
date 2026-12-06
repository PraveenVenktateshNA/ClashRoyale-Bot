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
