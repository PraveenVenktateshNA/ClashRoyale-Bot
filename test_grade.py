"""grade.py on synthetic logs. No session data needed."""

import grade


def _reading(t, units=(), own=(1.0, 1.0, 1.0), enemy=(1.0, 1.0, 1.0), elixir=5.0):
    return {"t": t, "frame": f"f{t}", "units": [list(u) for u in units],
            "own_towers": list(own), "enemy_towers": list(enemy), "elixir": elixir}


def _match(readings, plays):
    return {"n": 1, "readings": readings, "plays": plays, "end": None}


def test_spell_on_own_troops_is_flagged():
    rd = [_reading(0.0, units=[("Archers", 1, 3.0, 12.0), ("Archers", 1, 3.5, 12.0)])]
    plays = [{"t": 0.5, "card": "Arrows", "tile": [3, 12], "gain": 0.02}]
    _, _, mistakes = grade.grade_match(_match(rd, plays))
    assert [k["mistake"] for k in mistakes] == ["spell_on_own_troops"]


def test_push_answered_only_in_its_own_lane():
    giant = ("Giant", -1, 14.0, 20.0)
    rd = [_reading(t, units=[giant], own=(1.0, 1.0 - 0.02 * t, 1.0)) for t in range(0, 9)]
    left = [{"t": 2.0, "card": "Knight", "tile": [3, 17], "gain": 0.1}]
    right = [{"t": 2.0, "card": "Mini P.E.K.K.A", "tile": [14, 19], "gain": 0.1}]
    assert any(k["mistake"] == "unanswered_push"
               for k in grade.grade_match(_match(rd, left))[2])
    assert not any(k["mistake"] == "unanswered_push"
                   for k in grade.grade_match(_match(rd, right))[2])


def test_play_value_is_tower_swing():
    rd = [_reading(0.0), _reading(10.0, enemy=(0.5, 1.0, 1.0))]
    plays = [{"t": 0.0, "card": "Giant", "tile": [3, 17], "gain": 0.2}]
    _, graded, _ = grade.grade_match(_match(rd, plays))
    assert graded[0]["value"] == 0.5
