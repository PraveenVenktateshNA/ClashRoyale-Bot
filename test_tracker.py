"""Names, sides and enemy plays from noisy sightings."""
import numpy as np

from belief import PlayWatcher
from cards import BY_NAME, COSTS
from state import OpponentModel
from tracker import Tracker

ID = lambda n: BY_NAME[n].id


def sight(name, x, y, badge=-1, p=0.9, other="Wizard", hp=None, junk=0.0):
    return {"x": x, "y": y, "badge": badge, "hp": hp, "junk": junk,
            "logp": {ID(name): np.log(p), ID(other): np.log(1 - p)}}


def test_a_flickering_name_and_hidden_badge_settle():
    tr = Tracker()
    for i in range(12):
        name, badge = ("Wizard", 0) if i % 4 == 2 else ("Giant", -1)
        tr.update([sight(name, 3, 10 + 0.24 * i, badge, other="Knight")], i * 0.26)
    (u, k), = tr.units(3)
    assert (u.card_id, u.team) == (ID("Giant"), -1) and k.n == 12


def test_a_missed_frame_keeps_the_unit_but_a_dead_one_goes():
    tr = Tracker()
    for i in range(4):
        tr.update([sight("Knight", 5, 10)], i * 0.26)
    tr.update([], 1.3)
    assert len(tr.units(1.3)) == 1
    tr.update([], 2.5)
    assert not tr.units(2.5)


def test_one_wild_box_is_not_a_unit_and_scenery_is_dropped():
    tr = Tracker()
    tr.update([sight("Knight", 5, 10)], 0)
    assert not tr.units(0)
    for i in range(5):
        tr.update([sight("Knight", 5, 10, badge=0, junk=0.9)], 0.26 * (i + 1))
    assert not tr.units(2)


def test_our_units_are_named_from_our_deck():
    tr = Tracker(own_deck=[ID("Archers"), ID("Knight")])
    for i in range(3):
        s = sight("Wizard", 5, 20, badge=0, p=0.7, other="Archers")
        tr.update([s], i * 0.26)
    assert tr.units(1)[0][0].card_id == ID("Archers")


def test_four_goblins_are_one_play():
    tr, w, m = Tracker(), PlayWatcher(), OpponentModel(elixir=6)
    for i in range(4):
        s = [sight("Goblins", 3 + 1.2 * k, 8 + 0.4 * i) for k in range(4)]
        tr.update(s, i * 0.26)
        w.update(tr.units(i * 0.26), i * 0.26, m)
    assert len(w.plays) == 1 and m.elixir == 6 - COSTS[ID("Goblins")]


def test_units_leaving_a_hut_cost_nothing():
    tr, w, m = Tracker(), PlayWatcher(), OpponentModel(elixir=10)
    for i in range(12):
        s = [sight("Goblin Hut", 5, 8)] + ([sight("Spear Goblins", 5.5, 10.5 + 0.3 * (i - 6))] if i > 6 else [])
        tr.update(s, i * 0.26)
        w.update(tr.units(i * 0.26), i * 0.26, m)
    assert [p["card"] for p in w.plays] == [ID("Goblin Hut")]
