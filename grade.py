r"""Grade every play of a recorded session and list the bot's mistakes.

    python grade.py sessions/20261211-005658          # report to stdout
    python grade.py SESSION --json out.json           # graded plays for training
    python grade.py SESSION --redetect                # re-run detection on the frames

This is step 1 of the learning loop: a match is ~20 decisions, so judging
only who won gives a learner one bit per three minutes. Judging each play by
what followed it gives hundreds of labelled examples per session -- and a
list of concrete mistakes a human can check against the recording.

Every grade comes from the session log alone (readings + plays), so it works
on any past session without re-running perception.

A play's VALUE over the next WINDOW seconds:
    + enemy tower HP lost (fraction of a tower, crowns count extra)
    - our tower HP lost
This is deliberately simple and attributes everything in the window to the
play; overlapping plays share credit. It is a training signal, not a verdict
on a single play -- the MISTAKES are the per-play verdicts.

MISTAKES (each is a rule a human would agree with on sight):
    spell_on_nothing      spell cast with no enemy unit inside its radius
    spell_on_own_troops   spell cast where our units outnumber theirs
    ranged_in_melee       ranged troop placed within reach of an enemy melee unit
    giant_on_defence      Giant dropped onto enemy troops on our half
    unanswered_push       enemy units on our half for UNANSWERED_S while our
                          tower lost HP and we played nothing
    elixir_leak           sat at full elixir for LEAK_S or more
"""

import json
import math
import pathlib
import sys

from cards import BY_NAME

WINDOW = 12.0
CROWN_BONUS = 1.0
UNANSWERED_S = 5.0
PUSH_GAP_S = 2.0
LEAK_S = 3.0
SPELL_R = {"Arrows": 3.5, "Fireball": 2.5}
RANGED = {"Musketeer", "Archers", "Spear Goblins"}
MELEE = {"Knight", "Mini P.E.K.K.A", "Giant", "Goblins"}
REACH = 2.5
OUR_HALF_Y = 16


def load(session):
    session = pathlib.Path(session)
    ev = [json.loads(l) for l in open(session / "log.jsonl")]
    matches = []
    cur = None
    for e in ev:
        if e["kind"] == "match_start":
            cur = {"n": e["n"], "readings": [], "plays": [], "end": None}
            matches.append(cur)
        elif cur is None:
            continue
        elif e["kind"] == "reading":
            cur["readings"].append(e)
        elif e["kind"] == "play":
            cur["plays"].append(e)
        elif e["kind"] == "match_end":
            cur["end"] = e
            cur = None
    return [m for m in matches if m["readings"]]


def _monotone(readings, key):
    """Towers never heal: running min per tower, so one misread cannot fake
    damage dealt or taken."""
    out, cur = [], [1.0, 1.0, 1.0]
    for r in readings:
        cur = [min(c, v) for c, v in zip(cur, r[key])]
        out.append(list(cur))
    return out


def _at(readings, towers, t):
    """Tower values at match time t (last reading at or before t)."""
    best = None
    for r, v in zip(readings, towers):
        if r["t"] <= t:
            best = v
        else:
            break
    return best or [1.0, 1.0, 1.0]


def _tower_value(v):
    return sum(v) + CROWN_BONUS * sum(1 for x in v[:2] if x == 0.0)


def _reading_before(readings, t):
    prev = None
    for r in readings:
        if r["t"] > t:
            break
        prev = r
    return prev


def grade_match(m):
    rd = m["readings"]
    enemy = _monotone(rd, "enemy_towers")
    own = _monotone(rd, "own_towers")
    plays, mistakes = [], []

    for p in m["plays"]:
        t = p["t"]
        e0, e1 = _at(rd, enemy, t), _at(rd, enemy, t + WINDOW)
        o0, o1 = _at(rd, own, t), _at(rd, own, t + WINDOW)
        value = (_tower_value(e0) - _tower_value(e1)) - (_tower_value(o0) - _tower_value(o1))
        r = _reading_before(rd, t)
        units = r["units"] if r else []
        x, y = p["tile"]
        card = p["card"]
        flags = []
        if card in SPELL_R:
            near = [u for u in units if math.hypot(u[2] - x, u[3] - y) <= SPELL_R[card]]
            theirs = sum(1 for u in near if u[1] == -1)
            ours = sum(1 for u in near if u[1] == +1)
            if ours > theirs:
                flags.append("spell_on_own_troops")
            elif theirs == 0:
                flags.append("spell_on_nothing")
        if card in RANGED and any(u[1] == -1 and u[0] in MELEE and
                                  math.hypot(u[2] - x, u[3] - y) < REACH for u in units):
            flags.append("ranged_in_melee")
        if card == "Giant" and any(u[1] == -1 and u[3] >= OUR_HALF_Y and
                                   math.hypot(u[2] - x, u[3] - y) < 4 for u in units):
            flags.append("giant_on_defence")
        g = {"match": m["n"], "t": round(t, 2), "card": card, "tile": [x, y],
             "planner_gain": p.get("gain"), "value": round(value, 3), "flags": flags,
             "frame": r["frame"] if r else None}
        plays.append(g)
        for f in flags:
            mistakes.append({**g, "mistake": f})

    # unanswered pushes and elixir leaks, from the reading stream
    def lane(x):
        return 0 if x < 9 else 1
    plays_lane = [(p["t"], lane(p["tile"][0])) for p in m["plays"]]
    run_start = leak_start = None
    last_seen, last_invaders = -1e9, []
    for i, r in enumerate(rd):
        invaders = [u for u in r["units"] if u[1] == -1 and u[3] >= OUR_HALF_Y]
        if invaders:
            last_seen, last_invaders = r["t"], invaders
            run_start = r["t"] if run_start is None else run_start
            if r["t"] - run_start >= UNANSWERED_S:
                # Only a play in the invaders' own lane answers them: on
                # 2026-12-10 the bot kept playing left while a Giant took the
                # right tower to 2 HP.
                lanes = {lane(u[2]) for u in invaders or last_invaders}
                answered = any(run_start <= pt <= r["t"] and pl in lanes
                               for pt, pl in plays_lane)
                lost = _tower_value(_at(rd, own, run_start)) - _tower_value(own[i])
                if not answered and lost > 0.02:
                    mistakes.append({"match": m["n"], "t": round(run_start, 2),
                                     "mistake": "unanswered_push", "card": invaders[0][0],
                                     "tower_lost": round(lost, 3), "frame": r["frame"]})
                run_start = None
        elif run_start is not None and r["t"] - last_seen > PUSH_GAP_S:
            run_start = None            # a missed frame or two does not end a push
        if r["elixir"] >= 9.9:
            leak_start = r["t"] if leak_start is None else leak_start
        else:
            if leak_start is not None and r["t"] - leak_start >= LEAK_S:
                mistakes.append({"match": m["n"], "t": round(leak_start, 2),
                                 "mistake": "elixir_leak",
                                 "seconds": round(r["t"] - leak_start, 1), "frame": r["frame"]})
            leak_start = None

    final_e, final_o = enemy[-1], own[-1]
    summary = {"match": m["n"],
               "crowns_for": sum(1 for v in final_e[:2] if v == 0.0),
               "crowns_against": sum(1 for v in final_o[:2] if v == 0.0),
               "enemy_towers": [round(v, 2) for v in final_e],
               "own_towers": [round(v, 2) for v in final_o],
               "plays": len(plays)}
    return summary, plays, mistakes


def redetect(session, matches):
    """Recompute every reading's units from its saved frame with the current
    detector and side rule. Sessions recorded before the badge rule logged
    sides by arena half -- the very bug being graded -- so their own unit
    lists cannot be trusted to find it."""
    import numpy as np
    from PIL import Image
    import detect
    from cards import BY_ID
    session = pathlib.Path(session)
    for m in matches:
        sides = detect.SideTracker()        # exactly as live smooths them
        for r in m["readings"]:
            if not r.get("frame"):
                continue
            img = np.asarray(Image.open(session / r["frame"]).convert("RGB"))
            r["units"] = [[BY_ID[u.card_id].name, u.team, round(u.x, 2), round(u.y, 2)]
                          for u in sides.update(detect.detect(img))]
    return matches


def grade_session(session, fresh_units=False):
    out = {"session": str(session), "matches": [], "plays": [], "mistakes": []}
    matches = load(session)
    if fresh_units:
        matches = redetect(session, matches)
    for m in matches:
        s, p, k = grade_match(m)
        out["matches"].append(s)
        out["plays"] += p
        out["mistakes"] += k
    return out


def report(g):
    from collections import Counter
    lines = [f"# {g['session']}", ""]
    lines.append(f"{len(g['matches'])} matches, {len(g['plays'])} plays graded, "
                 f"{len(g['mistakes'])} mistakes")
    lines.append("")
    for kind, n in Counter(k["mistake"] for k in g["mistakes"]).most_common():
        lines.append(f"  {kind:22s} {n}")
    lines.append("")
    by_card = {}
    for p in g["plays"]:
        by_card.setdefault(p["card"], []).append(p["value"])
    lines.append("average value per play (tower swing in the next "
                 f"{WINDOW:.0f}s, + is good):")
    for c, v in sorted(by_card.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
        lines.append(f"  {c:16s} {sum(v) / len(v):+.3f}  over {len(v)} plays")
    lines.append("")
    lines.append("examples:")
    seen = Counter()
    for k in g["mistakes"]:
        if seen[k["mistake"]] < 3:
            seen[k["mistake"]] += 1
            lines.append(f"  match {k['match']} t={k['t']:6.1f}  {k['mistake']:20s} "
                         f"{k.get('card', '')}  {k.get('frame', '')}")
    return "\n".join(lines)


if __name__ == "__main__":
    g = grade_session(sys.argv[1], fresh_units="--redetect" in sys.argv)
    if "--json" in sys.argv:
        pathlib.Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(g, indent=1))
    print(report(g))
