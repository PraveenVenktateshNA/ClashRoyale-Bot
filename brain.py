r"""Choose the next play by trying each idea in the battle engine.

    proposer   scripted.candidates() plus every affordable card on a grid of
               useful tiles, so a good idea nobody wrote a rule for is found
    worlds     several guesses of the enemy's hand, since we cannot see it
    rollout    play the idea, let both sides play on, in every world
    value      how good the board is at the end
    choose     the best average, if it beats waiting

Same idea as plan.py, which thinks with sim.py and assumes the enemy always
holds Knight, Archers, Arrows and Giant.
"""

import dataclasses
import time
from dataclasses import dataclass

import numpy as np

import scripted
from cards import BY_ID, CARDS, COSTS, IS_BUILDING, IS_SPELL, LEVEL_SCALE, Kind
from engine import KING_HP, PRINCESS_HP, Engine
from state import ARENA_H, ELIXIR_MAX, NOOP, State, decode_action, encode_action

HORIZON = 10.0          # seconds; a push from the bridge has landed by then
REPLY_EVERY = 1.0       # seconds between decisions inside a rollout
WORLDS = 3
KEEP = 10               # ideas that get tried in every world
PLAY_MIN_GAIN = 0.05    # patience: won 61% of 160 duels against 0 (54-69%)
USE_JUDGE = False       # judge.pt lost to the hand-written score in all 4 setups, 120 duels each (2026-12-16)
JUDGE_SCALE, HAND_SHARE = 1.0, 0.3
BUDGET_MS = 200.0
CROWN_WEIGHT = 1.5
DANGER_WEIGHT = 0.0     # tried at 0.5: won only 39% of 160 duels against 0 (32-47%)
DANGER_SECONDS = 7.0
BOARD_WEIGHT = 0.35     # a full-health unit is worth its elixir cost, see value()
SPELL_MIN_GAIN = 0.03
IGNORE_COST = 0.25      # for racing instead of answering a threat at least this SERIOUS
SERIOUS = 0.35          # a healthy Giant at our bridge is 0.4-0.6, a lone goblin 0.15
RULE_PRIOR = 0.03       # breaks near-ties towards what the card rules prefer

# What opponents have been seen to play, most common first; unseen cards of an
# enemy deck are drawn from here. Refreshed from our own matches.
COMMON_ENEMY = ["Knight", "Archers", "Giant", "Musketeer", "Mini P.E.K.K.A", "Minions", "Arrows", "Fireball",
                "Goblins", "Spear Goblins", "Goblin Cage", "Tombstone", "Skeletons", "Valkyrie", "Bomber",
                "Goblin Hut"]
_NAME = {c.name: c.id for c in CARDS}
_POOL = [_NAME[n] for n in COMMON_ENEMY]
_POOL_W = np.array([1.0 / (i + 4) for i in range(len(_POOL))])


# --------------------------------------------------------------- evaluation

def value(e: Engine, team=+1) -> float:
    """Towers and crowns first, then what both sides still have to fight with:
    units at their elixir cost (scaled by health, a little more when advanced)
    plus elixir in the bank. Counting the bank is what keeps "spend now" and
    "save it" comparable; without it every play looks free."""
    mine, theirs = e.towers(team), e.towers(-team)
    v = sum(mine) - sum(theirs)
    v += CROWN_WEIGHT * (sum(f <= 0 for f in theirs[:2]) - sum(f <= 0 for f in mine[:2]))
    v += 3 * CROWN_WEIGHT * ((theirs[2] <= 0) - (mine[2] <= 0))
    board = e.elixir(team) - e.elixir(-team)
    danger = 0.0
    for cid, tm, x, y, hp in e.units():
        c = BY_ID[cid]
        if DANGER_WEIGHT and c.hit_speed > 0:
            danger += (1 if tm == team else -1) * _danger(e, c, tm, x, y, hp)
        adv = (ARENA_H - 1 - y if tm == +1 else y) / (ARENA_H - 1)
        w = c.cost / max(1, c.count) * (0.25 + 0.75 * hp) * (0.75 + 0.5 * adv)
        board += w if tm == team else -w
    return v + BOARD_WEIGHT * board / ELIXIR_MAX + DANGER_WEIGHT * danger


def _danger(e, c, tm, x, y, hp):
    """Share of a tower this unit would still take: its damage over the next
    DANGER_SECONDS once in reach, less the walk. A look-ahead that stops with a
    Giant two tiles from our tower must not call that position fine."""
    k = 1 if tm == +1 else 0                        # whose towers it attacks
    left, right, king = e.towers(-tm)
    yt = 6.0 if tm == +1 else 25.0
    lane = left if x < 9 else right
    tx, ty, frac = (3.0 if x < 9 else 14.0, yt, lane) if lane > 0 else (8.5, 1.0 if tm == +1 else 30.0, king)
    d = max(0.0, float(np.hypot(x - tx, y - ty)) - c.range_tiles - 1.5)
    secs = DANGER_SECONDS * min(1.0, 2 * hp) - d / max(0.5, c.speed or 0.5)
    if secs <= 0 or frac <= 0:
        return 0.0
    dmg = c.damage * LEVEL_SCALE ** (e.levels[tm][c.id] - c.start_level)
    hp_tower = (PRINCESS_HP if lane > 0 else KING_HP)[e.king_level[k] - 1]
    return min(frac, dmg * secs / c.hit_speed / hp_tower)


# --------------------------------------------------------------- the unseen

def sample_enemy(st: State, rng):
    """-> (deck, hand): one guess consistent with what they have played.

    The last four cards they played are in their queue, not their hand."""
    seen = st.enemy.likely_deck()
    deck = list(seen)
    if len(deck) < 8:
        w = np.array([0.0 if c in deck else p for c, p in zip(_POOL, _POOL_W)])
        draw = rng.choice(len(_POOL), size=8 - len(deck), replace=False, p=w / w.sum())
        deck += [_POOL[i] for i in draw]
    recent = [c for c in dict.fromkeys(reversed([c for _, c in st.enemy.play_log])) if c in deck][:4]
    ready = [c for c in deck if c not in recent]
    rng.shuffle(ready)
    return deck, (ready + recent)[:4]


def worlds(st: State, deck, n, rng, pending=(), enemy_king_level=None):
    out = []
    for _ in range(n):
        ed, eh = sample_enemy(st, rng)
        out.append(Engine.from_state(st, deck=deck, enemy_deck=ed, enemy_hand=eh, pending=pending,
                                     enemy_king_level=enemy_king_level))
    return out


# --------------------------------------------------------------- rollouts

def play_out(base: Engine, action, horizon, team=+1):
    """-> the position after `horizon` seconds of both sides playing on."""
    e = base.fork()
    a = action
    for _ in range(int(round(horizon / REPLY_EVERY))):
        if e.over:
            break
        b = scripted.act(e.state_for(-team))
        e.advance(REPLY_EVERY, *((a, b) if team == +1 else (b, a)))
        a = scripted.act(e.state_for(team))
    return e


_judge = None


def judge():
    """The learned judge (judge.py), or None when there are no weights."""
    global _judge
    if _judge is None:
        import judge as j
        _judge = j.Judge() if USE_JUDGE and j.PATH.exists() else False
    return _judge or None


def score(ends, team=+1, use=None):
    """Positions -> values. The learned judge and the hand-written score are
    added: the judge knows what wins, the score is exact about crowns."""
    hand = np.array([value(e, team) for e in ends])
    j = judge() if use is None else use
    if not j:
        return hand
    return JUDGE_SCALE * j(ends, team) + HAND_SHARE * hand


@dataclass
class Idea:
    action: int
    card_id: int
    score: float            # the card rules' opinion; 0 for grid ideas
    why: str
    bonus: float = 0.0      # plan-level nudge: push, support, tank
    need: float = None      # gain it must beat; None: the usual bar


TROOP_TILES = [(x, y) for y in (17, 19, 21, 24, 28) for x in (2, 4, 7, 10, 13, 15)] + [(8, 30), (9, 30)]
BUILDING_TILES = [(x, y) for y in (18, 20, 22) for x in (4, 7, 8, 10, 13)]


def ideas(st: State, wide=True):
    out = {}
    for c in sorted(scripted.candidates(st), key=lambda c: -c.score):
        out.setdefault(c.action, Idea(c.action, c.card_id, c.score, c.why))
    if wide:
        enemies = [u for u in st.units if u.team == -1]
        per_card = []
        for cid in dict.fromkeys(st.hand):
            if COSTS[cid] > st.own_elixir:
                continue
            if IS_SPELL[cid]:
                # on each enemy, slightly ahead of it (it keeps walking), and the towers
                tiles = {(int(round(u.x)), int(round(min(31, max(0, u.y + d))))) for u in enemies for d in (0, 1.5)}
                tiles |= {(x, y) for (x, y), hp in zip(((3, 6), (14, 6)), st.enemy_towers) if 0 < hp < 0.35}
            else:
                tiles = BUILDING_TILES if BY_ID[cid].kind is Kind.BUILDING else TROOP_TILES
            per_card.append([(encode_action(cid, x, y), cid) for x, y in tiles])
        # card by card in turn, so running out of time never skips a whole card
        for k in range(max(map(len, per_card), default=0)):
            for lst in per_card:
                if k < len(lst):
                    out.setdefault(lst[k][0], Idea(*lst[k], 0.0, "search"))
    return list(out.values())


# ------------------------------------------------------------ game plans
#
# The look-ahead is 10 s. A Giant needs ~8 s just to reach a tower, and the
# elixir for its support comes later still, so the search alone never saw a
# Giant push pay: live 2026-12-22 the bot spent elixir as it came (39 plays a
# match), had 5 for the Giant in 9 of 213 moments and played it once. These
# rules supply the longer plan; the search still checks each concrete play.

GAME_PLANS = True        # push / support / tank / spell-trade rules below; off = search alone
SPELL_TRADE = 0.5       # a spell must take out this share of its cost in enemy elixir (Arrows on 3 goblins: 1.5 of 3)
PUSH_AT = 8.0           # save to this before starting a tank push (tank + support)
PUSH_BONUS = 0.15
SUPPORT_BONUS = 0.10
TANK_BONUS = 0.05
FULL = 9.5                  # elixir at which waiting starts to waste it
LEAK_BAR = -0.01            # (live 2026-12-22: held 10 elixir for 16 s while a Valkyrie walked in)
SAVE_THROUGH_MINOR = False   # keep saving while only small threats are on our side
STINGY_GAIN = 0.15           # with a tank in hand, other troops must beat this gain (spells exempt: 56% of 160; incl. spells 67%, but that stopped Arrows on goblins)


def spell_worth(st: State, card_id, x, y):
    """Elixir a spell at (x, y) takes out: a kill counts the unit's share of
    its card's cost, a hit counts half the damaged share. A tower it can
    finish counts 10. Live 2026-12-22 the search cast Arrows on one
    Mini P.E.K.K.A and four times on a Tombstone's skeletons."""
    dmg = scripted.damage(card_id, st.own_levels[card_id])
    r = scripted.SPELL_RADII.get(BY_ID[card_id].name, scripted.SPELL_RADIUS)
    worth = 0.0
    for u in st.units:
        if u.team != -1 or np.hypot(u.x - x, u.y - y) > r:
            continue
        c = BY_ID[u.card_id]
        hp = max(1.0, scripted.max_hp(u.card_id, u.level) * u.hp_frac)
        share = COSTS[u.card_id] / max(1, c.count)
        worth += share if dmg >= hp else 0.5 * share * dmg / hp
    for (tx, ty), hp in zip(((3, 6), (14, 6)), st.enemy_towers):
        if 0 < hp < 0.25 and np.hypot(tx - x, ty - y) <= r + 1.5:
            worth += 10.0               # finishing blows are left to the search to judge
    return worth


def _tanks(cards):
    return [c for c in dict.fromkeys(cards) if scripted.ROLE.get(BY_ID[c].name) == "tank"]


def _threatened(st: State):
    """Anything of theirs on or near our half."""
    return [u for u in st.units if u.team == -1 and u.y >= 14 and not IS_BUILDING[u.card_id]]


def _minor(threats, st):
    return sum(COSTS[u.card_id] / max(1, BY_ID[u.card_id].count) for u in threats) <= 3.5 and \
        all(scripted._threat_weight(u, st) < SERIOUS for u in threats)


def saving(st: State):
    """Holding elixir for a tank push: a tank in hand, nothing of theirs on
    our side, and not yet enough for the tank plus support."""
    th = _threatened(st)
    return bool(_tanks(st.hand)) and (not th or SAVE_THROUGH_MINOR and _minor(th, st)) and st.own_elixir < PUSH_AT


def plan_ideas(st: State):
    """Push, support and tank ideas, with their nudges."""
    out = []
    lanes = (3, 14)
    threats = _threatened(st)
    for t in _tanks(st.hand):
        if COSTS[t] > st.own_elixir:
            continue
        if not threats and st.own_elixir >= PUSH_AT:
            # behind our princess tower: support has time to join it
            weak = int(np.argmin(st.enemy_towers[:2]))
            for i, x in enumerate(lanes):
                for y in (28, 24):
                    b = PUSH_BONUS * (1.0 if i == weak else 0.7)
                    out.append(Idea(encode_action(t, x, y), t, 0.0, "push: tank at the back", b, -0.02))
        threat = scripted.biggest_threat(st)
        if threat is not None and threats:
            # a tank in front of the tower soaks what is coming, then walks on as a counter-push
            x = int(np.clip(round(threat.x), 2, 15))
            y = int(np.clip(round(threat.y + 2), 17, 26))
            out.append(Idea(encode_action(t, x, y), t, 0.0, "tank: soak their push", TANK_BONUS))
    ours = [u for u in st.units if u.team == +1 and scripted.ROLE.get(BY_ID[u.card_id].name) == "tank"]
    if ours:
        g = min(ours, key=lambda u: u.y)            # the one furthest up the field
        for c in dict.fromkeys(st.hand):
            role = scripted.ROLE.get(BY_ID[c].name)
            if role not in ("ranged", "air", "melee-dps", "swarm") or COSTS[c] > st.own_elixir:
                continue
            x = int(np.clip(round(g.x), 1, 16))
            y = int(np.clip(round(g.y + 1.5), 17, 30))   # just behind it, or at the bridge once it has crossed
            out.append(Idea(encode_action(c, x, y), c, 0.0, f"support the {BY_ID[g.card_id].name}", SUPPORT_BONUS))
    return out


def _ignores_threat(st: State):
    """-> f(idea): 1 if it sends a troop up the other lane while something
    serious walks at our tower. The simulated opponent answers races badly, so
    the look-ahead likes them more than a real opponent deserves; live, the bot
    once pushed left while a Giant took the right tower."""
    threat = scripted.biggest_threat(st)
    if threat is None or scripted._threat_weight(threat, st) < SERIOUS:
        return lambda c: 0
    left = threat.x < 9

    def f(c):
        if IS_SPELL[c.card_id]:
            return 0
        _, x, y = decode_action(c.action)
        return int((x < 8) != left and not 6 <= x <= 11)
    return f


@dataclass
class Planned:
    action: int
    gain: float
    rule_score: float
    why: str
    rollouts: int
    ms: float
    considered: int
    options: list           # every idea tried: [name, why, gain, rule score]

    @property
    def name(self):
        return action_name(self.action)


def action_name(action):
    d = decode_action(action)
    return "hold" if d is None else f"{BY_ID[d[0]].name} @{d[1]},{d[2]}"


def choose(bases, st: State, team=+1, horizon=HORIZON, budget_ms=BUDGET_MS, wide=True, keep=KEEP, judge_with=None):
    """`bases`: one Engine per guessed world. -> Planned or None (nothing to play).

    Two rounds: every idea in one world, then the best `keep` in all of them.
    A play must beat waiting on average, so one lucky world cannot carry it."""
    cands = ideas(st, wide)
    have = {c.action: c for c in cands}
    for c in (plan_ideas(st) if GAME_PLANS else []):
        old = have.get(c.action)
        if old is None:
            cands.insert(0, c)
        else:
            old.bonus, old.why = max(old.bonus, c.bonus), c.why
            old.need = c.need if old.need is None else min(old.need, c.need if c.need is not None else old.need)
    # any troop that lands close behind our walking tank backs it up
    tanks = [u for u in st.units if u.team == +1 and scripted.ROLE.get(BY_ID[u.card_id].name) == "tank"]
    if tanks and GAME_PLANS:
        g = min(tanks, key=lambda u: u.y)
        for c in cands:
            if IS_SPELL[c.card_id] or scripted.ROLE.get(BY_ID[c.card_id].name) in ("tank", "building"):
                continue
            _, x, y = decode_action(c.action)
            if abs(x - g.x) <= 2.5 and max(17, g.y - 1) <= y <= max(17, g.y) + 4:
                c.bonus, c.why = max(c.bonus, SUPPORT_BONUS), f"support the {BY_ID[g.card_id].name}"
    hold = GAME_PLANS and saving(st)
    if hold:                            # only spells, judged on their trade, while saving
        cands = [c for c in cands if IS_SPELL[c.card_id]]
    cands = [c for c in cands if not GAME_PLANS or not IS_SPELL[c.card_id] or
             spell_worth(st, c.card_id, *decode_action(c.action)[1:]) >= SPELL_TRADE * COSTS[c.card_id]]
    cands.sort(key=lambda c: -c.bonus)  # plan ideas are tried first, so time never runs out on them
    if not cands:
        return Planned(NOOP, 0.0, 0.0, "saving for a push" if hold else "no play worth it", 0, 0.0, 0, [])
    t0 = time.perf_counter()
    spent = lambda: (time.perf_counter() - t0) * 1e3
    hold_ends = [play_out(b, NOOP, horizon, team) for b in bases]
    n = len(bases)
    ignores = _ignores_threat(st)
    prior = lambda c: (0.0 if IS_SPELL[c.card_id] else RULE_PRIOR * c.score) - IGNORE_COST * ignores(c) + c.bonus
    ends, tried = [], []
    for c in cands:
        if spent() > 0.55 * budget_ms and tried:
            break
        ends.append(play_out(bases[0], c.action, horizon, team))
        tried.append(c)
        n += 1
    v = score(hold_ends + ends, team, judge_with)
    hold = v[:len(bases)]
    first = sorted(zip(v[len(bases):] - hold[0], tried), key=lambda g: -(g[0] + prior(g[1])))
    more = {}
    if len(bases) > 1:
        ends, owner = [], []
        for k, (_, c) in enumerate(first[:keep]):
            if spent() > 0.9 * budget_ms:
                break
            for w, b in enumerate(bases[1:], 1):
                ends.append(play_out(b, c.action, horizon, team))
                owner.append((k, w))
        n += len(ends)
        if ends:
            for (k, w), x in zip(owner, score(ends, team, judge_with)):
                more.setdefault(k, []).append(x - hold[w])
    best, best_gain, best_adj, options = None, 0.0, 0.0, []
    for k, (g, c) in enumerate(first[:keep]):
        g = float(np.mean([g] + more.get(k, [])))
        options.append([action_name(c.action), c.why, round(g, 4), round(c.score, 3)])
        bar = c.need if c.need is not None else SPELL_MIN_GAIN if IS_SPELL[c.card_id] else PLAY_MIN_GAIN
        if STINGY_GAIN is not None and c.need is None and c.bonus == 0 and _tanks(st.hand) and \
                not IS_SPELL[c.card_id] and \
                not _tanks([c.card_id]) and GAME_PLANS:
            bar = max(bar, STINGY_GAIN)
        if st.own_elixir >= FULL:       # at full, holding leaks elixir: any play not clearly bad is better
            bar = min(bar, LEAK_BAR)
        if g <= bar:
            continue
        if g + prior(c) > best_adj:
            best, best_gain, best_adj = c, g, g + prior(c)
    if best is None:
        return Planned(NOOP, 0.0, 0.0, f"waiting beat all {len(first)} plays", n, spent(), len(cands), options)
    return Planned(best.action, best_gain, best.score, best.why, n, spent(), len(cands), options)


def plan(st: State, deck=None, seed=0, n_worlds=WORLDS, pending=(), enemy_king_level=None, lead=0.0, **kw):
    """One live decision from a perceived State. `lead`: seconds between the
    frame and our card reaching the arena; the world moves on that long first,
    so a spell is aimed at where a walking unit will be."""
    rng = np.random.default_rng(seed)
    bases = worlds(st, deck, n_worlds, rng, pending, enemy_king_level)
    if lead:
        for b in bases:
            b.advance(lead)
        units = [u for u in bases[0].state_for(+1).units]
        if units:
            st = dataclasses.replace(st, units=units)
    return choose(bases, st, **kw)


# --------------------------------------------------------------- duels

def rules_policy(e: Engine, team):
    return scripted.act(e.state_for(team))


def search_policy(e: Engine, team, fair=True, n_worlds=WORLDS, **kw):
    """Search inside an engine match. `fair` hides the enemy hand, as live:
    what they hold is guessed from what their deck is known to contain."""
    st = e.state_for(team)
    if not fair:
        p = choose([e], st, team, budget_ms=1e9, **kw)
        return NOOP if p is None else p.action
    if min((COSTS[c] for c in st.hand)) > st.own_elixir:
        return NOOP
    rng = np.random.default_rng(int(e.t * 10))
    bases = []
    for _ in range(n_worlds):
        w = e.fork()
        t = 1 if team == +1 else 0          # deal the enemy a random legal hand
        deck = list(w.env.get_hand_for_team(t)) + [c for c in w.decks[t] if c not in w.env.get_hand_for_team(t)]
        rng.shuffle(deck)
        w.env.set_hand_for_team(t, deck[:4])
        bases.append(w)
    p = choose(bases, st, team, budget_ms=1e9, **kw)
    return NOOP if p is None else p.action


def _one(job):
    p1, p2, i, seed0, every, match = job
    s = seed0 + i // 2
    if match.get("deck") == "random":       # both sides get decks we actually meet
        rng = np.random.default_rng(s)
        d = [[_POOL[k] for k in rng.choice(len(_POOL), 8, replace=False)] for _ in range(2)]
        match = {**match, "deck": d[0], "enemy_deck": d[1]}
        a = [min(16, c.start_level + 3) for c in CARDS]
        match.update(levels=a, enemy_levels=a, king_level=4)
        if i % 2:                           # swap the decks along with the players
            match["deck"], match["enemy_deck"] = d[1], d[0]
    e = Engine.new(seed=s, **match)
    a, b = (p1, p2) if i % 2 == 0 else (p2, p1)
    while not e.over:
        e.advance(every, a(e, +1), b(e, -1))
    r, cf, ca = e.result()
    return (-r, ca, cf) if i % 2 else (r, cf, ca)


def duel(p1, p2, n=100, seed0=0, every=0.5, workers=6, **match):
    """Paired: each seed is played twice with the sides swapped. Policies must
    be picklable (module functions or functools.partial of them)."""
    from multiprocessing import Pool

    from evaluate import wilson
    with Pool(workers) as pool:
        rs = pool.map(_one, [(p1, p2, i, seed0, every, match) for i in range(n)], chunksize=2)
    p, lo, hi = wilson(sum((r + 1) / 2 for r, _, _ in rs), n)
    return {"winrate": round(p, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": n,
            "crowns": (sum(r[1] for r in rs), sum(r[2] for r in rs))}
