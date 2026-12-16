r"""The judge: a small network that looks at a position and says who is winning.

    python judge.py make 60000 data/judge/rules.npz      # engine matches -> positions
    python judge.py train data/judge/*.npz               # -> models/judge.pt

It replaces brain.value()'s hand-written score at the end of a look-ahead.
Cards go in as their STATS (health, damage, range, speed, flies...), never as
an identity, so a card it has not met is judged by what it can do and adding
cards needs no new network.

Positions come from matches inside the battle engine with random decks, random
levels and some random plays; the answer to learn is how the match ended.
"""
import pathlib
import sys
import time

import numpy as np

from cards import BY_ID, CARDS, IS_SPELL, LEVEL_SCALE

PATH = pathlib.Path(__file__).parent / "models" / "judge.pt"
MAX_UNITS = 28
U, G = 6, 14            # per-unit and global numbers


def _stats():
    """[cards, features]: what a card is, at level 11, squashed to about 0..1."""
    rows = []
    for c in CARDS:
        up = LEVEL_SCALE ** (11 - c.start_level)
        hp, dmg = c.hp * up, c.damage * up
        rows.append([np.log1p(hp) / 9, np.log1p(dmg) / 8, dmg / max(c.hit_speed, 0.3) / 600,
                     c.range_tiles / 10, c.speed / 2, c.is_air, c.hits_air, c.buildings_only, c.splash,
                     c.kind.value == "building", IS_SPELL[c.id], c.cost / 10, min(c.count, 6) / 6,
                     c.hit_speed / 3])
    return np.array(rows, np.float32)


STATS = _stats()


def encode(e, team=+1):
    """Engine position seen by `team` -> (units [MAX_UNITS, U+1], global [G], hand [4])."""
    us = np.zeros((MAX_UNITS, U + 1), np.float32)
    us[:, 0] = -1
    flip = team == -1
    raw = e.units()
    if len(raw) > MAX_UNITS:
        raw = sorted(raw, key=lambda r: -BY_ID[r[0]].cost / BY_ID[r[0]].count)[:MAX_UNITS]
    for i, (cid, tm, x, y, hp) in enumerate(raw):
        us[i] = (cid, tm * team, (17 - x if flip else x) / 17, (31 - y if flip else y) / 31, hp,
                 (e.levels[tm][cid] - 8) / 8, 1.0)
    a, b = e.towers(team), e.towers(-team)
    if flip:
        a, b = [a[1], a[0], a[2]], [b[1], b[0], b[2]]
    t = e.t
    g = np.array(a + b + [e.elixir(team) / 10, e.elixir(-team) / 10, t / 300, t >= 120, t >= 180, t >= 240,
                          e.king_level[0 if team == 1 else 1] / 16, e.king_level[1 if team == 1 else 0] / 16],
                 np.float32)
    from engine import BY_ENGINE
    h = np.array([BY_ENGINE[c] for c in e.env.get_hand_for_team(0 if team == 1 else 1)][:4], np.int64)
    return us, g, h


def outcome(e, team=+1):
    """-1..1: mostly who won, partly by how much."""
    r, cf, ca = e.result()
    if team == -1:
        r, cf, ca = -r, ca, cf
    return 0.75 * r + 0.25 * np.clip((cf - ca) / 2, -1, 1)


# --------------------------------------------------------------- data

def _match(job):
    import brain
    import scripted
    from engine import Engine
    from state import NOOP
    seed, policy = job
    rng = np.random.default_rng(seed)
    pool, w = brain._POOL, brain._POOL_W
    if rng.random() < 0.25:             # sometimes any cards at all, so it generalises
        pool, w = [c.id for c in CARDS], np.ones(len(CARDS))
    decks = [[pool[k] for k in rng.choice(len(pool), 8, replace=False, p=w / w.sum())] for _ in range(2)]
    if rng.random() < 0.5:
        from account import DECK
        decks[0] = list(DECK)
    k0 = int(rng.integers(3, 9))
    lv = [[int(np.clip(k0 + rng.integers(-1, 3), c.start_level, 16)) for c in CARDS] for _ in range(2)]
    kl = [int(np.clip(k0 + rng.integers(-1, 2), 1, 16)) for _ in range(2)]
    e = Engine.new(decks[0], decks[1], lv[0], lv[1], kl[0], kl[1], seed=seed)
    eps = [float(rng.choice([0.0, 0.05, 0.2])) for _ in range(2)]
    act = {"rules": lambda s: scripted.act(e.state_for(s)),
           "search": lambda s: brain.search_policy(e, s, n_worlds=1)}[policy]
    P = []
    next_take = rng.uniform(3, 10)

    def go(s, i):
        if rng.random() < eps[i]:
            st = e.state_for(s)
            legal = np.flatnonzero(st.action_mask())
            return int(rng.choice(legal)) if len(legal) else NOOP
        return act(s)
    while not e.over:
        e.advance(0.5, go(+1, 0), go(-1, 1))
        if e.t >= next_take and not e.over:
            s = +1 if rng.random() < 0.5 else -1
            P.append((s, e.t) + encode(e, s))
            next_take = e.t + rng.uniform(6, 14)
    return [(u.astype(np.float16), g.astype(np.float16), h.astype(np.uint8), outcome(e, s), seed) for s, _, u, g, h in P]


def make(n, path, policy="rules", seed0=0, workers=7):
    from multiprocessing import Pool
    t0 = time.time()
    rows = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_match, ((seed0 + i, policy) for i in range(n)),
                                                  chunksize=8 if policy == "rules" else 1)):
            rows += r
            if (i + 1) % max(1, n // 10) == 0:
                print(f"{i + 1}/{n} matches, {len(rows)} positions, {time.time() - t0:.0f}s", flush=True)
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, u=np.array([r[0] for r in rows], np.float16), g=np.array([r[1] for r in rows], np.float16),
             h=np.array([r[2] for r in rows], np.uint8), z=np.array([r[3] for r in rows], np.float32),
             m=np.array([r[4] for r in rows], np.int64))
    print(f"saved {len(rows)} positions to {path}")


# --------------------------------------------------------------- the network

def build(d=96, layers=3):
    import torch
    from torch import nn

    class Judge(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("stats", torch.cat([torch.tensor(STATS), torch.zeros(1, STATS.shape[1])]))
            f = STATS.shape[1]
            self.unit = nn.Sequential(nn.Linear(f + U, d), nn.GELU(), nn.Linear(d, d))
            self.hand = nn.Sequential(nn.Linear(f, d), nn.GELU(), nn.Linear(d, d))
            self.glob = nn.Sequential(nn.Linear(G, d), nn.GELU(), nn.Linear(d, d))
            self.mix = nn.TransformerEncoder(nn.TransformerEncoderLayer(
                d, 4, 2 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True), layers,
                enable_nested_tensor=False)
            self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

        def forward(self, u, g, h):
            cid = u[..., 0].long()
            x = self.unit(torch.cat([self.stats[cid], u[..., 1:]], -1))     # -1 picks the all-zero row
            top = self.glob(g).unsqueeze(1)
            hand = self.hand(self.stats[h.long()])
            pad = torch.cat([torch.zeros(len(u), 5, dtype=torch.bool, device=u.device), cid < 0], 1)
            return torch.tanh(self.out(self.mix(torch.cat([top, hand, x], 1), src_key_padding_mask=pad)[:, 0]))[:, 0]
    return Judge()


def mirror(u, g):
    """Left and right are the same game."""
    u, g = u.clone(), g.clone()
    u[..., 2] = (1 - u[..., 2]) * (u[..., 0] >= 0)
    g[:, [0, 1, 3, 4]] = g[:, [1, 0, 4, 3]]
    return u, g


def train(paths, epochs=8, batch=1024, lr=1e-3, out=PATH, start=None, weights=None):
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    D = [np.load(p) for p in paths]
    u, g, h, z, m = (np.concatenate([d[k] for d in D]) for k in "ughzm")
    w = np.concatenate([np.full(len(d["z"]), (weights or [1] * len(D))[i], np.float32) for i, d in enumerate(D)])
    held = m % 20 == 0                              # whole matches, not positions
    T = lambda a, ix, t=torch.float32: torch.tensor(a[ix]).to(t)
    tr, te = np.flatnonzero(~held), np.flatnonzero(held)
    net = build().to(dev)
    if start:
        net.load_state_dict(torch.load(start, map_location="cpu", weights_only=True))
    print(f"{len(tr)} positions to learn from, {len(te)} held out, "
          f"{sum(p.numel() for p in net.parameters()) / 1e3:.0f}k weights, {dev}")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * (len(tr) // batch)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=0.1)
    eu, eg, eh, ez = T(u, te).to(dev), T(g, te).to(dev), T(h, te, torch.int64).to(dev), T(z, te)

    def test():
        net.eval()
        with torch.no_grad():
            p = torch.cat([net(eu[i:i + 4096], eg[i:i + 4096], eh[i:i + 4096]).cpu() for i in range(0, len(te), 4096)])
        net.train()
        won = ez.abs() > 0.3
        early = won & (eg[:, 8].cpu() < 0.3)
        hit = lambda s: ((p > 0) == (ez > 0))[s].float().mean().item()
        # the plain baseline: whoever has more tower health
        tw = (eg[:, :3].sum(1) - eg[:, 3:6].sum(1)).cpu()
        return ((p - ez) ** 2).mean().item(), hit(won), hit(early), ((tw > 0) == (ez > 0))[won].float().mean().item()
    best = 9e9
    for ep in range(epochs):
        t0, tot = time.time(), 0.0
        for ix in np.array_split(np.random.permutation(tr), len(tr) // batch):
            ub, gb, hb, zb = T(u, ix).to(dev), T(g, ix).to(dev), T(h, ix, torch.int64).to(dev), T(z, ix).to(dev)
            if np.random.random() < 0.5:
                ub, gb = mirror(ub, gb)
            loss = (T(w, ix).to(dev) * (net(ub, gb, hb) - zb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
            tot += loss.item()
        mse, acc, early, tower = test()
        print(f"epoch {ep + 1}: loss {tot / (len(tr) // batch):.4f}  held-out {mse:.4f}  names the winner "
              f"{acc:.1%} (first 90 s {early:.1%}; tower health alone {tower:.1%})  {time.time() - t0:.0f}s", flush=True)
        if mse < best:
            best = mse
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out)
    return best


class Judge:
    """Loaded for play: judge(engines, team) -> values in -1..1, one batch."""

    def __init__(self, path=PATH, device="cpu"):
        import torch
        self.torch, self.device = torch, device
        self.net = build()
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.eval().to(device)

    def __call__(self, engines, team=+1):
        torch = self.torch
        if not engines:
            return np.zeros(0)
        enc = [encode(e, team) for e in engines]
        us = np.stack([x[0] for x in enc])
        n = max(1, int((us[..., 0] >= 0).sum(1).max()))
        with torch.no_grad():
            v = self.net(torch.from_numpy(us[:, :n]).to(self.device), torch.from_numpy(np.stack([x[1] for x in enc])).to(self.device),
                         torch.from_numpy(np.stack([x[2] for x in enc])).to(self.device)).cpu().numpy()
        for i, e in enumerate(engines):         # a finished match needs no opinion
            if e.over:
                v[i] = outcome(e, team)
        return v


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(int(sys.argv[2]), sys.argv[3], *(sys.argv[4:5] or ["rules"]), seed0=int(sys.argv[5]) if len(sys.argv) > 5 else 0)
    else:
        train(sys.argv[2:])
