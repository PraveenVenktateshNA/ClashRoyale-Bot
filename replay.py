r"""Record a simulated match and render it as a watchable replay.

Two outputs, both local -- no server, no upload:

    python replay.py              -> replay.html, open it in a browser
    python replay.py --ascii      -> plays in the terminal

The point is not decoration. Win rates tell you *that* a policy works; a
replay tells you *what it is doing*, which is how you catch a bot that wins
by accident, a unit walking through a wall, or a push that never gets support.
Every frame also carries the scripted bot's own reasoning string, so you can
read its mind as it plays.
"""

import argparse
import json
import pathlib
import sys

from cards import BY_ID, CARDS, IS_SPELL, Kind
from sim import TICK, Sim, random_policy
from state import ARENA_H, ARENA_W, MATCH_LENGTH, NOOP, RIVER_ROWS, decode_action

SAMPLE_EVERY = 2            # record every Nth tick (0.2s) to keep the file small


def _card_meta():
    return [{"id": c.id, "name": c.name, "cost": c.cost, "kind": c.kind.value,
             "air": c.is_air, "count": c.count} for c in CARDS]


def record(policy1, policy2, seed=0, name1="P1", name2="P2"):
    """Play one match, capturing a frame every SAMPLE_EVERY ticks."""
    import plan
    import scripted
    sim = Sim(seed=seed)
    frames, events = [], []

    def decision(team):
        """Ask the policy for an action, and its reason if it has one."""
        pol = policy1 if team == +1 else policy2
        if pol is scripted.policy:
            cand = scripted.decide(sim.state_for(team))
            return (NOOP if cand is None else cand.action,
                    None if cand is None else cand.why)
        if pol is plan.policy:
            p = plan.plan(sim, team)
            if p is None or p.action == NOOP:
                return NOOP, None
            return p.action, (f"gain {p.gain:+.2f} over holding, beat "
                              f"{p.considered - 1} rivals in {p.ms:.0f}ms "
                              f"[rule: {p.why}]")
        return pol(sim, team), None

    while not sim.over:
        a1, why1 = decision(+1)
        a2, why2 = decision(-1)
        for team, a, why in ((+1, a1, why1), (-1, a2, why2)):
            if a != NOOP and a is not None:
                cid, x, y = decode_action(a)
                events.append({"t": round(sim.t, 1), "team": team, "card": cid,
                               "x": x, "y": y, "why": why or ""})
        if sim.ticks % SAMPLE_EVERY == 0:
            frames.append(_frame(sim))
        sim.step(a1, a2)

    frames.append(_frame(sim))
    res, c1, c2 = sim.result()[:3]
    return {
        "meta": {"cards": _card_meta(), "w": ARENA_W, "h": ARENA_H,
                 "river": list(RIVER_ROWS), "tick": TICK * SAMPLE_EVERY,
                 "length": MATCH_LENGTH, "p1": name1, "p2": name2,
                 "result": res, "crowns": [c1, c2], "seed": seed},
        "frames": frames, "events": events,
    }


def _frame(sim):
    """One snapshot, in WORLD coordinates (player 1 at the bottom)."""
    units = [[e.card_id, e.team, round(e.x, 2), round(e.y, 2),
              round(e.hp_frac, 3), e.level]
             for e in sim.entities if not e.is_tower and e.alive]
    towers = [[t.team, t.tower_idx, round(t.hp_frac, 3), t.x, t.y]
              for t in sim.entities if t.is_tower]
    return {
        "t": round(sim.t, 1),
        "e": [round(sim.sides[+1].elixir, 2), round(sim.sides[-1].elixir, 2)],
        "hand": [list(sim.sides[+1].deck.hand), list(sim.sides[-1].deck.hand)],
        "u": units, "tw": towers,
    }


# --------------------------------------------------------------- terminal

GLYPH = {"Knight": "K", "Archers": "a", "Arrows": "^", "Giant": "G",
         "Musketeer": "M", "Mini P.E.K.K.A": "P", "Fireball": "*",
         "Minions": "m", "Spear Goblins": "s", "Goblins": "g",
         "Goblin Hut": "H", "Goblin Cage": "C"}


def play_ascii(data, step=10):
    """Render frames as text. Uppercase-ish = player 1, lowercase in red for
    player 2 is not available, so player 2 is shown in brackets."""
    for fi in range(0, len(data["frames"]), step):
        f = data["frames"][fi]
        grid = [["." for _ in range(ARENA_W)] for _ in range(ARENA_H)]
        for y in range(RIVER_ROWS[0], RIVER_ROWS[1] + 1):
            for x in range(ARENA_W):
                grid[y][x] = "~"
        for team, idx, hp, x, y in f["tw"]:
            if hp > 0:
                grid[int(y)][int(x)] = "T" if team == 1 else "t"
        for cid, team, x, y, hp, lvl in f["u"]:
            ch = GLYPH.get(BY_ID[cid].name, "?")
            grid[int(min(max(y, 0), ARENA_H - 1))][int(min(max(x, 0), ARENA_W - 1))] = \
                ch.upper() if team == 1 else ch.lower()
        print(f"\n t={f['t']:6.1f}s   P1 elixir {f['e'][0]:4.1f}   "
              f"P2 elixir {f['e'][1]:4.1f}")
        print("   " + "".join(f"{x%10}" for x in range(ARENA_W)))
        for y, row in enumerate(grid):
            print(f"{y:2d} " + "".join(row))
    print(f"\nresult: {data['meta']['result']}  crowns {data['meta']['crowns']}")


# --------------------------------------------------------------- html

HTML = r"""<title>__TITLE__</title>
<style>
:root{
  --bg:#f6f6f4; --panel:#fff; --ink:#1a1a1a; --muted:#6b6b6b; --line:#e2e2de;
  --ally:#2563eb; --enemy:#dc2626; --arena:#cfd8c5; --river:#8fb3c7;
  --accent:#7c3aed;
}
@media (prefers-color-scheme:dark){ :root:not([data-theme=light]){
  --bg:#141416; --panel:#1c1c1f; --ink:#f0f0ee; --muted:#9a9a96; --line:#2e2e33;
  --arena:#2a3426; --river:#20394a;
}}
:root[data-theme=dark]{
  --bg:#141416; --panel:#1c1c1f; --ink:#f0f0ee; --muted:#9a9a96; --line:#2e2e33;
  --arena:#2a3426; --river:#20394a;
}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--ink);font:14px/1.5 ui-sans-serif,system-ui,sans-serif;
     padding-block:20px;padding-left:16px;padding-right:16px;margin:0}
.wrap{max-width:1040px;margin:0 auto}
h1{font-size:19px;margin:0 0 2px;letter-spacing:-.01em}
.sub{color:var(--muted);font-size:13px;margin:0 0 16px}
.cols{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px}
canvas{display:block;max-width:100%;height:auto;border-radius:6px}
.side{flex:1;min-width:270px;display:flex;flex-direction:column;gap:12px}
.ctl{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:10px}
button{font:inherit;padding:5px 11px;border:1px solid var(--line);border-radius:6px;
       background:var(--panel);color:var(--ink);cursor:pointer}
button:hover{border-color:var(--accent)}
button.p{background:var(--accent);color:#fff;border-color:var(--accent)}
input[type=range]{flex:1;min-width:120px;accent-color:var(--accent)}
.clock{font:600 13px ui-monospace,monospace;min-width:92px}
.row{display:flex;justify-content:space-between;gap:8px;font-size:13px}
.bar{height:7px;background:var(--line);border-radius:4px;overflow:hidden;margin-top:3px}
.bar>i{display:block;height:100%;border-radius:4px}
.hand{display:flex;gap:5px;margin-top:6px;flex-wrap:wrap}
.chip{font-size:11px;padding:2px 6px;border:1px solid var(--line);border-radius:5px;
      background:var(--bg);white-space:nowrap}
.log{height:188px;overflow:auto;font:11.5px/1.5 ui-monospace,monospace}
.log div{padding:2px 0;border-bottom:1px solid var(--line);display:flex;gap:6px}
.log .tm{color:var(--muted);min-width:42px}
.log .a{color:var(--ally)}.log .b{color:var(--enemy)}
.log .w{color:var(--muted)}
h2{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);
   margin:0 0 6px;font-weight:600}
.legend{display:flex;gap:12px;font-size:12px;color:var(--muted);margin-top:8px;flex-wrap:wrap}
.sw{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}
.res{font-weight:600}
</style>
<div class="wrap">
<h1>__TITLE__</h1>
<p class="sub" id="sub"></p>
<div class="cols">
  <div class="card">
    <canvas id="cv" width="396" height="704"></canvas>
    <div class="ctl">
      <button id="pp" class="p">Play</button>
      <button id="rs">Restart</button>
      <input type="range" id="sk" min="0" value="0">
      <span class="clock" id="ck">0.0s</span>
      <button id="sp">1x</button>
    </div>
    <div class="legend">
      <span><i class="sw" style="background:var(--ally)"></i>player 1 (bottom)</span>
      <span><i class="sw" style="background:var(--enemy)"></i>player 2 (top)</span>
      <span>dashed ring = air</span>
      <span>square = building</span>
    </div>
  </div>
  <div class="side">
    <div class="card">
      <h2>Elixir</h2>
      <div class="row"><span id="n1"></span><b id="e1"></b></div>
      <div class="bar"><i id="b1" style="background:var(--ally)"></i></div>
      <div class="hand" id="h1"></div>
      <div class="row" style="margin-top:12px"><span id="n2"></span><b id="e2"></b></div>
      <div class="bar"><i id="b2" style="background:var(--enemy)"></i></div>
      <div class="hand" id="h2"></div>
    </div>
    <div class="card">
      <h2>Towers</h2>
      <div id="tw"></div>
    </div>
    <div class="card">
      <h2>Decisions</h2>
      <div class="log" id="lg"></div>
    </div>
  </div>
</div>
</div>
<script>
const DATA = __DATA__;
const M = DATA.meta, F = DATA.frames, EV = DATA.events;
const TILE = 22, W = M.w, H = M.h;
const cv = document.getElementById('cv'), cx = cv.getContext('2d');
cv.width = W*TILE; cv.height = H*TILE;
const name = id => M.cards[id].name;
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
let i = 0, playing = false, speed = 1, last = 0;

document.getElementById('sk').max = F.length - 1;
document.getElementById('sub').innerHTML =
  `${M.p1} <span style="color:var(--muted)">vs</span> ${M.p2} &middot; seed ${M.seed} &middot; ` +
  `<span class="res">${M.result > 0 ? M.p1 + ' wins' : M.result < 0 ? M.p2 + ' wins' : 'draw'}</span>` +
  ` &middot; crowns ${M.crowns[0]}&ndash;${M.crowns[1]} &middot; ${F.length} frames`;
document.getElementById('n1').textContent = M.p1;
document.getElementById('n2').textContent = M.p2;

function arena(){
  cx.fillStyle = css('--arena'); cx.fillRect(0,0,cv.width,cv.height);
  cx.fillStyle = css('--river');
  cx.fillRect(0, M.river[0]*TILE, cv.width, (M.river[1]-M.river[0]+1)*TILE);
  // bridges
  cx.fillStyle = css('--arena');
  for (const bx of [3,14]) cx.fillRect((bx-0.9)*TILE, M.river[0]*TILE, 1.8*TILE, (M.river[1]-M.river[0]+1)*TILE);
  cx.strokeStyle = 'rgba(255,255,255,.07)'; cx.lineWidth = 1;
  for (let x=0;x<=W;x++){cx.beginPath();cx.moveTo(x*TILE,0);cx.lineTo(x*TILE,cv.height);cx.stroke();}
  for (let y=0;y<=H;y++){cx.beginPath();cx.moveTo(0,y*TILE);cx.lineTo(cv.width,y*TILE);cx.stroke();}
}

function hpbar(px,py,w,frac,col){
  cx.fillStyle='rgba(0,0,0,.45)'; cx.fillRect(px,py,w,3.5);
  cx.fillStyle=col; cx.fillRect(px,py,w*Math.max(0,frac),3.5);
}

function draw(){
  const f = F[i]; arena();
  for (const [team,idx,hp,x,y] of f.tw){
    if (hp<=0) continue;
    const col = team===1?css('--ally'):css('--enemy');
    const s = idx===2?2.6:2.2, px=(x-s/2)*TILE, py=(y-s/2)*TILE;
    cx.fillStyle=col; cx.globalAlpha=.85; cx.fillRect(px,py,s*TILE,s*TILE); cx.globalAlpha=1;
    cx.strokeStyle='rgba(0,0,0,.35)'; cx.strokeRect(px,py,s*TILE,s*TILE);
    cx.fillStyle='#fff'; cx.font='bold 10px ui-monospace,monospace'; cx.textAlign='center';
    cx.fillText(idx===2?'K':'P', x*TILE, y*TILE+3.5);
    hpbar(px, py-6, s*TILE, hp, col);
  }
  for (const [cid,team,x,y,hp,lvl] of f.u){
    const c = M.cards[cid], col = team===1?css('--ally'):css('--enemy');
    const px = x*TILE, py = y*TILE, r = c.kind==='building'?9:7;
    cx.fillStyle = col;
    if (c.kind==='building'){ cx.fillRect(px-r,py-r,2*r,2*r); }
    else { cx.beginPath(); cx.arc(px,py,r,0,7); cx.fill(); }
    if (c.air){ cx.strokeStyle=col; cx.setLineDash([2,2]); cx.lineWidth=1.5;
      cx.beginPath(); cx.arc(px,py,r+3.5,0,7); cx.stroke(); cx.setLineDash([]); }
    cx.fillStyle='#fff'; cx.font='bold 9px ui-sans-serif'; cx.textAlign='center';
    cx.fillText(c.name[0], px, py+3);
    hpbar(px-r, py-r-5.5, 2*r, hp, col);
  }
  // readouts
  for (const k of [0,1]){
    document.getElementById('e'+(k+1)).textContent = f.e[k].toFixed(1)+' / 10';
    document.getElementById('b'+(k+1)).style.width = (f.e[k]*10)+'%';
    document.getElementById('h'+(k+1)).innerHTML =
      f.hand[k].map(c=>`<span class="chip">${name(c)} <b>${M.cards[c].cost}</b></span>`).join('');
  }
  document.getElementById('tw').innerHTML = [1,-1].map(team=>{
    const ts = f.tw.filter(t=>t[0]===team).sort((a,b)=>a[1]-b[1]);
    const col = team===1?'--ally':'--enemy';
    return `<div class="row" style="margin-top:4px"><span>${team===1?M.p1:M.p2}</span>
      <span style="font:11px ui-monospace,monospace">${ts.map(t=>(t[2]*100).toFixed(0)+'%').join(' / ')}</span></div>
      <div class="bar"><i style="width:${ts.reduce((s,t)=>s+t[2],0)/3*100}%;background:var(${col})"></i></div>`;
  }).join('');
  document.getElementById('ck').textContent = f.t.toFixed(1)+'s';
  document.getElementById('sk').value = i;
  // decision log up to now
  const upto = EV.filter(e=>e.t<=f.t).slice(-60).reverse();
  document.getElementById('lg').innerHTML = upto.map(e=>
    `<div><span class="tm">${e.t.toFixed(1)}s</span>
      <span class="${e.team===1?'a':'b'}">${name(e.card)}</span>
      <span class="w">@${e.x},${e.y} ${e.why?'&middot; '+e.why:''}</span></div>`).join('')
    || '<div class="w">no plays yet</div>';
}

function loop(ts){
  if (playing){
    if (ts-last > M.tick*1000/speed){ last = ts; i++;
      if (i >= F.length){ i = F.length-1; playing = false;
        document.getElementById('pp').textContent='Play'; }
      draw();
    }
  }
  requestAnimationFrame(loop);
}
document.getElementById('pp').onclick = e => {
  if (i >= F.length-1) i = 0;
  playing = !playing; e.target.textContent = playing?'Pause':'Play';
};
document.getElementById('rs').onclick = () => { i=0; draw(); };
document.getElementById('sk').oninput = e => { i = +e.target.value; draw(); };
document.getElementById('sp').onclick = e => {
  speed = speed===1?2:speed===2?4:speed===4?8:1; e.target.textContent = speed+'x';
};
draw(); requestAnimationFrame(loop);
</script>
"""


def write_html(data, path: pathlib.Path, title: str):
    html = (HTML.replace("__DATA__", json.dumps(data, separators=(",", ":")))
                .replace("__TITLE__", title))
    path.write_text(html)
    return path


# --------------------------------------------------------------- cli

def main():
    import numpy as np
    import plan
    import scripted

    KINDS = ["scripted", "planner", "random", "none"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1", default="scripted", choices=KINDS)
    ap.add_argument("--p2", default="scripted", choices=KINDS)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--ascii", action="store_true")
    ap.add_argument("--out", default="replay.html")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    def make(kind):
        if kind == "scripted":
            return scripted.policy
        if kind == "planner":
            return plan.policy
        if kind == "random":
            return lambda s, t: random_policy(s, t, rng, p_play=0.05)
        return lambda s, t: NOOP

    data = record(make(a.p1), make(a.p2), seed=a.seed, name1=a.p1, name2=a.p2)
    if a.ascii:
        play_ascii(data)
        return
    title = f"{a.p1} vs {a.p2}"
    out = write_html(data, pathlib.Path(a.out), title)
    kb = out.stat().st_size / 1024
    print(f"wrote {out.resolve()}  ({kb:.0f} KB, {len(data['frames'])} frames, "
          f"{len(data['events'])} plays)")
    print(f"result {data['meta']['result']}  crowns {data['meta']['crowns']}")
    print(f"\nopen it:  open {out.resolve()}")


if __name__ == "__main__":
    main()
