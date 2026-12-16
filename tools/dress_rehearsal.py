"""Play a recorded match to live.py in real time, with taps going nowhere.

Everything runs as it would on the phone -- eyes, tracker, planner, logging --
so speed and crashes show up before a real match does.

    python tools/dress_rehearsal.py sessions/20261211-005658 5 [seconds]
"""
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
import cv2
import numpy as np

import capture
import live
import stream


def main(session, n, seconds):
    session = pathlib.Path(session)
    ev = [json.loads(l) for l in open(session / "log.jsonl")]
    on, fr = False, []
    for e in ev:
        if e["kind"] == "match_start":
            on = e["n"] == n
        if e["kind"] == "frame" and on:
            fr.append((e["wall"], e["file"]))
        if e["kind"] == "match_end" and on:
            break
    taps = []

    class Tape:
        def __init__(self, record=None, **kw):
            self.parts, self.started, self.t0 = [pathlib.Path(record)], time.perf_counter(), None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def wait_first(self, timeout=0):
            return 0.0

        def latest(self):
            self.t0 = self.t0 or time.perf_counter()
            w = fr[0][0] + time.perf_counter() - self.t0
            f = [f for t, f in fr if t <= w][-1]
            return cv2.cvtColor(cv2.imread(str(session / f)), cv2.COLOR_BGR2RGB)

    stream.Stream = Tape
    capture.require_device = lambda: "tape"
    capture.tap = lambda x, y: None
    capture.deploy = lambda *a, **k: taps.append(a)
    live.phone_shape = lambda: (2412, 1080)
    live.cut_matches = lambda d, **k: []
    d = live.run(matches=1, seconds=seconds)
    log = [json.loads(l) for l in open(d / "log.jsonl")]
    r = [e["t"] for e in log if e["kind"] == "reading"]
    p = [e for e in log if e["kind"] == "play"]
    gap = np.diff(r)
    print(f"decisions {len(r)}, gap median {np.median(gap):.2f}s, 95% {np.percentile(gap, 95):.2f}s; plays {len(p)}, "
          f"planning median {np.median([e['plan_ms'] for e in p] or [0]):.0f} ms, max {max([e['plan_ms'] for e in p] or [0]):.0f}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 60)
