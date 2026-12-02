"""Checks on the device layer. Run: python -m pytest test_capture.py -q

No phone required: adb is faked. These test the geometry and the action ->
taps translation, which is where a silent off-by-one would put every card in
the wrong lane and look like a bad bot rather than a bad coordinate.
"""

import struct

import numpy as np
import pytest

import capture
from capture import LAYOUT, DeviceError, Layout
from cards import BY_NAME
from state import ARENA_H, ARENA_W, NOOP, encode_action

W, H = 1080, 2400


# ----------------------------------------------------------------- geometry

def test_tiles_map_inside_the_arena_box():
    for (x, y) in [(0, 0), (ARENA_W - 1, 0), (0, ARENA_H - 1),
                   (ARENA_W - 1, ARENA_H - 1), (9, 15)]:
        px, py = LAYOUT.tile_px(x, y, W, H)
        assert LAYOUT.arena_left * W < px < LAYOUT.arena_right * W
        assert LAYOUT.arena_top * H < py < LAYOUT.arena_bottom * H


def test_tile_centres_not_corners():
    """Tile 0 must land half a cell in, not on the boundary line, or every
    placement sits on the seam between two tiles."""
    px, _ = LAYOUT.tile_px(0, 0, W, H)
    cell = (LAYOUT.arena_right - LAYOUT.arena_left) / ARENA_W * W
    assert px == pytest.approx(LAYOUT.arena_left * W + cell / 2, abs=1.0)


def test_y_increases_downward_like_our_own_frame():
    """In our frame y=0 is the enemy end. On screen the enemy is at the top,
    so pixel y must grow with tile y. Getting this backwards mirrors the
    whole arena and is invisible in the sim."""
    _, top = LAYOUT.tile_px(9, 0, W, H)
    _, mid = LAYOUT.tile_px(9, 16, W, H)
    _, bot = LAYOUT.tile_px(9, ARENA_H - 1, W, H)
    assert top < mid < bot


def test_our_king_tower_tile_is_in_the_bottom_third():
    _, ky = LAYOUT.tile_px(9, 30, W, H)
    assert ky > LAYOUT.arena_top * H + 0.75 * (LAYOUT.arena_bottom - LAYOUT.arena_top) * H


def test_x_is_monotonic_and_centred():
    xs = [LAYOUT.tile_px(i, 20, W, H)[0] for i in range(ARENA_W)]
    assert xs == sorted(xs)
    mid = (LAYOUT.arena_left + LAYOUT.arena_right) / 2 * W
    assert np.mean([xs[8], xs[9]]) == pytest.approx(mid, abs=2.0)


def test_hand_slots_are_ordered_and_below_the_arena():
    pts = [LAYOUT.slot_px(s, W, H) for s in range(4)]
    assert [p[0] for p in pts] == sorted(p[0] for p in pts)
    assert all(p[1] > LAYOUT.arena_bottom * H for p in pts)


def test_bad_slot_is_rejected():
    with pytest.raises(ValueError):
        LAYOUT.slot_px(4, W, H)
    with pytest.raises(ValueError):
        LAYOUT.slot_px(-1, W, H)


def test_layout_is_resolution_independent():
    """The same tile must land on the same *fraction* of any screen."""
    a = LAYOUT.tile_px(5, 22, 1080, 2400)
    b = LAYOUT.tile_px(5, 22, 1440, 3200)
    assert a[0] / 1080 == pytest.approx(b[0] / 1440, abs=1e-3)
    assert a[1] / 2400 == pytest.approx(b[1] / 3200, abs=1e-3)


# ----------------------------------------------------------------- taps

@pytest.fixture
def taps(monkeypatch):
    """Record taps instead of sending them, and make sleeps free."""
    log = []
    monkeypatch.setattr(capture, "tap", lambda x, y: log.append((x, y)))
    monkeypatch.setattr(capture.time, "sleep", lambda s: None)
    return log


def test_deploy_is_two_taps_card_then_tile(taps):
    slot_px, tile_px = capture.deploy(2, 9, 20, (H, W))
    assert taps == [slot_px, tile_px], "card first, then the arena"
    assert slot_px == LAYOUT.slot_px(2, W, H)
    assert tile_px == LAYOUT.tile_px(9, 20, W, H)


def test_deploy_rejects_tiles_off_the_board(taps):
    for bad in [(-1, 5), (ARENA_W, 5), (5, -1), (5, ARENA_H)]:
        with pytest.raises(ValueError):
            capture.deploy(0, *bad, (H, W))
    assert taps == [], "nothing is tapped when the tile is invalid"


def test_act_resolves_card_identity_to_its_current_slot(taps):
    knight = BY_NAME["Knight"].id
    hand = [BY_NAME["Giant"].id, BY_NAME["Arrows"].id, knight, BY_NAME["Minions"].id]
    capture.act(encode_action(knight, 4, 21), hand, (H, W))
    assert taps[0] == LAYOUT.slot_px(2, W, H), "Knight is in slot 2"

    # Same card, same action, different hand order -> a different slot. This is
    # the whole reason actions carry a card id instead of a slot index.
    taps.clear()
    hand2 = [knight] + [c for c in hand if c != knight]
    capture.act(encode_action(knight, 4, 21), hand2, (H, W))
    assert taps[0] == LAYOUT.slot_px(0, W, H), "now slot 0"


def test_act_on_noop_does_nothing(taps):
    assert capture.act(NOOP, [0, 1, 2, 3], (H, W)) is None
    assert capture.act(None, [0, 1, 2, 3], (H, W)) is None
    assert taps == []


def test_act_refuses_a_card_not_in_the_observed_hand(taps):
    giant = BY_NAME["Giant"].id
    with pytest.raises(ValueError, match="not in the observed hand"):
        capture.act(encode_action(giant, 9, 20), [0, 1, 2, 7], (H, W))
    assert taps == []


# ----------------------------------------------------------------- adb layer

def fake_adb(monkeypatch, out=b"", code=0, stderr=b""):
    class P:
        returncode, stdout = code, out
    monkeypatch.setattr(capture.subprocess, "run",
                        lambda *a, **k: type("R", (), {
                            "returncode": code, "stdout": out, "stderr": stderr})())


def test_devices_lists_only_authorised_ones(monkeypatch):
    fake_adb(monkeypatch, out=b"List of devices attached\n"
                              b"ABC123\tdevice\n"
                              b"DEF456\tunauthorized\n"
                              b"GHI789\toffline\n")
    assert capture.devices() == ["ABC123"], "unauthorized/offline are not usable"


def test_no_device_raises_a_setup_error(monkeypatch):
    fake_adb(monkeypatch, out=b"List of devices attached\n\n")
    assert capture.devices() == []
    with pytest.raises(DeviceError, match="USB debugging"):
        capture.require_device()


def test_adb_failure_is_a_device_error_not_a_crash(monkeypatch):
    fake_adb(monkeypatch, code=1, stderr=b"device offline")
    with pytest.raises(DeviceError, match="device offline"):
        capture.devices()


def test_missing_adb_binary_says_how_to_install_it(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError()
    monkeypatch.setattr(capture.subprocess, "run", boom)
    with pytest.raises(DeviceError, match="brew install"):
        capture.devices()


# ----------------------------------------------------------------- raw frames

def raw_frame(w, h, header=12, fill=200):
    body = np.full((h, w, 4), fill, dtype=np.uint8)
    body[..., 0] = 10        # distinguishable R
    pad = b"\0" * (header - 12)
    return struct.pack("<III", w, h, 1) + pad + body.tobytes()


@pytest.mark.parametrize("header", [12, 16])
def test_raw_decode_handles_both_header_lengths(monkeypatch, header):
    """Android added a colorspace field to the screencap header; assuming one
    length silently shifts every pixel."""
    fake_adb(monkeypatch, out=raw_frame(64, 32, header=header))
    img = capture.screen(raw=True)
    assert img.shape == (32, 64, 3)
    assert img[0, 0, 0] == 10 and img[0, 0, 1] == 200
    assert img.dtype == np.uint8


def test_raw_decode_drops_the_alpha_channel(monkeypatch):
    fake_adb(monkeypatch, out=raw_frame(8, 8))
    assert capture.screen(raw=True).shape[2] == 3


def test_a_truncated_frame_is_an_error_not_garbage(monkeypatch):
    fake_adb(monkeypatch, out=raw_frame(64, 32)[:-100])
    with pytest.raises(DeviceError, match="header mismatch|returned"):
        capture.screen(raw=True)


def test_screen_is_writable_so_perception_can_work_in_place(monkeypatch):
    fake_adb(monkeypatch, out=raw_frame(8, 8))
    img = capture.screen(raw=True)
    img[0, 0, 0] = 255          # must not raise on a read-only buffer view


def test_custom_layout_overrides_the_default(taps):
    tight = Layout(arena_left=0.0, arena_right=1.0, arena_top=0.0,
                   arena_bottom=1.0, hand_y=0.9, hand_x=(0.1, 0.2, 0.3, 0.4))
    px, py = tight.tile_px(0, 0, ARENA_W * 2, ARENA_H * 2)
    assert (px, py) == (1, 1), "half a cell into a 2px cell"


# ------------------------------------------------- streaming capture guards

def test_stream_needs_its_binaries():
    """scrcpy replaced `adb screenrecord`, which hangs unkillably on this
    phone (OnePlus 11, Android 16). Missing tools should say so plainly
    rather than time out."""
    import stream
    with pytest.raises(stream.StreamError, match="scrcpy not found"):
        stream.Stream(scrcpy="definitely-not-a-real-binary").start()


def test_stream_refuses_to_start_with_no_device(monkeypatch):
    """A FIFO open with no writer blocks FOREVER. scrcpy dying instantly --
    "Could not find any ADB device" -- left an ffmpeg wedged on that open for
    18 minutes. Check for a device before creating the pipe."""
    import stream
    monkeypatch.setattr(stream.Stream, "devices", staticmethod(list))
    with pytest.raises(stream.StreamError, match="block forever"):
        stream.Stream()._spawn()


def test_stream_reports_a_dead_pipeline_instead_of_waiting(monkeypatch):
    """One dead process is a dead pipeline, not half a working one. The old
    code waited for ALL of them to die, so a dead scrcpy plus a blocked
    ffmpeg looked healthy until the timeout."""
    import stream
    s = stream.Stream()
    class Dead:
        def poll(self): return 1
    class Alive:
        def poll(self): return None
    s._procs = [Dead(), Alive()]
    with pytest.raises(stream.StreamError, match="exited before any frame"):
        s.wait_first(timeout=1.0)


def test_stream_decodes_to_the_size_we_ask_for():
    """scrcpy scales on the device and ffmpeg scales again here, so the
    decoded size is ours to choose and never has to suit the encoder."""
    import stream
    s = stream.Stream(size=(540, 1206), max_size=1280)
    assert (s.w, s.h) == (540, 1206)
    assert s.max_size == 1280


def test_stop_group_takes_the_children_with_it():
    """scrcpy's `adb shell` child survived SIGKILL of scrcpy and kept the
    phone's server running. Stopping must reach the whole group."""
    import os, subprocess, stream
    p = subprocess.Popen(["sh", "-c", "sleep 300 & echo $!; wait"],
                         stdout=subprocess.PIPE, start_new_session=True)
    child = int(p.stdout.readline())
    stream.stop_group(p, grace=1.0)
    assert p.poll() is not None
    try:
        os.kill(child, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive, "the child outlived its parent"


def test_stream_clock_starts_at_the_first_frame_not_the_spawn(monkeypatch):
    """The recording's timeline starts at its first frame. scrcpy takes ~11s
    to deliver one; timing from the spawn put every match clip 11s late."""
    import io, time, stream
    s = stream.Stream(size=(4, 2), restart=False)
    frame = bytes(4 * 2 * 3)

    class SlowPipe:
        def __init__(self):
            self.n = 0
        def read(self, k):
            self.n += 1
            if self.n == 1:
                time.sleep(0.3)          # the phone taking its time
            return frame if self.n <= 3 else b""

    class Proc:
        stdout = SlowPipe()
        def poll(self):
            return None

    def fake_spawn():
        s._procs = []
        s.started = None
        s.spawned_at = time.perf_counter()
        return Proc()

    monkeypatch.setattr(s, "_spawn", fake_spawn)
    s.start()
    s.wait_first(timeout=5)
    s._thread.join(timeout=5)
    assert s.started - s.spawned_at >= 0.25, "clock must wait for the first frame"
