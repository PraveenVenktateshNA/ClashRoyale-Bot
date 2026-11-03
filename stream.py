r"""Low-latency frame streaming, for when one-frame-at-a-time is too slow.

`capture.screen()` costs ~1021ms on a OnePlus 11, and almost all of it is
pushing a 10.4MB raw RGBA frame over a USB 2.0 port. That is fine for
calibration and fine for grabbing a frame to label, but it is fatal for live
play: Clash Royale's deploy delay is ~1000ms and capture alone would eat it.

The fix is to stop shipping raw pixels. The phone has a hardware H.264
encoder -- it uses it for every screen recording -- so we ask for a video
stream instead and a frame becomes tens of KB rather than ten megabytes:

    adb exec-out screenrecord --output-format=h264 --size WxH -
        | ffmpeg -i pipe:0 -f rawvideo -pix_fmt rgb24 pipe:1

Roughly 200x less data over the exact link that was the bottleneck. The cost
moves to decoding on this end, which is cheap and hardware-accelerated, and
cheaper still because we downscale on the phone. We lose nothing by doing so:
a detector resizes to ~640px input anyway.

scrcpy is NOT used here. It is a viewer -- it would decode frames and draw
them in a window we do not want. This is the same mechanism without the
window or the extra process.

TWO THINGS TO WATCH, both measured by `python stream.py --bench`:

  * screenrecord BUFFERS. Bandwidth says a frame is cheap; that does not mean
    it arrives promptly. Throughput and latency are different numbers and the
    second one is the one that matters for live play.
  * screenrecord stops after 3 minutes. That is one Clash Royale match, which
    is convenient, but a long session has to restart it -- `restart=True`
    does that automatically.

A reader thread keeps only the NEWEST frame. Draining matters: if we read the
pipe at our own pace instead, we fall steadily further behind and act on a
board that is seconds out of date.
"""

import re
import subprocess
import threading
import time

import numpy as np

# Capture at the phone's NATIVE size and let ffmpeg scale afterwards.
#
# Do not pass a custom --size to screenrecord unless it is a size the AVC
# encoder actually supports. Asking for 540x1206 -- height not a multiple of
# 16 -- wedged the encoder on a OnePlus 11: the screenrecord processes became
# unkillable (stuck in an uninterruptible kernel call, surviving SIGKILL) and
# only a reboot cleared them. screenrecord's own --help warns to "use a size
# supported by the AVC encoder". Native is always supported, costs nothing
# extra over H.264, and software scaling on this end is free.
DEFAULT_CAPTURE_SIZE = None     # None = the phone's native resolution
DEFAULT_OUT_SIZE = (540, 1206)  # what WE decode to; ffmpeg scales, so any size
DEFAULT_BITRATE = "4M"
SEGMENT_SECS = 175              # under screenrecord's 180s ceiling


class StreamError(RuntimeError):
    pass


class Stream:
    """A live frame source. Use as a context manager:

        with Stream() as s:
            img = s.latest()        # newest decoded frame, or None
    """

    def __init__(self, size=DEFAULT_OUT_SIZE, capture_size=DEFAULT_CAPTURE_SIZE,
                 bitrate=DEFAULT_BITRATE, restart=True, adb="adb",
                 ffmpeg="ffmpeg"):
        self.w, self.h = size                 # decoded frame size (ours)
        if capture_size is not None:
            cw, ch = capture_size
            if cw % 16 or ch % 16:
                raise ValueError(
                    f"capture size {cw}x{ch} is not a multiple of 16. The AVC "
                    f"encoder can wedge on sizes it does not support, and the "
                    f"stuck screenrecord survives SIGKILL. Use None (native).")
        self.capture_size = capture_size
        self.bitrate = bitrate
        self.restart = restart
        self.adb, self.ffmpeg = adb, ffmpeg
        self._frame = None
        self._stamp = 0.0
        self._count = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._procs = []

    # ------------------------------------------------------------ plumbing

    def _spawn(self):
        args = [self.adb, "exec-out", "screenrecord", "--output-format=h264",
                f"--bit-rate={self.bitrate}", f"--time-limit={SEGMENT_SECS}"]
        if self.capture_size is not None:
            args.append(f"--size={self.capture_size[0]}x{self.capture_size[1]}")
        rec = subprocess.Popen(args + ["-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        dec = subprocess.Popen(
            [self.ffmpeg, "-loglevel", "error", "-fflags", "nobuffer",
             "-flags", "low_delay", "-probesize", "32", "-analyzeduration", "0",
             "-f", "h264", "-i", "pipe:0",
             "-vf", f"scale={self.w}:{self.h}",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            stdin=rec.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        rec.stdout.close()          # so rec sees EOF if ffmpeg dies
        self._procs = [rec, dec]
        return dec

    def _reader(self):
        nbytes = self.w * self.h * 3
        while not self._stop.is_set():
            dec = self._spawn()
            while not self._stop.is_set():
                buf = dec.stdout.read(nbytes)
                if len(buf) < nbytes:
                    break           # segment ended, or the pipe died
                img = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
                with self._lock:
                    self._frame, self._stamp = img, time.perf_counter()
                    self._count += 1
            self._kill()
            if not self.restart:
                break

    def _kill(self):
        for p in self._procs:
            try:
                p.kill()
            except Exception:
                pass
        self._procs = []

    # ------------------------------------------------------------ interface

    @staticmethod
    def device_recorders():
        """-> PIDs of screenrecord processes already running on the phone.

        There is one hardware encoder. A second screenrecord fighting the
        first is a good way to wedge it, so refuse to start rather than add
        to the pile."""
        try:
            out = subprocess.run(["adb", "shell", "ps", "-A"],
                                 capture_output=True, timeout=10).stdout.decode()
        except Exception:
            return []
        return [ln.split()[1] for ln in out.splitlines()
                if ln.strip().endswith("screenrecord")]

    def start(self):
        if self._thread is not None:
            return self
        stuck = self.device_recorders()
        if stuck:
            raise StreamError(
                f"screenrecord is already running on the device (pids "
                f"{', '.join(stuck)}). Stop it first: "
                f"`adb shell killall screenrecord`. If that does not clear "
                f"them they are wedged in the encoder and survive SIGKILL -- "
                f"reboot the phone.")
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._kill()
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None

    def latest(self):
        """The newest decoded frame, or None if none has arrived yet."""
        with self._lock:
            return None if self._frame is None else self._frame

    def age(self) -> float:
        """Seconds since the newest frame was decoded. This is how stale the
        bot's view of the board is, before it even starts thinking."""
        with self._lock:
            return float("inf") if self._frame is None else time.perf_counter() - self._stamp

    def count(self) -> int:
        with self._lock:
            return self._count

    def wait_first(self, timeout=20.0):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            if self.latest() is not None:
                return time.perf_counter() - t0
            time.sleep(0.02)
        raise StreamError(
            f"no frame in {timeout}s. Is a device attached, and does "
            f"`adb shell screenrecord --size={self.w}x{self.h}` work?")

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="measure the streaming capture path")
    ap.add_argument("--secs", type=float, default=10.0)
    ap.add_argument("--size", default=f"{DEFAULT_SIZE[0]}x{DEFAULT_SIZE[1]}")
    ap.add_argument("--bitrate", default=DEFAULT_BITRATE)
    a = ap.parse_args()
    w, h = (int(v) for v in a.size.lower().split("x"))

    print(f"starting stream at {w}x{h}, {a.bitrate}...")
    with Stream(size=(w, h), bitrate=a.bitrate, restart=False) as s:
        first = s.wait_first()
        print(f"first frame after {first*1000:.0f}ms (startup, one-off)")
        t0, n0 = time.perf_counter(), s.count()
        ages = []
        while time.perf_counter() - t0 < a.secs:
            ages.append(s.age())
            time.sleep(0.05)
        dt, n = time.perf_counter() - t0, s.count() - n0
        img = s.latest()
        print(f"{n} frames in {dt:.1f}s  ->  {n/dt:5.1f} fps, "
              f"{dt/max(n,1)*1000:.0f}ms per frame")
        print(f"frame age when sampled: mean {np.mean(ages)*1000:5.0f}ms  "
              f"p90 {np.percentile(ages,90)*1000:.0f}ms")
        print(f"decoded shape {img.shape}")
        print(f"\ncompare: capture.screen() measured 1021ms per frame")
