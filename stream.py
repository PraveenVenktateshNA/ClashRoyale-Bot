r"""Low-latency frame streaming, for when one-frame-at-a-time is too slow.

`capture.screen()` costs ~1021ms on a OnePlus 11, and almost all of it is
pushing a 10.4MB raw RGBA frame over a USB 2.0 port. That is fine for
calibration and fine for grabbing a frame to label, but it is fatal for live
play: Clash Royale's deploy delay is ~1000ms and capture alone would eat it.

The fix is to stop shipping raw pixels. The phone has a hardware H.264
encoder, so we ask for a video stream instead and a frame becomes tens of KB
rather than ten megabytes -- roughly 200x less data over the exact link that
was the bottleneck.

WHY SCRCPY AND NOT `adb screenrecord`. The obvious route is

    adb exec-out screenrecord --output-format=h264 -

and on this device it does not work at all. On a OnePlus 11 running
Android 16, screenrecord never emits a byte and then cannot be killed: the
process sits in an uninterruptible kernel call and survives SIGKILL, a
device-side `timeout`, and its own --time-limit. Only a reboot clears it.
That happened with a deliberately bad size (540x1206, height not a multiple
of 16), and again at the phone's native size, with the screen awake,
unlocked and Clash Royale in the foreground -- so it is the binary, not our
arguments. OxygenOS ships its own com.oplus.screenrecorder and the AOSP
binary appears to be broken or neutered on this build.

scrcpy does not use that binary. Its server captures through SurfaceControl
and MediaCodec directly, and it works here: 4 seconds recorded cleanly at
60fps H.264 on the first try. We run it with --no-window so there is no
viewer, and point its recording at a named pipe that ffmpeg decodes:

    scrcpy --no-window --no-audio --record=FIFO --record-format=mkv
        | (fifo) | ffmpeg -i FIFO -f rawvideo -pix_fmt rgb24 pipe:1

Matroska is designed to be streamable, so it survives being written to a
pipe where mp4 would not.

MEASURED on a OnePlus 11 (Android 16), 2026-11-03:

    first frame      11068ms     one-off startup: pushing the scrcpy server
    throughput       59.5 fps    17ms per frame
    frame age        19ms mean, 42ms p90   (time since WE decoded it)
    glass-to-RAM     222ms mean, 155..300  (tap -> change visible here)

against `capture.screen()` at 1021ms per frame. The two latency numbers
measure different things and the second is the honest one: frame age starts
at our decode and ignores capture, encode and the USB hop, while the
glass-to-RAM figure is a controlled tap timed until the change appears in a
decoded frame. It includes the phone's own UI redraw, so it is an upper
bound on what the pipeline costs.

That makes live play arithmetically possible for the first time:

    stream frame      <=222ms      was 1021ms
    perceive()           0.1ms
    plan()              ~90ms
    adb input tap       ~110ms     measured, and not free
                      ---------
                       ~420ms      inside Clash Royale's ~1000ms deploy delay

TWO THINGS TO WATCH:

  * ENCODING AND MUXING BUFFER. Bandwidth says a frame is cheap; that does
    not mean it arrives promptly. Throughput and latency are different
    numbers and the second one is what matters for live play.
  * The stream can drop out -- the phone sleeping, the cable moving. With
    `restart=True` the reader respawns the pipeline rather than going quiet.

A reader thread keeps only the NEWEST frame. Draining matters: if we read the
pipe at our own pace instead, we fall steadily further behind and act on a
board that is seconds out of date.
"""

import os
import pathlib
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time

import numpy as np

# scrcpy scales on the device; this is the long edge it is asked for. 720 was
# too small to see units by (322x720), so the arena was ~17px per tile.
DEFAULT_MAX_SIZE = 1280
DEFAULT_OUT_SIZE = (540, 1206)   # what WE decode to; ffmpeg scales to it
DEFAULT_BITRATE = "8M"
# The OnePlus 11 refreshes at up to 120Hz. 60 is twice the 30fps floor the
# user asked for, and the cap keeps a busy match from doubling file size.
DEFAULT_MAX_FPS = 60


def stop_group(p, grace: float = 2.0):
    """Stop a process AND everything it spawned.

    scrcpy runs its server through a child `adb shell`. SIGKILL gives scrcpy
    no chance to stop that child, so it was orphaned and kept the phone's
    server running after every session -- found by checking for leftovers
    after a dry run, 2026-12-02. So: SIGTERM first, letting scrcpy shut its
    server down itself, then SIGKILL the whole process group (each process is
    started in its own session for exactly this) for anything still alive."""
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            p.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(p.pid, signal.SIGKILL)       # stragglers in the group
    except (ProcessLookupError, PermissionError):
        pass
    try:
        p.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass


class StreamError(RuntimeError):
    pass


class Stream:
    """A live frame source. Use as a context manager:

        with Stream() as s:
            s.wait_first()
            img = s.latest()        # newest decoded frame
    """

    def __init__(self, size=DEFAULT_OUT_SIZE, max_size=DEFAULT_MAX_SIZE,
                 bitrate=DEFAULT_BITRATE, restart=True,
                 scrcpy="scrcpy", ffmpeg="ffmpeg", record=None,
                 max_fps=DEFAULT_MAX_FPS):
        self.w, self.h = size
        self.max_size = max_size
        self.bitrate = bitrate
        self.max_fps = max_fps
        self.restart = restart
        self.scrcpy, self.ffmpeg = scrcpy, ffmpeg
        self._frame = None
        self._stamp = 0.0
        self._count = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._closing = threading.Event()
        self._thread = None
        self._procs = []
        self._fifo_dir = None
        # Optional: also write the phone's own H.264 to disk, stream-copied,
        # so a full-quality video costs no re-encode. A respawn starts a new
        # part rather than overwriting the last.
        self.record = None if record is None else pathlib.Path(record)
        self.parts = []
        # perf_counter of the current part's FIRST FRAME, which is where the
        # recording's timeline starts. Timing from the spawn instead put every
        # logged video offset 11.0s late -- scrcpy takes ~11s to deliver its
        # first frame -- so each match clip missed its first 11s and ran 11s
        # into the next screen. Measured on three matches, 2026-12-03.
        self.started = None

    # ------------------------------------------------------------ plumbing

    @staticmethod
    def devices():
        try:
            out = subprocess.run(["adb", "devices"], capture_output=True,
                                 timeout=10).stdout.decode()
        except Exception:
            return []
        return [l.split()[0] for l in out.splitlines()[1:]
                if l.strip() and l.split()[-1] == "device"]

    def _spawn(self):
        """scrcpy writes Matroska into a FIFO; ffmpeg decodes it to raw RGB.

        Order matters: opening a FIFO blocks until the other end opens too,
        so scrcpy is started first and ffmpeg attaches to it.

        A FIFO open with no writer blocks FOREVER, which is how a diagnostic
        of mine sat wedged for 18 minutes: scrcpy died instantly ("Could not
        find any ADB device") and ffmpeg waited on a pipe nobody would ever
        write to. Hence the device check below, and `any` rather than `all`
        in wait_first -- one dead process is a dead pipeline, not half a
        working one."""
        if not self.devices():
            raise StreamError(
                "no authorised adb device; refusing to open a FIFO that "
                "nothing will write to (it would block forever)")
        self._fifo_dir = tempfile.mkdtemp(prefix="crbot-stream-")
        fifo = os.path.join(self._fifo_dir, "video.mkv")
        os.mkfifo(fifo)

        rec = subprocess.Popen(
            [self.scrcpy, "--no-window", "--no-audio", "--no-control",
             f"--max-size={self.max_size}", f"--video-bit-rate={self.bitrate}",
             f"--max-fps={self.max_fps}",
             "--record-format=mkv", f"--record={fifo}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True)
        dec = subprocess.Popen(
            [self.ffmpeg, "-loglevel", "error", "-fflags", "nobuffer",
             "-flags", "low_delay", "-i", fifo,
             "-vf", f"scale={self.w}:{self.h}",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
            + self._record_args(),
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            start_new_session=True)
        self.started = None
        self._procs = [rec, dec]
        return dec

    def _record_args(self):
        """ffmpeg's second output: the untouched video stream into Matroska.
        Matroska survives being cut off mid-write, which a crash or Ctrl-C
        does; MP4 would lose its index and be unplayable."""
        if self.record is None:
            return []
        n = len(self.parts)
        path = self.record if n == 0 else \
            self.record.with_name(f"{self.record.stem}_part{n + 1}{self.record.suffix}")
        self.parts.append(path)
        return ["-map", "0:v", "-c:v", "copy", "-f", "matroska", "-y", str(path)]

    def _reader(self):
        nbytes = self.w * self.h * 3
        while not self._stop.is_set():
            try:
                dec = self._spawn()
            except StreamError:
                break               # no device: do not spin respawning
            while not self._stop.is_set():
                buf = dec.stdout.read(nbytes)
                if len(buf) < nbytes:
                    break                      # pipeline ended or died
                img = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
                if self.started is None:
                    self.started = time.perf_counter()
                with self._lock:
                    self._frame, self._stamp = img, time.perf_counter()
                    self._count += 1
            self._kill()
            if not self.restart or self._closing.is_set():
                break

    def _kill(self):
        for p in self._procs:
            stop_group(p)
        self._procs = []
        if self._fifo_dir:
            shutil.rmtree(self._fifo_dir, ignore_errors=True)
            self._fifo_dir = None

    # ------------------------------------------------------------ interface

    def start(self):
        if self._thread is not None:
            return self
        if shutil.which(self.scrcpy) is None:
            raise StreamError("scrcpy not found. brew install scrcpy")
        if shutil.which(self.ffmpeg) is None:
            raise StreamError("ffmpeg not found. brew install ffmpeg")
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        """Shut down so the recording is a finished file, not a truncated one.

        Stop scrcpy first and let the reader keep draining ffmpeg's frames
        until ffmpeg sees end-of-input, closes the recording properly and
        exits. Stopping the reader first left ffmpeg blocked writing frames
        nobody read, so it was force-killed with the file's index unwritten:
        "File ended prematurely", and cuts landed 2s off. Measured on the
        first recorded dry run, 2026-12-02."""
        self._closing.set()
        if self._procs:
            stop_group(self._procs[0])          # scrcpy: end of input
        if self._thread is not None:
            self._thread.join(timeout=6)        # reader drains to EOF
        self._stop.set()
        self._kill()                            # anything still alive
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def latest(self):
        """The newest decoded frame, or None if none has arrived yet."""
        with self._lock:
            return self._frame

    def age(self) -> float:
        """Seconds since the newest frame was decoded -- how stale the bot's
        view of the board is before it even starts thinking."""
        with self._lock:
            if self._frame is None:
                return float("inf")
            return time.perf_counter() - self._stamp

    def count(self) -> int:
        with self._lock:
            return self._count

    def wait_first(self, timeout=30.0):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            if self.latest() is not None:
                return time.perf_counter() - t0
            if self._procs and any(p.poll() is not None for p in self._procs):
                raise StreamError(
                    "scrcpy or ffmpeg exited before any frame arrived. Check "
                    "the device is attached and `scrcpy --no-window "
                    "--time-limit=3 --record=/tmp/t.mkv` works on its own.")
            time.sleep(0.02)
        raise StreamError(
            f"no frame in {timeout}s. Check `scrcpy --no-window "
            f"--time-limit=3 --record=/tmp/t.mkv` works on its own.")

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="measure the streaming capture path")
    ap.add_argument("--secs", type=float, default=10.0)
    ap.add_argument("--size", default=f"{DEFAULT_OUT_SIZE[0]}x{DEFAULT_OUT_SIZE[1]}",
                    help="size WE decode to; ffmpeg scales, so anything goes")
    ap.add_argument("--max-size", type=int, default=DEFAULT_MAX_SIZE,
                    help="long edge scrcpy captures at, on the device")
    ap.add_argument("--bitrate", default=DEFAULT_BITRATE)
    a = ap.parse_args()
    w, h = (int(v) for v in a.size.lower().split("x"))

    print(f"capturing at max-size {a.max_size}, decoding to {w}x{h}...")
    with Stream(size=(w, h), max_size=a.max_size, bitrate=a.bitrate,
                restart=False) as s:
        first = s.wait_first()
        print(f"first frame after {first*1000:.0f}ms (startup, one-off)")
        t0, n0, ages = time.perf_counter(), s.count(), []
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
