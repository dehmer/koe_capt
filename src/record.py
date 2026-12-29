#!/usr/bin/env python3
"""Record your own pronunciation of a reference word/sentence and store it in the database.

Keys:  [space]/[enter] start/stop recording   [p] play reference   [l] play last take
       [s] save last take                     [q] quit
"""

import argparse
import hashlib
import io
import math
import os
import select
import sys
import termios
import threading
import tty
import uuid
from collections import deque

import numpy as np
import psycopg
import sounddevice as sd
import soundfile as sf
import soxr
from psycopg.rows import dict_row

from koe_capt.db.conninfo_from_env import conninfo_from_env

# --------------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------------- #

SQL_RANDOM_UUID = """
    SELECT uuid
    FROM   audio
    WHERE  "type" = %(type)s
    AND    source <> 'recording'
    ORDER  BY random()
    LIMIT  1
"""

SQL_FETCH = """
    SELECT uuid, source, "type", surface_txt, reading_txt, data
    FROM   audio
    WHERE  uuid = %(uuid)s
"""

SQL_INSERT_AUDIO = """
    INSERT INTO audio (uuid, source, "type", surface_txt, reading_txt, fingerprint,
                       container, codec, sample_rate, bit_rate, channels, samples,
                       duration, data)
    VALUES (%(uuid)s, 'recording', %(type)s, %(surface_txt)s, %(reading_txt)s, %(fingerprint)s,
            %(container)s, %(codec)s, %(sample_rate)s, NULL, %(channels)s, %(samples)s,
            %(duration)s, %(data)s)
"""

SQL_INSERT_RECORDING = """
    INSERT INTO recording (uuid, reference_uuid)
    VALUES (%(uuid)s, %(reference_uuid)s)
"""


def fetch_reference(conninfo: str, ref_uuid: str | None, kind: str) -> dict:
    """Return the reference row for `ref_uuid`, or for a random reference of the given type."""
    with psycopg.connect(conninfo) as conn, conn.cursor(row_factory=dict_row) as cur:
        if ref_uuid is None:
            cur.execute(SQL_RANDOM_UUID, {"type": kind})
            row = cur.fetchone()
            if row is None:
                raise SystemExit(f"No reference audio of type {kind!r} found.")
            ref_uuid = row["uuid"]

        cur.execute(SQL_FETCH, {"uuid": ref_uuid})
        row = cur.fetchone()
        if row is None:
            raise SystemExit(f"No audio with uuid {ref_uuid}.")
        return row


def save_take(conninfo: str, ref: dict, samples: np.ndarray, sample_rate: int) -> uuid.UUID:
    """Store a take as an audio row plus a recording row (sharing one uuid)."""
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="FLAC", subtype="PCM_24")
    data = buf.getvalue()

    take_uuid = uuid.uuid4()
    audio_row = {
        "uuid": take_uuid,
        "type": ref["type"],
        "surface_txt": ref["surface_txt"],
        "reading_txt": ref["reading_txt"],
        "fingerprint": hashlib.sha256(data).digest(),
        "container": "flac",
        "codec": "flac",
        "sample_rate": sample_rate,
        "channels": 1,
        "samples": len(samples),
        "duration": len(samples) / sample_rate,
        "data": data,
    }
    with psycopg.connect(conninfo) as conn:  # commits both inserts together on success
        conn.execute(SQL_INSERT_AUDIO, audio_row)
        conn.execute(SQL_INSERT_RECORDING, {"uuid": take_uuid, "reference_uuid": ref["uuid"]})
    return take_uuid


# --------------------------------------------------------------------------- #
# Audio
# --------------------------------------------------------------------------- #

def decode(data: bytes):
    """Decode a container blob (mp3, flac, wav, ...) to (float32 array, sample rate)."""
    try:
        return sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        raise SystemExit(
            f"Could not decode audio: {exc}\n"
            "mp3 support needs libsndfile >= 1.1 (check sf.__libsndfile_version__)."
        )


def to_mono_at(samples: np.ndarray, rate: int, target_rate: int) -> np.ndarray:
    """Downmix (frames, channels) to mono and resample to `target_rate`."""
    mono = np.ascontiguousarray(samples.mean(axis=1), dtype=np.float32)
    if rate != target_rate:
        mono = soxr.resample(mono, rate, target_rate).astype(np.float32)
    return mono


class AudioIO:
    """One duplex stream for both capture and playback.

    Two separate PortAudio streams on the same CoreAudio device stall each other
    (error -10863), so input and output share a single stream and a single clock.

    Capture: while idle, the last `preroll` seconds are kept in a ring buffer. When recording
    starts, that buffer is prepended, so the first mora isn't clipped by a late key press.
    Takes are mono float32 at the device's native rate, from the selected input channel.

    Playback: mono audio at the stream rate, copied to all output channels.
    """

    CLIP_LEVEL = 0.99

    def __init__(self, in_device, out_device, channel: int = 1, preroll: float = 0.3):
        in_info = sd.query_devices(in_device, "input")
        if in_info["max_input_channels"] < channel:
            raise SystemExit(
                f"Device {in_info['name']!r} has only {in_info['max_input_channels']} input "
                f"channel(s), cannot use channel {channel}."
            )
        if out_device is None:
            # Prefer the input device's own output (headset, audio interface).
            out_device = in_info["index"] if in_info["max_output_channels"] > 0 else None
        out_info = sd.query_devices(out_device, "output")

        self.in_name: str = in_info["name"]
        self.out_name: str = out_info["name"]
        self.sample_rate = int(in_info["default_samplerate"])
        self.channel = channel
        self.out_channels = min(2, out_info["max_output_channels"])

        self._preroll_limit = int(preroll * self.sample_rate)
        self._preroll: deque[np.ndarray] = deque()
        self._preroll_frames = 0
        self._blocks: list[np.ndarray] = []
        self._frames = 0
        self._recording = False
        self._peak = 0.0
        self._play_buf: np.ndarray | None = None  # (frames, out_channels)
        self._play_pos = 0
        self._lock = threading.Lock()

        self.clipped = False
        self.overflowed = False

        # Opening `channel` input channels and picking the last column keeps this portable;
        # sounddevice streams have no channel mapping option.
        self._stream = sd.Stream(
            device=(in_info["index"], out_info["index"]),
            channels=(channel, self.out_channels),
            samplerate=self.sample_rate,
            dtype="float32",
            callback=self._callback,
        )

    def __enter__(self):
        self._stream.start()
        return self

    def __exit__(self, *exc):
        self._stream.stop()
        self._stream.close()

    def _callback(self, indata, outdata, frames, time_info, status):
        # Playback
        outdata.fill(0)
        with self._lock:
            if self._play_buf is not None:
                n = min(frames, len(self._play_buf) - self._play_pos)
                outdata[:n] = self._play_buf[self._play_pos:self._play_pos + n]
                self._play_pos += n
                if self._play_pos >= len(self._play_buf):
                    self._play_buf = None

            # Capture
            block = indata[:, self.channel - 1].copy()
            peak = float(np.max(np.abs(block))) if len(block) else 0.0
            self._peak = max(self._peak, peak)
            if self._recording:
                self._blocks.append(block)
                self._frames += len(block)
                if status.input_overflow:
                    self.overflowed = True
                if peak >= self.CLIP_LEVEL:
                    self.clipped = True
            else:
                self._preroll.append(block)
                self._preroll_frames += len(block)
                while self._preroll_frames - len(self._preroll[0]) >= self._preroll_limit:
                    self._preroll_frames -= len(self._preroll.popleft())

    # -- playback ----------------------------------------------------------- #

    def play(self, mono: np.ndarray) -> None:
        """Start playing mono float32 audio (at `sample_rate`) on all output channels."""
        buf = np.ascontiguousarray(np.repeat(mono[:, None], self.out_channels, axis=1), dtype=np.float32)
        with self._lock:
            self._play_buf = buf
            self._play_pos = 0

    def stop_playback(self) -> None:
        with self._lock:
            self._play_buf = None

    # -- recording ---------------------------------------------------------- #

    @property
    def recording(self) -> bool:
        return self._recording

    @property
    def elapsed(self) -> float:
        return self._frames / self.sample_rate

    def take_peak(self) -> float:
        """Peak input level since the last call (0..1)."""
        with self._lock:
            peak, self._peak = self._peak, 0.0
        return peak

    def start(self) -> None:
        with self._lock:
            self._play_buf = None
            self._blocks = list(self._preroll)
            self._frames = self._preroll_frames
            self._preroll.clear()
            self._preroll_frames = 0
            self.clipped = False
            self.overflowed = False
            self._recording = True

    def stop(self) -> np.ndarray:
        with self._lock:
            self._recording = False
            blocks, self._blocks = self._blocks, []
        return np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Terminal UI
# --------------------------------------------------------------------------- #

def say(msg: str) -> None:
    """Print a message on its own line, replacing the status line."""
    sys.stdout.write(f"\r\033[K{msg}\n")
    sys.stdout.flush()


def meter(peak: float, width: int = 30) -> str:
    db = 20 * math.log10(max(peak, 1e-5))
    filled = int(min(max((db + 60) / 60, 0.0), 1.0) * width)
    return f"{'█' * filled}{'░' * (width - filled)} {db:6.1f} dB"


def run_session(conninfo: str, ref: dict, ref_play: np.ndarray, io_: AudioIO) -> None:
    fd = sys.stdin.fileno()
    old_attrs = termios.tcgetattr(fd)
    tty.setcbreak(fd)  # single keys without Enter; Ctrl-C still works

    take: np.ndarray | None = None
    saved = False
    quit_armed = False

    try:
        while True:
            state = f"● REC {io_.elapsed:5.2f} s" if io_.recording else "  idle       "
            sys.stdout.write(f"\r\033[K{state}  {meter(io_.take_peak())}")
            sys.stdout.flush()

            if not select.select([fd], [], [], 0.05)[0]:
                continue
            key = os.read(fd, 1).decode(errors="ignore")

            if key in (" ", "\n", "\r"):
                quit_armed = False
                if not io_.recording:
                    io_.start()  # also stops any playback
                else:
                    take = io_.stop()
                    saved = False
                    msg = f"Take: {len(take) / io_.sample_rate:.2f} s"
                    if io_.clipped:
                        msg += "  WARNING: clipping, lower the input gain"
                    if io_.overflowed:
                        msg += "  WARNING: input overflow, samples were dropped"
                    say(msg + "   ([l] listen, [s] save, [space] retry)")

            elif key == "p" and not io_.recording:
                io_.play(ref_play)

            elif key == "l" and not io_.recording:
                if take is None or len(take) == 0:
                    say("No take yet.")
                else:
                    io_.play(take)

            elif key == "s" and not io_.recording:
                if take is None or len(take) == 0:
                    say("Nothing to save.")
                elif saved:
                    say("Already saved.")
                else:
                    take_uuid = save_take(conninfo, ref, take, io_.sample_rate)
                    saved = True
                    say(f"Saved recording {take_uuid}")

            elif key == "q" and not io_.recording:
                if take is not None and not saved and not quit_armed:
                    say("Unsaved take. Press [q] again to discard and quit.")
                    quit_armed = True
                else:
                    break
            else:
                quit_armed = False
    finally:
        io_.stop_playback()
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
        sys.stdout.write("\n")


# --------------------------------------------------------------------------- #

def parse_device(value: str | None):
    return int(value) if value and value.isdigit() else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--dbname", default="jisho", help="default database name (PGDATABASE overrides)")
    parser.add_argument("--type", default="word", choices=["word", "sentence"], help="kind of reference to pick")
    parser.add_argument("--reference", help="uuid of the reference audio (default: random)")
    parser.add_argument("--device", help="input device index or name substring (default: system default)")
    parser.add_argument("--output", help="output device (default: the input device if it has outputs, else system default)")
    parser.add_argument("--channel", type=int, default=1, help="input channel to record, 1-based (default: 1)")
    parser.add_argument("--preroll", type=float, default=0.3, help="pre-roll in seconds (default: 0.3)")
    args = parser.parse_args()

    if not sys.stdin.isatty():
        raise SystemExit("record.py needs an interactive terminal.")

    conninfo = conninfo_from_env(args.dbname)
    ref = fetch_reference(conninfo, args.reference, args.type)
    ref_samples, ref_rate = decode(ref["data"])

    print(f"Reference: {ref['surface_txt']}  ({ref['reading_txt'] or '-'})  [{ref['uuid']}]")

    with AudioIO(parse_device(args.device), parse_device(args.output), args.channel, args.preroll) as io_:
        print(f"Input:     {io_.in_name}, channel {io_.channel}, {io_.sample_rate} Hz")
        print(f"Output:    {io_.out_name}, {io_.out_channels} ch")
        print("Keys: [space] record/stop  [p] reference  [l] last take  [s] save  [q] quit\n")

        ref_play = to_mono_at(ref_samples, ref_rate, io_.sample_rate)
        io_.play(ref_play)
        run_session(conninfo, ref, ref_play, io_)


if __name__ == "__main__":
    main()