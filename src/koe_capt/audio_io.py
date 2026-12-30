"""Live audio I/O: one duplex stream, no shared mutable state.

Ownership of state:
  * StreamConfig  - immutable, resolved once from the system's devices.
  * audio thread  - owns the playback buffer (closure variables in `make_callback`).
  * main thread   - owns the capture state (`Capture`, replaced on every change).
The two threads talk only through two thread-safe queues, so no locks are needed:
  inputs   audio thread -> main thread   Block(samples, overflow)
  commands main thread  -> audio thread  a (frames, out_channels) array to play, or None to stop
"""

import queue
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Iterator, NamedTuple

import numpy as np
import sounddevice as sd

CLIP_LEVEL = 0.99


# --------------------------------------------------------------------------- #
# Configuration (immutable)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class StreamConfig:
    in_device: int
    out_device: int
    in_name: str
    out_name: str
    sample_rate: int
    channel: int        # 1-based input channel to capture
    out_channels: int


def resolve_config(in_device=None, out_device=None, channel: int = 1) -> StreamConfig:
    """Look up devices once; everything downstream only sees this frozen result."""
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

    return StreamConfig(
        in_device=in_info["index"],
        out_device=out_info["index"],
        in_name=in_info["name"],
        out_name=out_info["name"],
        sample_rate=int(in_info["default_samplerate"]),
        channel=channel,
        out_channels=min(2, out_info["max_output_channels"]),
    )


# --------------------------------------------------------------------------- #
# The stream: callback + queues
# --------------------------------------------------------------------------- #

class Block(NamedTuple):
    samples: np.ndarray   # mono float32, one callback's worth
    overflow: bool        # PortAudio dropped input samples before this block


@dataclass(frozen=True)
class Stream:
    """Handle returned by `open_stream`: config plus the two queues."""
    config: StreamConfig
    inputs: queue.SimpleQueue
    commands: queue.SimpleQueue


def make_callback(cfg: StreamConfig, inputs: queue.SimpleQueue, commands: queue.SimpleQueue):
    """Build the PortAudio callback. `play_buf`/`play_pos` are touched by this function only."""
    play_buf: np.ndarray | None = None
    play_pos = 0

    def callback(indata, outdata, frames, time_info, status):
        nonlocal play_buf, play_pos

        while True:  # apply pending commands, the last one wins
            try:
                play_buf, play_pos = commands.get_nowait(), 0
            except queue.Empty:
                break

        outdata.fill(0)
        if play_buf is not None:
            n = min(frames, len(play_buf) - play_pos)
            outdata[:n] = play_buf[play_pos:play_pos + n]
            play_pos += n
            if play_pos >= len(play_buf):
                play_buf = None

        inputs.put(Block(indata[:, cfg.channel - 1].copy(), bool(status.input_overflow)))

    return callback


@contextmanager
def open_stream(cfg: StreamConfig) -> Iterator[Stream]:
    inputs: queue.SimpleQueue = queue.SimpleQueue()
    commands: queue.SimpleQueue = queue.SimpleQueue()
    stream = sd.Stream(
        device=(cfg.in_device, cfg.out_device),
        channels=(cfg.channel, cfg.out_channels),  # last input column is the wanted channel
        samplerate=cfg.sample_rate,
        dtype="float32",
        callback=make_callback(cfg, inputs, commands),
    )
    with stream:  # starts on enter, stops and closes on exit
        yield Stream(cfg, inputs, commands)


def drain(stream: Stream) -> list[Block]:
    """Everything captured since the last call (non-blocking)."""
    blocks = []
    while True:
        try:
            blocks.append(stream.inputs.get_nowait())
        except queue.Empty:
            return blocks


def play(stream: Stream, mono: np.ndarray) -> None:
    """Play mono float32 audio (already at the stream's sample rate) on all output channels."""
    buf = np.repeat(mono[:, None], stream.config.out_channels, axis=1)
    stream.commands.put(np.ascontiguousarray(buf, dtype=np.float32))


def stop_playback(stream: Stream) -> None:
    stream.commands.put(None)


# --------------------------------------------------------------------------- #
# Capture state (pure: no sounddevice, no threads)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Capture:
    """While idle, `chunks` is the pre-roll ring; while recording, it is the take so far."""
    recording: bool = False
    chunks: tuple[np.ndarray, ...] = ()
    frames: int = 0
    clipped: bool = False
    overflowed: bool = False


def peak(blocks: list[Block]) -> float:
    return max((float(np.abs(b.samples).max()) for b in blocks if len(b.samples)), default=0.0)


def feed(cap: Capture, blocks: list[Block], preroll_frames: int) -> Capture:
    """Add newly captured blocks: grow the take, or slide the pre-roll window."""
    if not blocks:
        return cap
    chunks = cap.chunks + tuple(b.samples for b in blocks)
    frames = cap.frames + sum(len(b.samples) for b in blocks)

    if cap.recording:
        return replace(
            cap,
            chunks=chunks,
            frames=frames,
            clipped=cap.clipped or peak(blocks) >= CLIP_LEVEL,
            overflowed=cap.overflowed or any(b.overflow for b in blocks),
        )

    drop = 0
    while drop < len(chunks) - 1 and frames - len(chunks[drop]) >= preroll_frames:
        frames -= len(chunks[drop])
        drop += 1
    return replace(cap, chunks=chunks[drop:], frames=frames)


def start(cap: Capture) -> Capture:
    """Begin a take; the pre-roll already in `chunks` becomes its beginning."""
    return replace(cap, recording=True, clipped=False, overflowed=False)


def stop(cap: Capture) -> tuple[np.ndarray, Capture]:
    """Finish the take. Returns (mono float32 samples, fresh idle state)."""
    take = np.concatenate(cap.chunks) if cap.chunks else np.zeros(0, dtype=np.float32)
    return take, Capture()
