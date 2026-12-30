from collections import deque
import threading
import io
import soxr
import sounddevice as sd
import soundfile as sf
import numpy as np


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
        print(f"[AudioIO/__init__] in_device={in_device}")
        # sd.query_devices returns single default device for kind="input" | "output"
        in_info = sd.query_devices(in_device, "input")
        print(f"[AudioIO/__init__] in_info={in_info}")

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
