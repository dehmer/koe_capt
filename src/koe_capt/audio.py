import io
import soxr
import io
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


def encode_flac(samples: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="FLAC", subtype="PCM_24")
    return buf.getvalue()
