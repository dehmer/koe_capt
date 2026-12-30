import sys
import termios
import tty
import math
import select
import os
import numpy as np
import uuid
from collections.abc import Callable

import koe_capt.audio_io as aio
from koe_capt.audio_io import Stream


def say(msg: str) -> None:
    """Print a message on its own line, replacing the status line."""
    sys.stdout.write(f"\r\033[K{msg}\n")
    sys.stdout.flush()


def meter(peak: float, width: int = 30) -> str:
    db = 20 * math.log10(max(peak, 1e-5))
    filled = int(min(max((db + 60) / 60, 0.0), 1.0) * width)
    return f"{'█' * filled}{'░' * (width - filled)} {db:6.1f} dB"


def run_session(
  # conninfo: str,
  # ref: dict,
  save: Callable[[np.ndarray], uuid.UUID],
  ref_play: np.ndarray,
  stream: Stream,
  preroll_frames: int
) -> None:
    cfg = stream.config
    fd = sys.stdin.fileno()
    old_attrs = termios.tcgetattr(fd)
    tty.setcbreak(fd)  # single keys without Enter; Ctrl-C still works

    cap = aio.Capture()
    level = 0.0
    take: np.ndarray | None = None
    saved = False
    quit_armed = False

    try:
        while True:
            blocks = aio.drain(stream)
            cap = aio.feed(cap, blocks, preroll_frames)
            if blocks:
                level = aio.peak(blocks)

            state = f"● REC {cap.frames / cfg.sample_rate:5.2f} s" if cap.recording else "  idle       "
            sys.stdout.write(f"\r\033[K{state}  {meter(level)}")
            sys.stdout.flush()

            if not select.select([fd], [], [], 0.05)[0]:
                continue
            key = os.read(fd, 1).decode(errors="ignore")

            # Take in everything captured up to the key press, so a take starts and ends
            # exactly where the key was pressed and not up to 50 ms earlier.
            cap = aio.feed(cap, aio.drain(stream), preroll_frames)

            if key in (" ", "\n", "\r"):
                quit_armed = False
                if not cap.recording:
                    aio.stop_playback(stream)
                    cap = aio.start(cap)
                else:
                    clipped, overflowed = cap.clipped, cap.overflowed
                    take, cap = aio.stop(cap)
                    saved = False
                    msg = f"Take: {len(take) / cfg.sample_rate:.2f} s"
                    if clipped:
                        msg += "  WARNING: clipping, lower the input gain"
                    if overflowed:
                        msg += "  WARNING: input overflow, samples were dropped"
                    say(msg + "   ([l] listen, [s] save, [space] retry)")

            elif key == "p" and not cap.recording:
                aio.play(stream, ref_play)

            elif key == "l" and not cap.recording:
                if take is None or len(take) == 0:
                    say("No take yet.")
                else:
                    aio.play(stream, take)

            elif key == "s" and not cap.recording:
                if take is None or len(take) == 0:
                    say("Nothing to save.")
                elif saved:
                    say("Already saved.")
                else:
                    take_uuid = save(take)
                    saved = True
                    say(f"Saved recording {take_uuid}")

            elif key == "q" and not cap.recording:
                if take is not None and not saved and not quit_armed:
                    say("Unsaved take. Press [q] again to discard and quit.")
                    quit_armed = True
                else:
                    break
            else:
                quit_armed = False
    finally:
        aio.stop_playback(stream)
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
        sys.stdout.write("\n")
