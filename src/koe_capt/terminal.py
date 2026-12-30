import sys
import termios
import tty
import math
import select
import os
from koe_capt.database import save_take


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
