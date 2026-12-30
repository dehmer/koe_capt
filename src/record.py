#!/usr/bin/env python3
"""Record your own pronunciation of a reference word/sentence and store it in the database.

Keys:  [space]/[enter] start/stop recording   [p] play reference   [l] play last take
       [s] save last take                     [q] quit
"""

import argparse
import sys

import numpy as np

from koe_capt.database import conninfo_from_env, fetch_reference
from koe_capt.audio import decode, to_mono_at, AudioIO
from koe_capt.terminal import run_session

PGDATABASE = "jisho"

def parse_device(value: str | None):
    return int(value) if value and value.isdigit() else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--type", default="word", choices=["word", "sentence"], help="kind of reference to pick")
    parser.add_argument("--reference", help="uuid of the reference audio (default: random)")
    parser.add_argument("--device", help="input device index or name substring (default: system default)")
    parser.add_argument("--output", help="output device (default: the input device if it has outputs, else system default)")
    parser.add_argument("--channel", type=int, default=1, help="input channel to record, 1-based (default: 1)")
    parser.add_argument("--preroll", type=float, default=0.3, help="pre-roll in seconds (default: 0.3)")
    args = parser.parse_args()

    if not sys.stdin.isatty():
        raise SystemExit("record.py needs an interactive terminal.")

    conninfo = conninfo_from_env(PGDATABASE)
    ref = fetch_reference(conninfo, args.reference, args.type)
    ref_samples, ref_rate = decode(ref["data"])

    print(f"Reference: {ref['surface_txt']}  ({ref['reading_txt'] or '-'})  [{ref['uuid']}]")

    # TODO: Collect (default) input/output device information:


    with AudioIO(parse_device(args.device), parse_device(args.output), args.channel, args.preroll) as io_:
        print(f"Input:     {io_.in_name}, channel {io_.channel}, {io_.sample_rate} Hz")
        print(f"Output:    {io_.out_name}, {io_.out_channels} ch")
        print("Keys: [space] record/stop  [p] reference  [l] last take  [s] save  [q] quit\n")

        ref_play = to_mono_at(ref_samples, ref_rate, io_.sample_rate)
        io_.play(ref_play)
        run_session(conninfo, ref, ref_play, io_)


if __name__ == "__main__":
    main()