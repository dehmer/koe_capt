#!/usr/bin/env python3
"""Load a random word audio from the database and play it on the default output device."""

import argparse
import io

import psycopg
import sounddevice as sd
import soundfile as sf

from koe_capt.db.conninfo_from_env import conninfo_from_env

# Pick the uuid first, so ORDER BY random() never has to drag the blobs along.
SQL_RANDOM_UUID = """
    SELECT uuid
    FROM   audio
    WHERE  "type" = %(type)s
    ORDER  BY random()
    LIMIT  1
"""

SQL_FETCH = """
    SELECT uuid, source, surface_txt, reading_txt,
           container, codec, sample_rate, channels, duration, data
    FROM   audio
    WHERE  uuid = %(uuid)s
"""


def fetch_audio(conn: psycopg.Connection, uuid: str | None, kind: str) -> dict:
    """Return the row for `uuid`, or for a random audio of the given type."""
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        if uuid is None:
            cur.execute(SQL_RANDOM_UUID, {"type": kind})
            row = cur.fetchone()
            if row is None:
                raise SystemExit(f"No audio of type {kind!r} found.")
            uuid = row["uuid"]

        cur.execute(SQL_FETCH, {"uuid": uuid})
        row = cur.fetchone()
        if row is None:
            raise SystemExit(f"No audio with uuid {uuid}.")
        return row


def decode(data: bytes):
    """Decode a container blob (mp3, flac, wav, ...) to (float32 array, sample rate)."""
    try:
        return sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        raise SystemExit(
            f"Could not decode audio: {exc}\n"
            "mp3 support needs libsndfile >= 1.1 (check sf.__libsndfile_version__)."
        )


def play(samples, sample_rate: int) -> None:
    """Play on the default output device and block until finished."""
    sd.play(samples, sample_rate)
    try:
        sd.wait()
    except KeyboardInterrupt:
        sd.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dbname", default="jisho", help="default database name (PGDATABASE overrides)")
    parser.add_argument("--type", default="word", choices=["word", "sentence"], help="kind of audio to pick")
    parser.add_argument("--uuid", help="play this specific audio instead of a random one")
    args = parser.parse_args()

    with psycopg.connect(conninfo_from_env(args.dbname)) as conn:
        row = fetch_audio(conn, args.uuid, args.type)

    samples, sample_rate = decode(row["data"])

    print(f"uuid:     {row['uuid']}")
    print(f"source:   {row['source']}")
    print(f"text:     {row['surface_txt']}  ({row['reading_txt'] or '-'})")
    print(f"format:   {row['container']}/{row['codec'] or '-'}, "
          f"{sample_rate} Hz, {samples.shape[1]} ch, {samples.shape[0] / sample_rate:.2f} s")

    play(samples, sample_rate)


if __name__ == "__main__":
    main()