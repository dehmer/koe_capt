import os
import psycopg
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
import io
import soundfile as sf
import uuid
import hashlib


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


def conninfo_from_env(dbname) -> str:
    kwargs = {
        "host": os.getenv("PGHOST", "localhost"),
        "port": os.getenv("PGPORT", "5432"),
        "dbname": os.getenv("PGDATABASE", dbname)
    }

    if user := os.getenv("PGUSER"):
        kwargs["user"] = user

    if password := os.getenv("PGPASSWORD"):
        kwargs["password"] = password

    return make_conninfo(**kwargs)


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
