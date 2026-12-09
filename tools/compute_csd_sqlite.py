"""Compute RINSE descriptors for the whole CSD and store them in SQLite.

For every CSD entry two descriptors are computed with default RinseParams:
X-ray scattering factors ("xray") and unit scattering factors ("unit").  The
raw 128-element descriptors (float32 BLOBs, 512 bytes, native little-endian)
and their full 128-bit hashes are stored alongside the refcode.  Hashes are
16-byte big-endian BLOBs (bit 0 is the MSB of byte 0), the unsanitised sign
bits of the PCA projection.  Use the ``rinse_view`` view for the proquint
representation.  Hamming distance in Python:

    (int.from_bytes(a, "big") ^ int.from_bytes(b, "big")).bit_count()

Each worker process opens its own CSD ``EntryReader`` and handles batches of
refcodes (CSD export + structure factors + power spectrum); only the main
process writes to the database.  The script is resumable: refcodes already in
the database (including those recorded as failures) are skipped.

Usage:
    python compute_csd_sqlite.py                      # all CPUs, rinse_csd.sqlite
    python compute_csd_sqlite.py --jobs 16 --db out.sqlite
    python compute_csd_sqlite.py --limit 1000         # quick test
"""

import argparse
import multiprocessing as mp
import os
import sqlite3
import sys
import tempfile
import time
from io import StringIO
from pathlib import Path

import numpy as np

N_WORDS = 128 // 16  # full 128-bit hash
FORM_FACTORS = ("xray", "unit")

SCHEMA = """
CREATE TABLE IF NOT EXISTS rinse (
    refcode TEXT PRIMARY KEY,
    hash_xray BLOB NOT NULL CHECK (length(hash_xray) = 16),  -- 128 bits
    hash_unit BLOB NOT NULL CHECK (length(hash_unit) = 16),
    descriptor_xray BLOB NOT NULL,  -- 128 x float32
    descriptor_unit BLOB NOT NULL   -- 128 x float32
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS proquint_words (
    value BLOB PRIMARY KEY,     -- 2 bytes, big-endian 16-bit value
    word TEXT NOT NULL          -- blocklist-sanitised, as rinse_descriptor emits
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS failures (
    refcode TEXT PRIMARY KEY,
    error TEXT NOT NULL
) WITHOUT ROWID;
"""



def _view_sql() -> str:
    cols = []
    for k in FORM_FACTORS:
        words = " || '-' || ".join(
            f"(SELECT word FROM proquint_words WHERE value = substr(r.hash_{k}, {2 * i + 1}, 2))"
            for i in range(N_WORDS)
        )
        cols.append(f"{words} AS proquint_{k}")
    return (
        "DROP VIEW IF EXISTS rinse_view;\n"
        f"CREATE VIEW rinse_view AS SELECT r.refcode, {', '.join(cols)}, "
        "r.hash_xray, r.hash_unit, r.descriptor_xray, r.descriptor_unit FROM rinse r;"
    )


_reader = None
_params = None


def hash_bits_bytes(desc) -> bytes:
    """128-bit hash as 16 big-endian bytes (raw PCA sign bits, no proquint sanitising)."""
    from rinse_descriptor._hash import _load_pca_components

    components, mean = _load_pca_components(None)
    vec = np.asarray(desc, dtype=np.float64).ravel()
    bits = components[: N_WORDS * 16] @ (vec - mean) > 0
    return np.packbits(bits).tobytes()


def _worker_init() -> None:
    global _reader, _params
    from ccdc.io import EntryReader
    from rinse_descriptor import RinseParams

    _reader = EntryReader("CSD")
    _params = RinseParams()


def _entry_to_res_string(entry) -> str:
    from ccdc.io import CrystalWriter

    fd, tmp_name = tempfile.mkstemp(suffix=".res")
    os.close(fd)
    Path(tmp_name).unlink(missing_ok=True)
    try:
        with CrystalWriter(tmp_name, format="res") as writer:
            writer.write(entry.crystal)
        res = Path(tmp_name).read_text(encoding="utf-8", errors="replace")
        if not res.rstrip().endswith("END"):
            res = f"{res.rstrip()}\nEND\n"
        return res
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def _compute_one(refcode: str):
    from rinse_descriptor import (
        compute_power_spectrum,
        compute_structure_factors,
        load_res,
        power_spectrum_to_vector,
    )

    res = _entry_to_res_string(_reader.entry(refcode))
    xrs = load_res(StringIO(res))
    if xrs.scatterers().size() == 0:
        raise ValueError("no scatterers")
    out = []
    for ff in FORM_FACTORS:
        refl = compute_structure_factors(
            xrs,
            sin_theta_over_lambda_max=_params.sin_theta_over_lambda_max,
            form_factor_type=ff,
        )
        desc = power_spectrum_to_vector(compute_power_spectrum(refl, params=_params))
        out.append((hash_bits_bytes(desc), np.asarray(desc, np.float32).tobytes()))
    (hx, dx), (hu, du) = out
    return hx, hu, dx, du


def _worker_batch(refcodes: list[str]):
    """Return (ok_rows, failure_rows) for a batch of refcodes."""
    ok, bad = [], []
    for rc in refcodes:
        try:
            hx, hu, dx, du = _compute_one(rc)
            ok.append((rc, hx, hu, dx, du))
        except Exception as exc:  # noqa: BLE001 - record and continue
            bad.append((rc, f"{type(exc).__name__}: {exc}"))
    return ok, bad


def _migrate_text_hashes(con: sqlite3.Connection) -> None:
    """Convert a legacy table with proquint TEXT hashes to 16-byte BLOB hashes."""
    cols = {r[1]: r[2] for r in con.execute("PRAGMA table_info(rinse)")}
    if not cols or cols["hash_xray"].upper() != "TEXT":
        return
    print("Migrating legacy rinse table to binary hashes...", file=sys.stderr)
    con.executescript("DROP VIEW IF EXISTS rinse_view; ALTER TABLE rinse RENAME TO rinse_legacy;")
    con.executescript(SCHEMA)
    rows = con.execute(
        "SELECT refcode, descriptor_xray, descriptor_unit FROM rinse_legacy"
    ).fetchall()
    with con:
        con.executemany(
            "INSERT INTO rinse VALUES (?,?,?,?,?)",
            (
                (
                    rc,
                    hash_bits_bytes(np.frombuffer(dx, np.float32)),
                    hash_bits_bytes(np.frombuffer(du, np.float32)),
                    dx,
                    du,
                )
                for rc, dx, du in rows
            ),
        )
        con.execute("DROP TABLE rinse_legacy")
    con.execute("VACUUM")


def _populate_proquint_words(con: sqlite3.Connection) -> None:
    if con.execute("SELECT count(*) FROM proquint_words").fetchone()[0] == 65536:
        return
    from rinse_descriptor._hash import _int16_to_proquint, _sanitise_word

    with con:
        con.executemany(
            "INSERT OR REPLACE INTO proquint_words VALUES (?,?)",
            (
                (v.to_bytes(2, "big"), _sanitise_word(_int16_to_proquint(v)))
                for v in range(65536)
            ),
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default="rinse_csd.sqlite")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N new refcodes")
    ap.add_argument("--retry-failures", action="store_true", help="Reprocess refcodes in failures")
    args = ap.parse_args()

    from ccdc.io import EntryReader

    print("Listing CSD refcodes...", file=sys.stderr)
    reader = EntryReader("CSD")
    all_refcodes = [reader.identifier(i) for i in range(len(reader))]

    con = sqlite3.connect(args.db)
    con.execute("PRAGMA journal_mode=WAL")
    _migrate_text_hashes(con)
    con.executescript(SCHEMA)
    _populate_proquint_words(con)
    con.executescript(_view_sql())
    if args.retry_failures:
        con.execute("DELETE FROM failures")
    done = {r[0] for r in con.execute("SELECT refcode FROM rinse")}
    done |= {r[0] for r in con.execute("SELECT refcode FROM failures")}
    todo = [rc for rc in all_refcodes if rc not in done]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(all_refcodes)} entries, {len(done)} done, {len(todo)} to process", file=sys.stderr)

    bs = args.batch_size
    batches = [todo[i : i + bs] for i in range(0, len(todo), bs)]
    n_ok = n_bad = 0
    t0 = time.perf_counter()
    with mp.Pool(max(1, args.jobs), initializer=_worker_init, maxtasksperchild=200) as pool:
        for ok, bad in pool.imap_unordered(_worker_batch, batches):
            with con:
                con.executemany("INSERT OR REPLACE INTO rinse VALUES (?,?,?,?,?)", ok)
                con.executemany("INSERT OR REPLACE INTO failures VALUES (?,?)", bad)
            n_ok += len(ok)
            n_bad += len(bad)
            elapsed = time.perf_counter() - t0
            rate = (n_ok + n_bad) / elapsed
            remaining = (len(todo) - n_ok - n_bad) / rate if rate else float("inf")
            print(
                f"\r{n_ok} ok, {n_bad} failed  {rate:.1f}/s  ETA {remaining / 3600:.1f} h",
                end="",
                file=sys.stderr,
                flush=True,
            )
    print(file=sys.stderr)
    con.close()


if __name__ == "__main__":
    main()
