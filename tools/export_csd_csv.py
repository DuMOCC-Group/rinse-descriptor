"""Dump the RINSE SQLite database to CSV, ready for ``COPY`` into PostgreSQL.

Columns: refcode, hash_xray, hash_unit, descriptor_xray, descriptor_unit.
Hashes are written as hyphen-separated proquint words; descriptors use the
pgvector text format ``[v1,v2,...]`` (float32, 9 significant digits).

Usage:
    python export_csd_csv.py                       # rinse_csd.sqlite -> rinse_csd.csv
    python export_csd_csv.py --db in.sqlite --out out.csv

Example import (pgvector):
    CREATE TABLE rinse (refcode text PRIMARY KEY, hash_xray text, hash_unit text,
                        descriptor_xray vector(128), descriptor_unit vector(128));
    \\copy rinse FROM 'rinse_csd.csv' WITH (FORMAT csv, HEADER)
"""

import argparse
import csv
import sqlite3
import sys

import numpy as np


def _proquint(blob: bytes, words: dict[bytes, str]) -> str:
    return "-".join(words[blob[i : i + 2]] for i in range(0, len(blob), 2))


def _vector(blob: bytes) -> str:
    return "[" + ",".join(f"{x:.9g}" for x in np.frombuffer(blob, np.float32).tolist()) + "]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default="rinse_csd.sqlite")
    ap.add_argument("--out", default="rinse_csd.csv")
    args = ap.parse_args()

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    words = dict(con.execute("SELECT value, word FROM proquint_words"))
    total = con.execute("SELECT count(*) FROM rinse").fetchone()[0]

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["refcode", "hash_xray", "hash_unit", "descriptor_xray", "descriptor_unit"])
        cur = con.execute(
            "SELECT refcode, hash_xray, hash_unit, descriptor_xray, descriptor_unit "
            "FROM rinse ORDER BY refcode"
        )
        for n, (rc, hx, hu, dx, du) in enumerate(cur, 1):
            w.writerow([rc, _proquint(hx, words), _proquint(hu, words), _vector(dx), _vector(du)])
            if n % 10000 == 0:
                print(f"\r{n}/{total}", end="", file=sys.stderr, flush=True)
    print(f"\rWrote {total} rows to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
