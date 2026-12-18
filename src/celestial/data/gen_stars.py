#!/usr/bin/env python3
"""Generates the star table and the constellation lines from the Yale Bright Star Catalogue,
5th revised edition, as NASA HEASARC serves it (US Government Works):

    https://heasarc.gsfc.nasa.gov/FTP/heasarc/dbase/tdat_files/heasarc_bsc5p.tdat.gz

Usage: python3 -I gen_stars.py heasarc_bsc5p.tdat.gz

Writes, next to this script:
  stars.bin - every star to visual magnitude 5.5, brightest first, 8 bytes each, little-endian:
              right ascension J2000 (u16, a full turn = 65536), declination J2000 (i16,
              90 degrees = 32767), magnitude (u8, (V + 2) * 20), B-V colour (i8, * 50) and the
              Harvard Revised number (u16).
  lines.rs  - the constellation figures, our own: pairs of indices into the star table.

Proper motion is left out: in a century the fastest of these stars moves well under a
pixel's width at any field of view the screensaver uses, bar a handful of near ones by a
fraction of a degree.
"""

import gzip
import os
import re
import struct
import subprocess
import sys

LIMIT = 5.5

# Our own figures, by Bayer letter and constellation; a letter with several catalogued
# components (Gam1, Gam2) takes the brightest unless its number is given. Each entry is a
# chain: consecutive stars are joined.
FIGURES = {
    "Aries": [["Gam Ari", "Bet Ari", "Alp Ari"]],
    "Taurus": [
        ["Lam Tau", "Gam Tau", "Del1Tau", "Eps Tau", "Bet Tau"],
        ["Gam Tau", "The2Tau", "Alp Tau", "Zet Tau"],
    ],
    "Gemini": [
        ["Alp Gem", "Tau Gem", "Eps Gem", "Mu Gem", "Eta Gem"],
        ["Bet Gem", "Del Gem", "Zet Gem", "Gam Gem"],
        ["Alp Gem", "Bet Gem"],
        ["Tau Gem", "Del Gem"],
    ],
    "Cancer": [["Alp Cnc", "Del Cnc", "Bet Cnc"], ["Del Cnc", "Gam Cnc", "Iot Cnc"]],
    "Leo": [
        ["Eps Leo", "Mu Leo", "Zet Leo", "Gam Leo", "Eta Leo", "Alp Leo"],
        ["Gam Leo", "Del Leo", "Bet Leo", "The Leo", "Alp Leo"],
        ["Del Leo", "The Leo"],
    ],
    "Virgo": [
        ["Bet Vir", "Eta Vir", "Gam Vir", "Alp Vir"],
        ["Gam Vir", "Del Vir", "Eps Vir"],
        ["Alp Vir", "Zet Vir", "Del Vir"],
    ],
    "Libra": [["Sig Lib", "Alp Lib", "Bet Lib", "Gam Lib", "Alp Lib"]],
    "Scorpius": [
        ["Bet Sco", "Del Sco", "Pi Sco"],
        ["Del Sco", "Sig Sco", "Alp Sco", "Tau Sco", "Eps Sco", "Mu Sco", "Zet Sco"],
        ["Zet Sco", "Eta Sco", "The Sco", "Iot Sco", "Kap Sco", "Lam Sco"],
    ],
    "Sagittarius": [
        ["Gam Sgr", "Del Sgr", "Eps Sgr", "Gam Sgr"],
        ["Del Sgr", "Lam Sgr", "Phi Sgr", "Sig Sgr", "Tau Sgr", "Zet Sgr", "Eps Sgr"],
        ["Del Sgr", "Phi Sgr"],
        ["Zet Sgr", "Phi Sgr"],
    ],
    "Capricornus": [
        ["Alp Cap", "Bet Cap", "Psi Cap", "Ome Cap", "Zet Cap", "Del Cap"],
        ["Del Cap", "Gam Cap", "The Cap", "Alp Cap"],
    ],
    "Aquarius": [
        ["Eps Aqr", "Bet Aqr", "Alp Aqr", "Gam Aqr", "Zet Aqr", "Eta Aqr"],
        ["Alp Aqr", "The Aqr", "Lam Aqr", "Del Aqr"],
    ],
    "Pisces": [
        ["Gam Psc", "Kap Psc", "Lam Psc", "Iot Psc", "The Psc", "Gam Psc"],
        [
            "Iot Psc",
            "Ome Psc",
            "Del Psc",
            "Eps Psc",
            "Zet Psc",
            "Mu Psc",
            "Nu Psc",
            "Alp Psc",
        ],
        ["Alp Psc", "Omi Psc", "Eta Psc"],
    ],
    "Crux": [["Alp Cru", "Gam Cru"], ["Bet Cru", "Del Cru"]],
    "the Pointers": [["Alp Cen", "Bet Cen"]],
}


def read(path):
    names, rows, data = None, [], False
    with gzip.open(path, "rt", encoding="latin-1") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("line[1] = "):
                names = line[len("line[1] = ") :].split()
            elif line == "<DATA>":
                data = True
            elif line == "<END>":
                break
            elif data:
                fields = line.split("|")
                rows.append(dict(zip(names, fields)))
    if not names or not rows:
        sys.exit("ABORT: no header or no rows")
    return rows


def label(name):
    """A catalogue name without its Flamsteed number: Gam2Ari."""
    return " ".join(re.sub(r"^\d+", "", name.strip()).split())


def main():
    rows = read(sys.argv[1])
    stars = []
    for r in rows:
        if not r["vmag"].strip() or not r["hr"].strip():
            continue
        v = float(r["vmag"])
        if v > LIMIT:
            continue
        bv = float(r["bv_color"]) if r["bv_color"].strip() else 0.6
        stars.append(
            (v, float(r["ra"]), float(r["dec"]), bv, int(r["hr"]), r["alt_name"])
        )
    stars.sort(key=lambda s: (s[0], s[4]))
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "stars.bin"), "wb") as out:
        for v, ra, dec, bv, hr, _ in stars:
            out.write(
                struct.pack(
                    "<HhBbH",
                    round(ra / 360.0 * 65536) % 65536,
                    max(-32767, min(32767, round(dec / 90.0 * 32767))),
                    max(0, min(255, round((v + 2.0) * 20.0))),
                    max(-127, min(127, round(bv * 50.0))),
                    hr,
                )
            )
    index = {}
    for i, (v, *_, name) in enumerate(stars):
        m = re.match(
            r"^([A-Z][a-z]{1,2}) ?(\d?)([A-Z][a-z]{2})$",
            re.sub(r"^\d+", "", name.strip()).replace("  ", " "),
        )
        if m:
            index.setdefault((m.group(1), m.group(3)), []).append((i, m.group(2)))

    def find(label):
        m = re.match(r"^([A-Z][a-z]{1,2}) ?(\d?)([A-Z][a-z]{2})$", label)
        if not m:
            sys.exit(f"ABORT: bad label {label!r}")
        found = [
            i
            for i, n in index.get((m.group(1), m.group(3)), [])
            if not m.group(2) or n == m.group(2)
        ]
        if not found:
            sys.exit(f"ABORT: {label!r} not in the catalogue to magnitude {LIMIT}")
        return min(found)  # brightest first: the lowest index

    lines = []
    for figure, chains in FIGURES.items():
        for chain in chains:
            ids = [find(s) for s in chain]
            for a, b in zip(ids, ids[1:]):
                lines.append((figure, a, b, label(stars[a][5]), label(stars[b][5])))
    with open(os.path.join(here, "lines.rs"), "w") as out:
        out.write(
            "// Generated by gen_stars.py from the Yale Bright Star Catalogue (NASA HEASARC); do not edit.\n"
        )
        out.write(
            "// The constellation figures: pairs of indices into the star table.\n\n"
        )
        out.write(f"pub const STAR_COUNT: usize = {len(stars)};\n\n")
        out.write("pub static LINES: [(u16, u16); %d] = [\n" % len(lines))
        last = None
        for figure, a, b, na, nb in lines:
            if figure != last:
                out.write(f"    // {figure}\n")
                last = figure
            out.write(f"    ({a}, {b}), // {na} - {nb}\n")
        out.write("];\n")
    rs = os.path.join(here, "lines.rs")
    subprocess.run(["rustfmt", "--edition", "2024", rs], check=True)
    print(f"{len(stars)} stars, {len(lines)} lines")


main()
