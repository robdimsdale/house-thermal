#!/usr/bin/env python3
"""Check the ecobee downloads the analysis reads, as merged in memory
(reports.py).

Checks:
  - each file covers exactly the dates in its header, at 5-minute intervals
  - every file is from the same thermostat
  - no gaps between files, and no timestamp out of order
  - overlapping files: what a later download revises, and unfinished rows dropped
  - key columns parse as numbers and are within sane ranges

Daylight saving changes (one missing hour in spring, one repeated hour in
autumn) are noted but expected.

Usage: python -m validate.reports [directory or file]
"""
import sys
from collections import Counter
from datetime import timedelta

import reports
from common import CONFIG

# Column: (min, max). Empty values are counted but not errors.
RANGES = {
    "Current Temp (F)": (30, 110),
    "Outdoor Temp (F)": (-10, 130),
    "Current Humidity (%RH)": (0, 100),
    "Cool Set Temp (F)": (40, 100),
    "Heat Set Temp (F)": (40, 100),
    CONFIG.cool_col: (0, 300),
    CONFIG.heat_col: (0, 300),
    CONFIG.fan_col: (0, 300),
}


def is_dst_change(a, b):
    """True if consecutive rows a and b skip an hour early on a Sunday in March, or repeat
    one early on a Sunday in November."""
    if a.weekday() != 6 or not 0 <= a.hour <= 3:
        return False
    return (a.month == 3 and b - a == reports.STEP + timedelta(hours=1)) or (
        a.month == 11 and b - a == reports.STEP - timedelta(hours=1))


def main():
    m = reports.merge(reports.files_in(sys.argv[1] if len(sys.argv) > 1 else CONFIG.reports))
    problems, notes = list(m.problems), list(m.notes)
    for path, start, end, n, cols in m.files:
        print(f"{path.name}: {start} to {end}, {n} rows, {cols} columns")

    for a, b in zip(m.stamps, m.stamps[1:]):
        if b - a == reports.STEP:
            continue
        if is_dst_change(a, b):
            notes.append(f"daylight saving change after {a}")
        elif b <= a:
            problems.append(f"{b} follows {a}: duplicate or out of order")
        else:
            problems.append(f"gap from {a} to {b}")

    empty = Counter()
    for row in m.rows:
        for col, (lo, hi) in RANGES.items():
            v = row.get(col, "")
            if v == "":
                empty[col] += 1
                continue
            try:
                x = float(v)
            except ValueError:
                problems.append(f"{row['Date']} {row['Time']}: {col} = {v!r} is not a number")
                continue
            if not lo <= x <= hi:
                problems.append(f"{row['Date']} {row['Time']}: {col} = {x} outside {lo}-{hi}")

    print(f"\n{len(m.rows)} rows, {len(m.header)} columns, {m.stamps[0]} to {m.stamps[-1]}")
    for col, n in empty.items():
        print(f"  {col}: {n} empty ({100 * n / len(m.rows):.2f}%)")
    for n in notes:
        print(f"  note: {n}")
    for prob in problems[:50]:
        print(f"  PROBLEM: {prob}")
    if len(problems) > 50:
        print(f"  ... and {len(problems) - 50} more problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
