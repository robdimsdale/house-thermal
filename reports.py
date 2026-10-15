"""ecobee's report downloads, merged in memory.

ecobee's Download Data (HomeIQ → System Monitor) covers about a month per file,
and its columns change over time (new capacity and consumption columns, renamed
remote sensors), so files are merged by column name rather than concatenated:
each row has every column from every file, empty where a file doesn't have it.

Files may overlap, e.g. a month downloaded partway through its last day plus
that day downloaded again later. A download taken partway through a day ends in
rows ecobee hasn't finished: past the last interval with a runtime, it carries
the temperatures forward with no runtimes, then leaves them empty. Those
trailing rows are dropped (a later download has them). For a timestamp in more
than one file, the values are merged: empty values are filled from the other
file, and where both files have a value the file ending later wins, being the
later download: ecobee revises its data afterwards, re-aggregating readings and
cycles between neighbouring intervals (a fraction of a degree indoors and
seconds of runtime, the day's total about the same). The revisions are counted
in a note.

Rows stay in each file's order, which is the thermostat's: ecobee reports local
time, so daylight saving shows up as one missing hour in spring and one
repeated hour in autumn, and sorting by timestamp would interleave the repeat.
"""
import csv
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

STEP = timedelta(minutes=5)


@dataclass
class Merged:
    rows: list                    # dicts keyed by column name, in time order
    stamps: list                  # each row's datetime
    header: list                  # every column, in first-seen order
    files: list                   # (path, start date, end date, rows, columns) per file
    thermostat: str = None
    problems: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def files_in(path):
    """The .csv files in a directory, or the one file given."""
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        raise SystemExit(f"no .csv files in {path}")
    return files


def timestamp(row):
    return datetime.strptime(f"{row['Date']} {row['Time']}", "%Y-%m-%d %H:%M:%S")


def read_file(path):
    """(metadata, header, rows) for one ecobee download. Skips its '#'
    metadata lines (kept as {(field, key): value}) and blank lines."""
    meta = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        lines = f.read().splitlines()
    data = []
    for line in lines:
        if line.startswith("#"):
            parts = line.split(",")
            if len(parts) >= 4:
                meta[(parts[1], parts[2])] = parts[3]
        elif line.strip():
            data.append(line)
    reader = csv.reader(data)
    # ecobee ends each line with a comma, which csv reads as an extra, unnamed field.
    header = next(reader)
    rows = [{h: v for h, v in zip(header, values) if h} for values in reader if values != header]
    return meta, [h for h in header if h], rows


def finished(rows, header):
    """How many of a download's rows are finished: up to the last with a
    runtime (a "(sec)" column); all of them if it has no runtime columns."""
    runtimes = [h for h in header if h.endswith("(sec)")]
    if not runtimes:
        return len(rows)
    for i in range(len(rows), 0, -1):
        if any(rows[i - 1].get(h, "") != "" for h in runtimes):
            return i
    return 0


def merge(paths):
    """Every file's rows, merged; see the module docstring."""
    m = Merged(rows=[], stamps=[], header=[], files=[])
    loaded = []
    for path in paths:
        meta, file_header, rows = read_file(path)
        ident = meta.get(("Thermostat", "identifier"))
        if m.thermostat and ident != m.thermostat:
            m.problems.append(f"{path.name}: thermostat {ident}, not {m.thermostat}")
        m.thermostat = m.thermostat or ident
        start = date.fromisoformat(meta[("Start", "date")])
        end = date.fromisoformat(meta[("End", "date")])
        for h in file_header:
            if h not in m.header:
                m.header.append(h)
        stamps = [timestamp(r) for r in rows]
        m.files.append((path, start, end, len(rows), len(file_header)))
        if not stamps:
            m.problems.append(f"{path.name}: no rows")
            continue
        if stamps[0] != datetime.combine(start, datetime.min.time()):
            m.problems.append(f"{path.name}: starts {stamps[0]}, header says {start}")
        if stamps[-1] != datetime.combine(end, datetime.min.time()) + timedelta(days=1) - STEP:
            m.problems.append(f"{path.name}: ends {stamps[-1]}, header says {end}")
        kept = finished(rows, file_header)
        if kept < len(rows):
            m.notes.append(f"{path.name}: dropping {len(rows) - kept} unfinished rows from {stamps[kept]} on")
        loaded.append((start, end, path, list(zip(stamps[:kept], rows[:kept]))))

    loaded.sort(key=lambda f: (f[0], f[1]))
    index = {}  # timestamp: position in m.rows, for merging overlapping files
    ends = {}   # timestamp: {column: end date of the file its value came from}
    covered_to = None
    for start, end, path, rows in loaded:
        if covered_to and start > covered_to + timedelta(days=1):
            m.problems.append(f"no file covers {covered_to + timedelta(days=1)} to {start - timedelta(days=1)}")
        last = m.stamps[-1] if m.stamps else None
        overlapped = filled = revised = revised_rows = kept_older = 0
        for stamp, row in rows:
            if last is None or stamp > last:
                index[stamp] = len(m.rows)
                m.rows.append(row)
                m.stamps.append(stamp)
                ends[stamp] = dict.fromkeys(row, end)
                continue
            if stamp not in index:
                m.problems.append(f"{path.name}: {stamp} is out of order")
                continue
            overlapped += 1
            existing, source = m.rows[index[stamp]], ends[stamp]
            row_revised = False
            for col, v in row.items():
                if v == "":
                    continue
                if existing.get(col, "") == "":
                    existing[col] = v
                    source[col] = end
                    filled += 1
                elif existing[col] != v:
                    if end >= source[col]:
                        existing[col] = v
                        source[col] = end
                        revised += 1
                        row_revised = True
                    else:
                        kept_older += 1
            revised_rows += row_revised
        if overlapped:
            m.notes.append(f"{path.name} overlaps earlier files for {overlapped} rows, filling {filled} empty values")
        if revised:
            m.notes.append(f"{path.name} revises {revised} values in {revised_rows} rows of earlier files")
        if kept_older:
            m.notes.append(f"{path.name} differs in {kept_older} values from files ending later, which are kept")
        covered_to = max(covered_to or end, end)
    return m
