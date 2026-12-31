"""Shared by the analysis scripts: the house's configuration, the report, and
which rows had the windows open.

The report is every ecobee download in the reports directory, merged in memory
(reports.py). Which windows were open comes from the windows file where it
covers the report (load_windows), and before that from the System Setting.
Where the file covers it, a row also has how many windows were open.

Settings come from config.toml beside this file (copy config.example.toml), or
the file named by $THERMOSTAT_CONFIG.
"""
import csv
import functools
import os
import sys
import tomllib
from datetime import date, datetime, time, timedelta
from pathlib import Path

import reports

HERE = Path(__file__).resolve().parent
NO_VALUE = -5002  # ecobee's "no value", in a few columns; treated as missing
FLOOR_HEIGHTS = {"downstairs": 0, "mid": 0.5, "upstairs": 1}  # [floor_heights] by default


# Every setting Config reads: top-level keys, and each table's keys.
KNOWN = {
    "reports": None, "model": None, "weather": None, "windows": None, "day_start": None, "day_end": None, "bedtime": None,
    "off_means_open_at_night_from": None,
    "overrides": {"start", "end", "windows", "hvac", "data", "doors"},
    "setpoints": {"day_cool", "day_heat", "night_cool", "night_heat"},
    "columns": {"heat", "cool", "fan"},
    "preferences": {"open_windows_worth", "aligned_within", "open_range_margin", "discomfort_worth"},
    "comfort": {"bands", "max_indoor", "min_indoor"},
    "sources": {"outdoor", "solar", "wind"},
    "window_sets": {"day", "night"},
    "facades": None, "openings": None, "floor_heights": None,  # any keys: validate.ventilation reads them
    "sensors": None, "floors": None, "doors": None,  # any keys: sensor and floor names
}


def unknown_settings(c):
    """Settings in the config file that Config doesn't read, e.g. a key placed
    after a [table] header, which TOML puts in that table."""
    out = []
    for k, v in c.items():
        if k not in KNOWN:
            out.append(k)
        elif isinstance(KNOWN[k], set) and isinstance(v, dict):
            out += [f"{k}.{kk}" for kk in v if kk not in KNOWN[k]]
        elif isinstance(KNOWN[k], set) and isinstance(v, list):
            out += [f"{k}[{i}].{kk}" for i, t in enumerate(v) if isinstance(t, dict)
                    for kk in t if kk not in KNOWN[k]]
    return out


class Override:
    """A stretch where you say what the house was doing, over what the report
    implies: [start, end), and windows ("open", "closed", or a list of the
    windows that were open, by their names in the windows file), hvac ("off"),
    data ("bad": the report's readings are wrong, and the rows are left out)
    and/or doors ({room: "open" or "closed"}, over [doors]' schedule), None
    (or {}) where it doesn't say. start and end are dates or local times; a date
    alone as start is that midnight, as end the midnight after, so a range of
    dates includes its last day."""

    def __init__(self, t):
        if not isinstance(t, dict):
            raise ValueError(f"an override is a table ([[overrides]]), not {t!r}")
        if "start" not in t or "end" not in t:
            raise ValueError(f"an override needs a start and an end: {t}")
        self.start = self._when(t["start"], end=False)
        self.end = self._when(t["end"], end=True)
        if self.end <= self.start:
            raise ValueError(f"an override ends before it starts: {t}")
        self.windows = t.get("windows")
        self.named = None  # the windows it says were open, if it names them
        if isinstance(self.windows, list):
            if not self.windows or not all(isinstance(w, str) for w in self.windows):
                raise ValueError(f'an override\'s windows, as a list, names the windows open ("closed" for none): {t}')
            self.windows, self.named = "open", frozenset(self.windows)
        self.hvac = t.get("hvac")
        self.data = t.get("data")
        self.doors = t.get("doors", {})
        if self.windows not in (None, "open", "closed"):
            raise ValueError(f'an override\'s windows is "open", "closed" or a list of windows: {t}')
        if self.hvac not in (None, "off"):
            raise ValueError(f'an override\'s hvac is "off": {t}')
        if self.data not in (None, "bad"):
            raise ValueError(f'an override\'s data is "bad": {t}')
        if not (isinstance(self.doors, dict) and all(v in ("open", "closed") for v in self.doors.values())):
            raise ValueError(f'an override\'s doors is a table of room = "open" or "closed": {t}')
        if self.windows is None and self.hvac is None and self.data is None and not self.doors:
            raise ValueError(f"an override says nothing (no windows, hvac, data or doors): {t}")

    @staticmethod
    def _when(v, end):
        """A date, or a date and time, as a datetime: see the class."""
        v = str(v)  # TOML's own dates and times arrive parsed
        if len(v) == 10:
            d = datetime.combine(date.fromisoformat(v), time())
            return d + timedelta(days=1) if end else d
        return datetime.fromisoformat(v)

    def covers(self, dt):
        return self.start <= dt < self.end


class Config:
    def __init__(self, c):
        self.reports = HERE / c.get("reports", "data")
        self.model = HERE / c.get("model", "model.json")
        self.weather = HERE / c.get("weather", "weather")
        self.windows = HERE / c.get("windows", "windows.csv")
        src = c.get("sources", {})
        self.outdoor_source = src.get("outdoor")
        self.solar_source = src.get("solar")
        self.wind_source = src.get("wind")
        self.day_start = time.fromisoformat(c.get("day_start", "06:00"))
        self.day_end = time.fromisoformat(c.get("day_end", "18:00"))
        self.bedtime = time.fromisoformat(c.get("bedtime", "22:00"))
        if self.day_start <= self.bedtime < self.day_end:
            raise ValueError(f"bedtime {self.bedtime} is in the day ({self.day_start}..{self.day_end})")
        night_from = c.get("off_means_open_at_night_from")
        self.off_means_open_at_night_from = date.fromisoformat(str(night_from)) if night_from else None
        self.overrides = [Override(t) for t in c.get("overrides", [])]
        s = c.get("setpoints", {})
        self.day_cool = float(s.get("day_cool", 75))
        self.day_heat = float(s.get("day_heat", 68))
        self.night_cool = float(s.get("night_cool", 72))
        self.night_heat = float(s.get("night_heat", 66))
        cols = c.get("columns", {})
        self.heat_col = cols.get("heat", "Heat Stage 1 (sec)")
        self.cool_col = cols.get("cool", "Cool Stage 1 (sec)")
        self.fan_col = cols.get("fan", "Fan (sec)")
        prefs = c.get("preferences", {})
        self.open_windows_worth = float(prefs.get("open_windows_worth", 10))
        self.discomfort_worth = float(prefs["discomfort_worth"]) if "discomfort_worth" in prefs else None
        if self.discomfort_worth is not None and self.discomfort_worth < 0:
            raise ValueError(f"preferences.discomfort_worth is HVAC minutes, 0 or more: {self.discomfort_worth:g}")
        self.aligned_within = float(prefs.get("aligned_within", 30))
        self.open_range_margin = float(prefs.get("open_range_margin", 2))
        if self.open_range_margin < 0:
            raise ValueError(f"preferences.open_range_margin is °F, 0 or more: {self.open_range_margin:g}")
        comfort = c.get("comfort", {})
        h, k = self.day_heat, self.day_cool
        self.bands = sorted(float(b) for b in comfort.get("bands", [h - 4, h - 2, h, k, k + 2, k + 5, k + 8]))
        if not (h in self.bands and k in self.bands):
            raise ValueError(f"comfort.bands {self.bands} must include day_heat ({h:g}) and day_cool ({k:g})")
        self.max_indoor = float(comfort["max_indoor"]) if "max_indoor" in comfort else None
        self.min_indoor = float(comfort["min_indoor"]) if "min_indoor" in comfort else None
        sets = c.get("window_sets", {})
        self.day_windows = sets.get("day", "all")
        self.night_windows = sets.get("night", self.day_windows)
        for name, v in (("day", self.day_windows), ("night", self.night_windows)):
            if v != "all" and not (isinstance(v, list) and all(isinstance(w, str) for w in v)):
                raise ValueError(f'window_sets.{name} is "all" or a list of window names: {v!r}')
        self.facades = {k: float(v) for k, v in c.get("facades", {}).items()}
        self.openings = c.get("openings", {})
        self.floor_heights = {k: float(v) for k, v in c.get("floor_heights", FLOOR_HEIGHTS).items()}
        for floor, h in self.floor_heights.items():
            if not 0 <= h <= 1:
                raise ValueError(f"floor_heights.{floor} is from 0 (the lowest floor) to 1 (the top): {h}")
        self.sensors = None
        if "sensors" in c:
            self.sensors = {}
            for name, cols in c["sensors"].items():
                cols = [cols] if isinstance(cols, str) else cols
                if not (isinstance(cols, list) and cols and all(isinstance(col, str) for col in cols)):
                    raise ValueError(f"sensors.{name} is a column name or a list of them: {cols!r}")
                self.sensors[name] = cols
        self.floors = None
        if "floors" in c:
            self.floors = {}
            seen = set()
            for floor, names in c["floors"].items():
                if not (isinstance(names, list) and names and all(isinstance(n, str) for n in names)):
                    raise ValueError(f"floors.{floor} is a list of sensor names: {names!r}")
                if self.sensors is not None and set(names) - set(self.sensors):
                    raise ValueError(f"floors.{floor}: {', '.join(sorted(set(names) - set(self.sensors)))} "
                                     f"isn't in [sensors]")
                if seen & set(names):
                    raise ValueError(f"floors.{floor}: {', '.join(sorted(seen & set(names)))} is on another floor too")
                seen |= set(names)
                self.floors[floor] = names
            if not self.floors:
                raise ValueError("[floors] names no floors")
        self.doors = {}
        for room, span in c.get("doors", {}).items():
            try:
                a, b = (time.fromisoformat(x.strip()) for x in span.split("-"))
            except (AttributeError, ValueError):
                raise ValueError(f'doors.{room} is when its door is closed each day, "HH:MM-HH:MM": {span!r}') from None
            if self.sensors is not None and room not in self.sensors:
                raise ValueError(f"doors.{room} isn't in [sensors]")
            self.doors[room] = (a, b)


def load_config():
    path = Path(os.environ.get("THERMOSTAT_CONFIG", HERE / "config.toml"))
    if not path.exists():
        sys.exit(f"{path} not found: copy config.example.toml to config.toml and edit it")
    with open(path, "rb") as f:
        c = tomllib.load(f)
    for name in unknown_settings(c):
        print(f"warning: {path.name}: {name} isn't a setting, so it's ignored "
              f"(a key after a [table] header belongs to that table)", file=sys.stderr)
    try:
        return Config(c)
    except ValueError as e:
        sys.exit(f"{path.name}: {e}")


CONFIG = load_config()


# ── The report ───────────────────────────────────────────────────────────────

def load_report(path=None):
    """The report's rows, as dicts keyed by column name, in time order: every
    download in the reports directory (or the directory or file given), merged.
    Problems merging them are summed up on stderr; validate.reports lists them."""
    m = reports.merge(reports.files_in(path or CONFIG.reports))
    if m.problems:
        print(f"warning: {len(m.problems)} problems merging the reports; "
              f"python -m validate.reports lists them", file=sys.stderr)
    return m.rows


def num(v):
    """A cell as a float, or None if blank, unparseable or ecobee's -5002."""
    try:
        f = float(v)
    except (ValueError, TypeError):
        return None
    return None if f == NO_VALUE else f


def row_time(r):
    """The row's local date and time, or None."""
    try:
        return datetime.strptime(f"{r['Date']} {r['Time']}", "%Y-%m-%d %H:%M:%S")
    except (ValueError, KeyError, TypeError):
        return None


# ── Times of day ────────────────────────────────────────────────────────────────

def clock(t):
    """A time of day as e.g. '6am' or '6:30pm'."""
    return t.strftime("%-I%p" if t.minute == 0 else "%-I:%M%p").lower()


# ── Window state ─────────────────────────────────────────────────────────────

def is_daytime(dt):
    return CONFIG.day_start <= dt.time() < CONFIG.day_end


def can_change(dt):
    """Whether the windows may be opened or closed at dt: by day, or in the
    evening from day_end up to bedtime (inclusive). Not between bedtime and
    day_start."""
    if is_daytime(dt):
        return True
    t = dt.time()
    if CONFIG.bedtime >= CONFIG.day_end:
        return CONFIG.day_end <= t <= CONFIG.bedtime
    return t >= CONFIG.day_end or t <= CONFIG.bedtime  # bedtime after midnight


def window_state(dt, system_setting, override=None, recorded=None):
    """'open' or 'closed'.

    1. An override that says: what it says, at any hour.
    2. The windows file's record (recorded, load_windows), at any hour.
    3. Outside the day (config day_start..day_end): closed, unless it's on or
       after off_means_open_at_night_from, when rule 4 applies at night too.
    4. System Setting "off": open. Turning the system off is the signal that
       the windows are open; the ecobee schedule alone doesn't say.
    5. Otherwise closed.
    """
    if override is not None:
        return override
    if recorded is not None:
        return recorded
    night_signal = CONFIG.off_means_open_at_night_from is not None and dt.date() >= CONFIG.off_means_open_at_night_from
    if not is_daytime(dt) and not night_signal:
        return "closed"
    if system_setting == "off":
        return "open"
    return "closed"


OPEN_SHARE = 0.5  # a 5-minute row is open if any window was for at least this share of it


def load_windows(path=None):
    """{local time: ('open' or 'closed', {window: share of the row it was
    open})} for each 5-minute row the windows file (config windows) records,
    {} if there's no file. It's a CSV, e.g. exported from Home Assistant's
    window toggles: time (unix seconds, the row's start) and windows_open, the
    share of the row any window was open, then the same for each window. Rows
    with windows_open empty are left out."""
    path = Path(path or CONFIG.windows)
    if not path.exists():
        return {}
    names = window_names(path)
    with open(path, newline="") as f:
        return {datetime.fromtimestamp(int(r["time"])):
                ("open" if float(r["windows_open"]) >= OPEN_SHARE else "closed", {n: float(r[n] or 0) for n in names})
                for r in csv.DictReader(f) if r["windows_open"]}


def window_shares(dt, recorded, override=None, named=None):
    """{window: share of the row it was open} at dt, or None where nothing
    says which were: the windows file's (recorded, load_windows' entry for dt,
    or None), unless an override (overridden) says otherwise. One naming the
    windows open (named) has those open and the rest closed. "open" keeps the
    file's windows if it has the row open too; if it has it closed, nobody
    recorded which were open, so it's the window set for the time of day
    (planned_names). Where the file doesn't have the row, that says too little
    to count them. "closed" has none open."""
    if named is not None:
        return {n: float(n in named) for n in window_names()}
    if recorded is None:
        return None
    state, shares = recorded
    if override == "closed":
        return dict.fromkeys(shares, 0.0)
    if override == "open" and state == "closed":
        usual = planned_names(dt)
        return {n: float(n in usual) for n in shares}
    return shares


@functools.cache
def window_names(path=None):
    """The windows the windows file records, in its order ([] without one)."""
    path = Path(path or CONFIG.windows)
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [k for k in next(csv.reader(f), []) if k not in ("time", "windows_open")]


@functools.cache
def window_set_names(which):
    """The windows window_sets' "day" or "night" set opens: "all" is every
    window the windows file records. None without a windows file."""
    names = window_names()
    if not names:
        return None
    v = CONFIG.day_windows if which == "day" else CONFIG.night_windows
    if v == "all":
        return names
    check_windows(v, f"window_sets.{which}")
    return v


def check_windows(windows, where):
    """Exit if any of the windows, from the config at where, isn't one the
    windows file records."""
    names = window_names()
    if not names:
        sys.exit(f"config.toml {where} names windows, but there's no windows file ({CONFIG.windows.name}) with them")
    unknown = set(windows) - set(names)
    if unknown:
        sys.exit(f"config.toml {where}: {', '.join(sorted(unknown))} isn't in {CONFIG.windows.name}; "
                 f"it has {', '.join(names)}")


def window_set(which):
    """How many windows window_sets' "day" or "night" set opens. None without
    a windows file."""
    names = window_set_names(which)
    return None if names is None else len(names)


def planned_set(dt):
    """Which window set a plan has open at dt when it has the windows open:
    the night set from bedtime to day_start, when nobody opens or closes them,
    otherwise the day set."""
    return "day" if can_change(dt) else "night"


def planned_windows(dt):
    """How many windows are in the set for dt (planned_set)."""
    return window_set(planned_set(dt))


def planned_names(dt):
    """The windows in the set for dt (planned_set)."""
    return window_set_names(planned_set(dt))


# ── Overrides ────────────────────────────────────────────────────────────────

def overridden(dt):
    """(windows, hvac, named) the overrides covering dt say, each None if none
    does: windows "open" or "closed", and named the windows open, if the last
    override to say anything of the windows names them."""
    windows = hvac = named = None
    for o in CONFIG.overrides:
        if o.covers(dt):
            if o.windows:
                windows, named = o.windows, o.named
            hvac = o.hvac or hvac
    return windows, hvac, named


def door_closed(room, dt):
    """Whether room's door was closed at dt: the last override covering dt
    that says, else [doors]' daily schedule (from its first time up to its
    second, across midnight if that's earlier), else open."""
    state = None
    for o in CONFIG.overrides:
        if room in o.doors and o.covers(dt):
            state = o.doors[room]
    if state is not None:
        return state == "closed"
    if room not in CONFIG.doors:
        return False
    a, b = CONFIG.doors[room]
    t = dt.time()
    return a <= t < b if a < b else t >= a or t < b


def bad_data(dt):
    """Whether an override says the report's readings at dt are wrong."""
    return any(o.data == "bad" and o.covers(dt) for o in CONFIG.overrides)


# ── Parsed rows ──────────────────────────────────────────────────────────────

OUTDOOR_FILL = timedelta(hours=3)  # longest gap in outdoor temperature to interpolate across

# The report's columns that are temperatures but not a sensor's.
NOT_SENSORS = {"Current Temp (F)", "Outdoor Temp (F)", "Cool Set Temp (F)", "Heat Set Temp (F)"}
THERMOSTAT_COLUMN = "Thermostat Temperature (F)"  # the thermostat's own sensor


def room_temps(raw):
    """Each sensor's temperature in a report row, None where it's missing: the
    config's [sensors], each the first of its columns with a reading, or
    without it, every other column in °F, named by the column without " (F)"."""
    if CONFIG.sensors is None:
        return {c[:-4]: num(v) for c, v in raw.items() if c and c.endswith(" (F)") and c not in NOT_SENSORS}
    out = {}
    for room, cols in CONFIG.sensors.items():
        out[room] = next((v for v in (num(raw.get(c)) for c in cols) if v is not None), None)
    return out


def fill_outdoor(rows):
    """Fill gaps in outdoor temperature of up to OUTDOOR_FILL by interpolating
    linearly between the readings either side. ecobee's outdoor temperature
    comes from a weather service, updated about hourly, and sometimes skips an
    hour or two; dropping those rows would break the day they fall in."""
    known = [i for i, r in enumerate(rows) if r["outdoor"] is not None]
    for i, j in zip(known, known[1:]):
        if j - i < 2:
            continue
        a, b = rows[i], rows[j]
        span = b["dt"] - a["dt"]
        if span > OUTDOOR_FILL:
            continue
        for k in range(i + 1, j):
            f = (rows[k]["dt"] - a["dt"]) / span
            rows[k]["outdoor"] = a["outdoor"] + f * (b["outdoor"] - a["outdoor"])


def load_rows(path=None, sources=True):
    """The report's rows parsed for the model, in the report's order: dicts of dt,
    indoor (Current Temp plus DM Offset), dm_offset, rooms (room_temps),
    thermostat_temp (the thermostat's own sensor), outdoor
    (or the [sources] outdoor's), solar, wind (add_weather), heat_sec, cool_sec, fan_sec, humidity, the set temps and
    system columns, window (window_state), window_shares (each window's
    share of the row open, window_shares()'s, or None where nothing says),
    open_windows (their sum: how many windows were open, on average over the
    row, or None), windows_override, hvac_off and overridden. Where an
    override says hvac "off" the runtimes are 0: the thermostat reported them,
    but nothing ran. windows_override is what an override says of the windows
    ("open", "closed" or None), and overridden is whether an override covers
    the row. Rows an override says have bad data are left out. Gaps in outdoor
    temperature up to OUTDOOR_FILL are interpolated (fill_outdoor); rows still
    without indoor or outdoor temperature are left out. Runtimes default to 0
    and humidity to None. With sources False, the [sources] are left out:
    ecobee's outdoor temperature, and no solar or wind. From the windows
    file's first row on, rows it doesn't record, and rows it says were open
    while the HVAC ran (the model has no HVAC with the windows open), are
    counted in a warning."""
    rows = []
    for o in CONFIG.overrides:
        if o.named:
            check_windows(o.named, f"override from {o.start:%Y-%m-%d %H:%M}")
    recorded = load_windows()
    since = min(recorded, default=None)
    unrecorded, ran_open = [], []
    for raw in load_report(path):
        dt = row_time(raw)
        shown = num(raw.get("Current Temp (F)"))
        if dt is None or shown is None or bad_data(dt):
            continue
        # Current Temp is shown with ecobee's DM Offset taken off; adding it
        # back gives the sensors' blend, which always lies within the room
        # sensors' range. A blank offset is none.
        dm_offset = num(raw.get("DM Offset")) or 0.0
        indoor = shown + dm_offset
        system_setting = raw.get("System Setting", "").strip()
        windows, hvac, named = overridden(dt)
        off = hvac == "off"
        entry = recorded.get(dt)
        rec = entry[0] if entry else None
        shares = window_shares(dt, entry, windows, named)
        window = window_state(dt, system_setting, windows, rec)
        if since is not None and dt >= since and windows is None:
            if rec is None:
                unrecorded.append(dt)
            elif rec == "open" and not off and (num(raw.get(CONFIG.heat_col)) or num(raw.get(CONFIG.cool_col))):
                ran_open.append(dt)
        rows.append({
            "dt": dt,
            "indoor": indoor,
            "dm_offset": dm_offset,
            "rooms": room_temps(raw),
            "thermostat_temp": num(raw.get(THERMOSTAT_COLUMN)),
            "outdoor": num(raw.get("Outdoor Temp (F)")),
            "heat_sec": 0.0 if off else num(raw.get(CONFIG.heat_col)) or 0.0,
            "cool_sec": 0.0 if off else num(raw.get(CONFIG.cool_col)) or 0.0,
            "fan_sec": 0.0 if off else num(raw.get(CONFIG.fan_col)) or 0.0,
            "humidity": num(raw.get("Current Humidity (%RH)")),
            "solar": None,
            "wind": None,
            "cool_set": num(raw.get("Cool Set Temp (F)")),
            "heat_set": num(raw.get("Heat Set Temp (F)")),
            "system_setting": system_setting,
            "system_mode": raw.get("System Mode", "").strip(),
            "program_mode": raw.get("Program Mode", "").strip(),
            "window": window,
            "window_shares": shares,
            "open_windows": None if shares is None else sum(shares.values()),
            "windows_override": windows,
            "hvac_off": off,
            "overridden": windows is not None or off,
        })
    if unrecorded:
        print(f"warning: {CONFIG.windows.name} doesn't record {len(unrecorded)} rows from {since:%Y-%m-%d %H:%M} on "
              f"({unrecorded[0]:%Y-%m-%d %H:%M} to {unrecorded[-1]:%Y-%m-%d %H:%M}), so the System Setting says "
              f"there; export the windows file again", file=sys.stderr)
    if ran_open:
        print(f"warning: {CONFIG.windows.name} says the windows were open in {len(ran_open)} rows where the HVAC ran "
              f"({ran_open[0]:%Y-%m-%d %H:%M} to {ran_open[-1]:%Y-%m-%d %H:%M}); the model takes them as open "
              f"with no HVAC", file=sys.stderr)
    fill_outdoor(rows)
    if sources:
        add_weather(rows)
    return [r for r in rows if r["outdoor"] is not None]


def add_weather(rows):
    """With [sources] in the config, the outdoor temperature, solar
    (irradiance, W/m²) and wind (mph) from those weather sources (weather.py)
    in place of ecobee's outdoor temperature and None. A row without the
    outdoor source's temperature has none, and is left out; those that had
    ecobee's are counted in a warning."""
    names = {CONFIG.outdoor_source, CONFIG.solar_source, CONFIG.wind_source} - {None}
    if not names:
        return
    import weather  # it imports this module
    sources = weather.load()
    if names - set(sources):
        sys.exit(f"config.toml [sources]: no weather source {', '.join(sorted(names - set(sources)))} in "
                 f"{CONFIG.weather}; there are {', '.join(sorted(sources)) or 'none'}")
    weather.attach(rows, {n: sources[n] for n in names})
    missing = []
    for r in rows:
        w = r.pop("weather")
        r["ecobee_outdoor"] = r["outdoor"]
        if CONFIG.outdoor_source:
            r["outdoor"] = w[CONFIG.outdoor_source].get("temp")
            if r["outdoor"] is None and r["ecobee_outdoor"] is not None:
                missing.append(r["dt"])
        if CONFIG.solar_source:
            r["solar"] = w[CONFIG.solar_source].get("solar")
        if CONFIG.wind_source:
            r["wind"] = w[CONFIG.wind_source].get("wind")
    if missing:
        print(f"warning: {CONFIG.outdoor_source} has no outdoor temperature for {len(missing)} rows "
              f"({missing[0]:%Y-%m-%d %H:%M} to {missing[-1]:%Y-%m-%d %H:%M}), so they're left out; refresh "
              f"{CONFIG.weather.name}/ (the README's downloads)", file=sys.stderr)
