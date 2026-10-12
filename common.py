"""Shared by the analysis scripts: the house's configuration, the report, and
which rows had the windows open.

The report is every ecobee download in the reports directory, merged in memory
(reports.py).

Settings come from config.toml beside this file (copy config.example.toml), or
the file named by $THERMOSTAT_CONFIG.
"""
import os
import sys
import tomllib
from datetime import date, datetime, time, timedelta
from pathlib import Path

import reports

HERE = Path(__file__).resolve().parent
NO_VALUE = -5002  # ecobee's "no value", in a few columns; treated as missing


# Every setting Config reads: top-level keys, and each table's keys.
KNOWN = {
    "reports": None, "model": None, "weather": None, "day_start": None, "day_end": None, "bedtime": None,
    "off_means_open_at_night_from": None,
    "overrides": {"start", "end", "windows", "hvac"},
    "setpoints": {"day_cool", "day_heat", "night_cool", "night_heat"},
    "columns": {"heat", "cool", "fan"},
    "preferences": {"open_windows_worth", "aligned_within"},
    "comfort": {"bands", "max_indoor", "min_indoor"},
    "sources": {"outdoor", "solar", "wind"},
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
    implies: [start, end), and windows ("open" or "closed") and/or hvac ("off"),
    None where it doesn't say. start and end are dates or local times; a date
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
        self.hvac = t.get("hvac")
        if self.windows not in (None, "open", "closed"):
            raise ValueError(f'an override\'s windows is "open" or "closed": {t}')
        if self.hvac not in (None, "off"):
            raise ValueError(f'an override\'s hvac is "off": {t}')
        if self.windows is None and self.hvac is None:
            raise ValueError(f"an override says nothing (no windows or hvac): {t}")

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
        self.aligned_within = float(prefs.get("aligned_within", 30))
        comfort = c.get("comfort", {})
        h, k = self.day_heat, self.day_cool
        self.bands = sorted(float(b) for b in comfort.get("bands", [h - 4, h - 2, h, k, k + 2, k + 5, k + 8]))
        if not (h in self.bands and k in self.bands):
            raise ValueError(f"comfort.bands {self.bands} must include day_heat ({h:g}) and day_cool ({k:g})")
        self.max_indoor = float(comfort["max_indoor"]) if "max_indoor" in comfort else None
        self.min_indoor = float(comfort["min_indoor"]) if "min_indoor" in comfort else None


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


def window_state(dt, system_setting, override=None):
    """'open' or 'closed'.

    1. An override that says: what it says, at any hour.
    2. Outside the day (config day_start..day_end): closed, unless it's on or
       after off_means_open_at_night_from, when rule 3 applies at night too.
    3. System Setting "off": open. Turning the system off is the signal that
       the windows are open; the ecobee schedule alone doesn't say.
    4. Otherwise closed.
    """
    if override is not None:
        return override
    night_signal = CONFIG.off_means_open_at_night_from is not None and dt.date() >= CONFIG.off_means_open_at_night_from
    if not is_daytime(dt) and not night_signal:
        return "closed"
    if system_setting == "off":
        return "open"
    return "closed"


# ── Overrides ────────────────────────────────────────────────────────────────

def overridden(dt):
    """(windows, hvac) the overrides covering dt say, each None if none does."""
    windows = hvac = None
    for o in CONFIG.overrides:
        if o.covers(dt):
            windows = o.windows or windows
            hvac = o.hvac or hvac
    return windows, hvac


# ── Parsed rows ──────────────────────────────────────────────────────────────

OUTDOOR_FILL = timedelta(hours=3)  # longest gap in outdoor temperature to interpolate across

# The temperature sensors in the report, by the name used here: each one's
# columns, under the names it has had (if renamed in the ecobee app).
ROOMS = {
    "Thermostat": ["Thermostat Temperature (F)"],
    "Bedroom": ["Bedroom (F)"],
    "Office": ["Office (F)", "Study (F)"],
    "Kitchen": ["Kitchen (F)"],
    "Living room": ["Living Room (F)"],
}


def room_temps(raw):
    """Each of ROOMS' temperatures in a report row, None where it's missing."""
    out = {}
    for room, cols in ROOMS.items():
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
    indoor (Current Temp plus DM Offset), dm_offset, rooms (room_temps), outdoor
    (or the [sources] outdoor's), solar, wind (add_weather), heat_sec, cool_sec, fan_sec, humidity, the set temps and
    system columns, window, windows_override, hvac_off and overridden. Where an
    override says hvac "off" the runtimes are 0: the thermostat reported them,
    but nothing ran. windows_override is what an override says of the windows
    ("open", "closed" or None), and overridden is whether an override covers
    the row. Gaps in outdoor
    temperature up to OUTDOOR_FILL are interpolated (fill_outdoor); rows still
    without indoor or outdoor temperature are left out. Runtimes default to 0
    and humidity to None. With sources False, the [sources] are left out:
    ecobee's outdoor temperature, and no solar or wind."""
    rows = []
    for raw in load_report(path):
        dt = row_time(raw)
        shown = num(raw.get("Current Temp (F)"))
        if dt is None or shown is None:
            continue
        # Current Temp is shown with ecobee's DM Offset taken off; adding it
        # back gives the sensors' blend, which always lies within the room
        # sensors' range. A blank offset is none.
        dm_offset = num(raw.get("DM Offset")) or 0.0
        indoor = shown + dm_offset
        system_setting = raw.get("System Setting", "").strip()
        windows, hvac = overridden(dt)
        off = hvac == "off"
        window = window_state(dt, system_setting, windows)
        rows.append({
            "dt": dt,
            "indoor": indoor,
            "dm_offset": dm_offset,
            "rooms": room_temps(raw),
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
            "windows_override": windows,
            "hvac_off": off,
            "overridden": windows is not None or off,
        })
    fill_outdoor(rows)
    if sources:
        add_weather(rows)
    return [r for r in rows if r["outdoor"] is not None]


def add_weather(rows):
    """With [sources] in the config, the outdoor temperature, solar
    (irradiance, W/m²) and wind (mph) from those weather sources (weather.py)
    in place of ecobee's outdoor temperature and None. A row without the
    outdoor source's temperature has none, and is left out."""
    names = {CONFIG.outdoor_source, CONFIG.solar_source, CONFIG.wind_source} - {None}
    if not names:
        return
    import weather  # it imports this module
    sources = weather.load()
    if names - set(sources):
        sys.exit(f"config.toml [sources]: no weather source {', '.join(sorted(names - set(sources)))} in "
                 f"{CONFIG.weather}; there are {', '.join(sorted(sources)) or 'none'}")
    weather.attach(rows, {n: sources[n] for n in names})
    for r in rows:
        w = r.pop("weather")
        r["ecobee_outdoor"] = r["outdoor"]
        if CONFIG.outdoor_source:
            r["outdoor"] = w[CONFIG.outdoor_source].get("temp")
        if CONFIG.solar_source:
            r["solar"] = w[CONFIG.solar_source].get("solar")
        if CONFIG.wind_source:
            r["wind"] = w[CONFIG.wind_source].get("wind")
