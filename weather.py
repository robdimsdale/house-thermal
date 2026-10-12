"""Historical weather from files, for fitting the model to something other than
ecobee's outdoor temperature, and to sun, wind and moisture.

Every file in the weather directory (config.toml's weather, default weather/)
is read; each gives one or more sources, named:

- Open-Meteo JSON, as its APIs return it (the archive's reanalysis, or the
  historical-forecast API's stored forecasts): the file's name without .json,
  or with several models (models=...) each model's name, e.g. ecmwf_ifs.
  Request timeformat=unixtime&timezone=GMT, or local times with the house's
  timezone; °F or °C, and any wind unit, as hourly_units says. Radiation is
  the mean over the hour before its stamp.
- IEM ASOS CSV (mesonet.agron.iastate.edu/request/download.phtml), with
  tz=Etc/UTC: asos-<station>. Observations as they came, hourly and specials.
- CIMIS hourly CSV (cimis.water.ca.gov), with or without the qc columns:
  cimis-<station id>. Hours end at the stamp, in PST all year, and averages
  are over the hour before it.
- Plain CSV with a header of time (unix seconds) and any of the fields below
  (and wind_dir, degrees), each reading at its stamp: the file's name without
  .csv: a home weather station's readings, say.

Each source is a series of readings, in local time as this computer reckons it
(as the report's), of the fields it has:

    temp       air temperature, °F
    dewpoint   dew point, °F
    rh         relative humidity, %
    solar      global horizontal irradiance, W/m²
    cloud      cloud cover, %
    wind       wind speed, mph
    u, v       wind from the west and from the south, mph (for direction)

attach() interpolates them to report rows. Averages over an hour are stamped
at its middle.
"""
import csv
import json
import math
from bisect import bisect_left
from datetime import datetime, timedelta, timezone
from pathlib import Path

from common import CONFIG, num

FIELDS = ("temp", "dewpoint", "rh", "solar", "cloud", "wind", "u", "v")
MAX_GAP = timedelta(hours=3)  # longest gap to interpolate across
HALF_HOUR = timedelta(minutes=30)

MPH = {"mp/h": 1.0, "mph": 1.0, "km/h": 0.621371, "m/s": 2.23694, "kn": 1.15078, "knots": 1.15078}


def local(ts):
    """A unix time as local, naive time, as the report has it."""
    return datetime.fromtimestamp(ts)


def f_from_c(c):
    return None if c is None else c * 9 / 5 + 32


def dewpoint_f(t_f, rh):
    """Dew point (°F) from temperature (°F) and relative humidity (%), Magnus."""
    if t_f is None or rh is None or rh <= 0:
        return None
    t = (t_f - 32) * 5 / 9
    g = math.log(rh / 100) + 17.62 * t / (243.12 + t)
    return f_from_c(243.12 * g / (17.62 - g))


def vapor_pressure_kpa(dewpoint):
    """Vapor pressure (kPa) at a dew point (°F)."""
    if dewpoint is None:
        return None
    d = (dewpoint - 32) * 5 / 9
    return 0.6112 * math.exp(17.62 * d / (243.12 + d))


def wind_uv(speed, direction):
    """Wind speed and the direction it blows from (degrees) as (from the west, from the south)."""
    if speed is None or direction is None:
        return None, None
    a = math.radians(direction)
    return -speed * math.sin(a), -speed * math.cos(a)


def finish(reading):
    """Fill what follows from the rest: dew point from rh, rh from dew point,
    and u, v from speed and direction (popping wind_dir)."""
    r = reading
    if r.get("dewpoint") is None and r.get("temp") is not None and r.get("rh") is not None:
        r["dewpoint"] = dewpoint_f(r["temp"], r["rh"])
    if r.get("rh") is None and r.get("temp") is not None and r.get("dewpoint") is not None:
        r["rh"] = 100 * vapor_pressure_kpa(r["dewpoint"]) / vapor_pressure_kpa(r["temp"])
    d = r.pop("wind_dir", None)
    if r.get("wind") is not None and d is not None:
        r["u"], r["v"] = wind_uv(r["wind"], d)
    return {k: v for k, v in r.items() if v is not None}


# ── Open-Meteo ───────────────────────────────────────────────────────────────

OPEN_METEO = {  # variable: field
    "temperature_2m": "temp", "dew_point_2m": "dewpoint", "relative_humidity_2m": "rh",
    "shortwave_radiation": "solar", "cloud_cover": "cloud",
    "wind_speed_10m": "wind", "wind_direction_10m": "wind_dir",
}
HOURLY_MEAN = {"solar"}  # Open-Meteo fields that are the hour before the stamp


def open_meteo(path, d):
    h, units = d["hourly"], d.get("hourly_units", {})
    offset = d.get("utc_offset_seconds", 0)
    times = []
    for t in h["time"]:
        if isinstance(t, (int, float)):
            times.append(local(t))
        else:
            times.append(local(datetime.fromisoformat(t).replace(tzinfo=timezone(timedelta(seconds=offset)))
                               .timestamp()))
    sources = {}
    for key, values in h.items():
        if key == "time":
            continue
        var = next((v for v in OPEN_METEO if key == v or key.startswith(v + "_")), None)
        if var is None:
            continue
        model = key[len(var) + 1:] or path.stem
        field, unit = OPEN_METEO[var], units.get(key, "")
        conv = (f_from_c if unit == "°C" else (lambda x: x)) if field in ("temp", "dewpoint") else \
            (lambda x, k=MPH.get(unit, 1.0): None if x is None else x * k) if field == "wind" else (lambda x: x)
        shift = -HALF_HOUR if field in HOURLY_MEAN else timedelta()
        series = sources.setdefault(model, {})
        for t, v in zip(times, values):
            if v is not None:
                series.setdefault(t + shift, {})[field] = conv(v)
    return sources


# ── IEM ASOS ─────────────────────────────────────────────────────────────────

SKY = {"CLR": 0, "SKC": 0, "NSC": 0, "NCD": 0, "FEW": 25, "SCT": 50, "BKN": 75, "OVC": 100, "VV": 100}


def asos(path, rows):
    series = {}
    station = None
    for r in rows:
        station = r.get("station") or station
        try:
            t = local(datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).timestamp())
        except (ValueError, KeyError):
            continue
        layers = [SKY[c] for c in (r.get(f"skyc{i}") for i in range(1, 5)) if c in SKY]
        knots = num(r.get("sknt"))
        series.setdefault(t, {}).update({k: v for k, v in {
            "temp": num(r.get("tmpf")), "dewpoint": num(r.get("dwpf")), "rh": num(r.get("relh")),
            "wind": None if knots is None else knots * MPH["kn"], "wind_dir": num(r.get("drct")),
            "cloud": max(layers) if layers else None,
        }.items() if v is not None})
    return {f"asos-{station or path.stem}": series}


# ── CIMIS ────────────────────────────────────────────────────────────────────

PST = timezone(timedelta(hours=-8))


def cimis(path, rows):
    """CIMIS hourly CSV: columns found by the start of their names, units by
    what the header says."""
    series = {}
    station = None
    for r in rows:
        col = lambda prefix: next((k for k in r if k and k.startswith(prefix)), None)  # noqa: E731
        station = (r.get(col("Stn Id") or "") or station or "").strip() or station
        hour = (r.get(col("Hour") or "") or "").strip()
        date = (r.get(col("Date") or "") or "").strip()
        if not hour or not date:
            continue
        try:
            day = datetime.strptime(date, "%m/%d/%Y")
        except ValueError:
            continue
        end = (day + timedelta(hours=int(hour) // 100)).replace(tzinfo=PST)
        t = local(end.timestamp()) - HALF_HOUR  # an hour's average, stamped at its middle
        v = {}
        if (k := col("Air Temp")) is not None:
            v["temp"] = num(r[k]) if "(F)" in k else f_from_c(num(r[k]))
        if (k := col("Dew Point")) is not None:
            v["dewpoint"] = num(r[k]) if "(F)" in k else f_from_c(num(r[k]))
        if (k := col("Rel Hum")) is not None:
            v["rh"] = num(r[k])
        if (k := col("Sol Rad")) is not None and (x := num(r[k])) is not None:
            v["solar"] = x * 697.8 / 60 if "Ly" in k else x  # Langleys per hour → W/m²
        if (k := col("Wind Speed")) is not None and (x := num(r[k])) is not None:
            v["wind"] = x * (1.0 if "MPH" in k.upper() else MPH["m/s"])
        if (k := col("Wind Dir")) is not None:
            v["wind_dir"] = num(r[k])
        series[t] = {k: x for k, x in v.items() if x is not None}
    return {f"cimis-{station or path.stem}": series}


# ── Plain CSV ────────────────────────────────────────────────────────────────

def plain(path, rows):
    series = {}
    for r in rows:
        t = num(r.get("time"))
        if t is None:
            continue
        series[local(t)] = {k: v for k in (*FIELDS, "wind_dir") if (v := num(r.get(k))) is not None}
    return {path.stem: series}


# ── Loading and interpolating ────────────────────────────────────────────────

def read(path):
    """The sources in one file: {name: {local time: {field: value}}}."""
    path = Path(path)
    if path.suffix == ".json":
        d = json.loads(path.read_text())
        return open_meteo(path, d) if "hourly" in d else {}
    lines = path.read_text(errors="replace").splitlines()
    if lines and lines[0].startswith("time,"):
        return plain(path, csv.DictReader(lines))
    head = next((i for i, l in enumerate(lines) if l.startswith("station,valid") or "Hour (PST)" in l), None)
    if head is None:
        return {}
    rows = list(csv.DictReader(lines[head:]))
    return asos(path, rows) if lines[head].startswith("station,valid") else cimis(path, rows)


def load(path=None):
    """Every source in the weather directory (or the file or directory given):
    {name: [(local time, {field: value}), ...] in time order}."""
    path = Path(path or CONFIG.weather)
    files = sorted(path.iterdir()) if path.is_dir() else [path]
    out = {}
    for f in files:
        for name, series in read(f).items():
            out.setdefault(name, {}).update(series)
    return {name: sorted((t, finish(dict(v))) for t, v in s.items()) for name, s in out.items()}


class Series:
    """One source, interpolated linearly in time for each field, across gaps
    up to MAX_GAP."""

    def __init__(self, readings):
        self.fields = {}
        for f in FIELDS:
            pts = [(t, r[f]) for t, r in readings if f in r]
            self.fields[f] = ([t for t, _ in pts], [v for _, v in pts])

    def at(self, field, t):
        times, values = self.fields[field]
        i = bisect_left(times, t)
        if i < len(times) and times[i] == t:
            return values[i]
        if i == 0 or i == len(times) or times[i] - times[i - 1] > MAX_GAP:
            return None
        a, b = times[i - 1], times[i]
        f = (t - a) / (b - a)
        return values[i - 1] + f * (values[i] - values[i - 1])


def attach(rows, sources):
    """Give each row r["weather"][source] = {field: value} for the named
    sources (load()'s), the fields each has at that time."""
    series = {name: Series(readings) for name, readings in sources.items()}
    for r in rows:
        w = r.setdefault("weather", {})
        for name, s in series.items():
            w[name] = {f: v for f in FIELDS if (v := s.at(f, r["dt"])) is not None}
    return rows
