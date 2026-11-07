#!/usr/bin/env python3
"""
A thermal model of each room, or each floor, coupled through the house
average: exploratory.

Each sensor in the config's [sensors] (the thermostat's own and its remote
sensors; without it, those the latest rows report) gets the default
form's terms (thermal.DEFAULT_FORM) fitted to its own temperature, plus one
more:

    k_house   (T_house − T_room)   heat to or from the rest of the house

where T_house is the average of all the sensors at the start of the interval,
held at 0 or more. Each room's thermal mass follows that room. The equations
are fitted one room at a time by least squares on the observed temperatures,
which is the joint fit too since no coefficient is shared; they are simulated
together, T_house recomputed every step.

floors is the same model with a zone per floor in place of each room: the
average of the floor's sensors, in the config's [floors], with T_house the
average of the floors. Each floor has its own drift, gains, sun, heating and
cooling, so the furnace or the sun can warm one floor more than the other,
and k_house couples them. Without [floors], the whole house is one floor, the
same as one-temp.

reading adds the thermostat's reading (the indoor temperature the HVAC
responds to, as in the main model) to any of these as one more node, with
the same terms, coupled to the others through k_house: the main model, but
pulled toward the floors (or rooms) as they drift apart.

A variant can take the outdoor temperature from another source than ecobee's
(weather.py: the files in the weather directory), and add terms from them:

    solar_am, solar_pm  irradiance, kW/m², before and after noon (sun on east
                        and west windows; the hourly gains already have the
                        average day, so these are sunny days against cloudy)
    wind_vent           wind speed (mph) × (T_out − T_room): wind drives air
                        through open windows, and leaks through closed ones
    latent              AC runtime × (indoor dew point − 55°F): in humid air
                        more of the AC's output goes to drying it (indoor dew
                        point from the thermostat's humidity and its own
                        temperature)

and slow nodes the house exchanges heat with, each a hidden temperature that
follows the outdoors with a time constant of H hours, independent of the
house, so the fit stays least squares:

    envelope=H  k_env (E − T_room) + k_env_sun S
                the walls, roof and attic: E is the outdoor temperature and S
                the irradiance (kW/m², with a solar source), each smoothed with
                time constant H, so a hot or sunny day leaves heat in them
                that reaches the rooms later, e.g. into the evening. Together
                they're a sol-air temperature smoothed by the envelope, with
                the sun's share fitted.
    crawl=H     k_crawl (C − T_room): a crawlspace or the ground under the
                house, C the outdoor temperature smoothed with time constant H

The thermal mass (k_mass, following each room with thermal.MASS_TAU) can be
changed too, its time constants fixed so the fit stays least squares:

    mass_tau=H  the mass follows its room with time constant H hours
    mass_out=H  the mass also follows the outdoors with time constant H, so
                it sits between the rooms and outside, as the walls, roof
                and floors do
    mass_sun=G  with mass_out and a solar source: the mass's outdoor side is
                the outdoor temperature plus G °F per kW/m² of sun (a
                sol-air temperature)

and one-temp is the same model of the house average alone (no k_house).

With the windows open, a variant fits its own windows-open regime to the
rows the window state says were open, or with vent, as model.py does from the
windows file (thermal.fit_vent): the closed regime plus

    vent        n (T_out − T_room)      n the windows open

fitted to the open rows the file records, one coefficient per room or floor.
vent=floor counts only the windows on the room's or floor's floor
(config.toml [openings]; one on none, the staircase's, split evenly across the
floors) and every window for the reading node, so a floor's own windows cool
it most. A vent variant can't simulate through open rows the file doesn't
record: starts that would are left out, for every variant.

With doors, a rooms variant also has

    k_door      (T_house − T_room) × door closed

so its pull toward the house differs while its door is closed (config.toml
[doors], each room's daily closed hours, and [[overrides]]' doors for
stretches that differ; common.door_closed), and the fit says by how much.

Validated like validate.horizon: days split into folds, fitted on the others,
and from every hour on the hour each room simulated 1, 3 and 6 hours ahead
through the real outdoor temperatures, runtimes and window states, against
persistence (every room stays where it started), by window state and
again for starts from 4pm to 8pm (evening, and those with the windows open)
and from bedtime to day_start with the windows open (night, open). With
--recorded, each day the windows file records is held out in turn instead,
fitted on every other day (recorded or not), and only those days are scored:
the windows-open starts that are about open windows, not System Setting days.
Scored on the house average, the rooms, any room named with --room, the
floors, each floor, and the
thermostat's reading (the indoor temperature the HVAC responds to, as in the
main model): a variant's reading is its reading node, or without one, a
linear fit of the reading to the variant's temperatures, on the days it was
fitted to. "model" is the main model (thermal.default_form(), on the config's
[sources]) simulating the reading itself, with its windows-open regime
fitted from window states alone, as the variants' without vent are; "model,
vent" is the same fitted as model.py fits it, from the windows file's counts.
Only rows every variant has all its inputs for are used, so the variants are
compared on the same hours.

A variant is written as words: rooms, floors or one-temp, then any of
outdoor=SOURCE, solar=SOURCE, wind=SOURCE, latent, open=seasonal|hourly|constant
(the windows-open gains), free (k_house may go negative), reading,
envelope=H, crawl=H, mass_tau=H, mass_out=H, mass_sun=G, vent or vent=floor,
and doors (rooms only). By
default, one-temp, rooms and (with [floors]) floors and floors reading, with
the config's [sources]. e.g.

    python rooms.py --variant "rooms" --variant "rooms outdoor=asos-<STATION> solar=open-meteo-archive"
    python rooms.py --recorded --variant "floors reading vent=floor"

Usage: python rooms.py [reports] [--folds 5 | --recorded] [--variant SPEC ...] [--room NAME ...] [--weather DIR]
                      [--no-validate]
"""
import argparse
from collections import defaultdict

import numpy as np
from numpy.linalg import lstsq

import thermal
import weather
from common import CONFIG, door_closed, is_daytime, load_rows, load_window_shares
from validate.horizon import HORIZONS, drifting, simulate

GROUPS = ("open", "closed", "closed, drifting", "evening", "evening, open", "night, open")
EVENING = range(16, 21)  # hours a start counts as evening
VENTS = ("all", "floor")
LATENT_BASE = 55.0  # °F dew point

OPEN_GAINS = {  # the windows-open regime's gain terms, besides drift toward outdoors
    "seasonal": thermal.regime_terms(thermal.DEFAULT_FORM, "open"),
    "hourly": thermal.regime_terms("hourly", "open"),
    "constant": ["alpha_day", "gain"],
}
KINDS = ("rooms", "floors", "one-temp")


def is_night(dt):
    """Whether dt is from bedtime to day_start, when the windows stay as they are."""
    t = dt.time()
    if CONFIG.bedtime > CONFIG.day_start:
        return t >= CONFIG.bedtime or t < CONFIG.day_start
    return CONFIG.bedtime <= t < CONFIG.day_start


def default_variants():
    """one-temp, rooms and, with [floors], floors and floors reading, each with
    the config's [sources]."""
    sources = "".join(f" {k}={v}" for k, v in (("outdoor", CONFIG.outdoor_source), ("solar", CONFIG.solar_source),
                                                ("wind", CONFIG.wind_source)) if v)
    return [k + sources for k in ("one-temp", "rooms", *(("floors", "floors reading") if CONFIG.floors else ()))]


class House:
    """The sensors, by name, and the floors, each the indices of its sensors."""

    def __init__(self, rows):
        if CONFIG.sensors is not None:
            self.names = list(CONFIG.sensors)
        else:  # those the latest row with any reports: sensors renamed since are left out
            last = next((r["rooms"] for r in reversed(rows) if any(t is not None for t in r["rooms"].values())), {})
            self.names = [n for n, t in last.items() if t is not None]
        floors = CONFIG.floors or {"house": self.names}
        missing = set().union(*floors.values()) - set(self.names)
        if missing:
            raise SystemExit(f"config.toml [floors]: no sensor {', '.join(sorted(missing))}; "
                             f"there are {', '.join(self.names)}")
        self.floor_names = list(floors)
        self.floors = [[self.names.index(n) for n in floors[f]] for f in self.floor_names]
        # Each sensor's floor, for a floors variant's rooms; -1 for none
        self.floor_of = [next((k for k, ix in enumerate(self.floors) if i in ix), -1) for i in range(len(self.names))]

    def floor_temps(self, T):
        return np.array([T[ix].mean() for ix in self.floors])


class Variant:
    def __init__(self, spec):
        words = spec.split()
        if not words or words[0] not in KINDS:
            raise SystemExit(f"a variant starts with {', '.join(KINDS)}: {spec!r}")
        self.spec = spec
        self.kind = words[0]
        opts = dict(w.split("=", 1) if "=" in w else (w, True) for w in words[1:])
        unknown = set(opts) - {"outdoor", "solar", "wind", "latent", "open", "free", "reading", "envelope", "crawl",
                               "vent", "doors", "mass_tau", "mass_out", "mass_sun"}
        if unknown:
            raise SystemExit(f"{spec!r}: unknown {', '.join(sorted(unknown))}")
        self.outdoor = opts.get("outdoor", "ecobee")
        self.solar, self.wind = opts.get("solar"), opts.get("wind")
        self.latent = bool(opts.get("latent"))
        self.open = opts.get("open", "seasonal")
        self.nonneg = not opts.get("free")
        self.reading = bool(opts.get("reading"))
        self.envelope = float(opts["envelope"]) if "envelope" in opts else None
        self.crawl = float(opts["crawl"]) if "crawl" in opts else None
        self.vent = "all" if opts.get("vent") is True else opts.get("vent")
        if self.vent not in (None, *VENTS):
            raise SystemExit(f"{spec!r}: vent is vent or vent=floor")
        self.doors = bool(opts.get("doors"))
        self.tau_in = 12 * float(opts.get("mass_tau", thermal.MASS_TAU))  # intervals
        self.tau_out = 12 * float(opts["mass_out"]) if "mass_out" in opts else None
        self.mass_sun = float(opts.get("mass_sun", 0.0))  # °F per kW/m² on the mass's outdoor side
        if self.mass_sun and not (self.tau_out and self.solar):
            raise SystemExit(f"{spec!r}: mass_sun needs mass_out and solar")
        if self.doors and self.kind != "rooms":
            raise SystemExit(f"{spec!r}: doors is for rooms, whose sensors have doors")
        self.extras = ((["solar_am", "solar_pm"] if self.solar else []) + (["wind_vent"] if self.wind else [])
                       + (["env"] + (["env_sun"] if self.solar else []) if self.envelope else [])
                       + (["crawl"] if self.crawl else []))

    def needs(self):
        """(source, field) this variant reads from the weather files."""
        out = set()
        if self.outdoor != "ecobee":
            out.add((self.outdoor, "temp"))
        if self.solar:
            out.add((self.solar, "solar"))
        if self.wind:
            out.add((self.wind, "wind"))
        return out

    def terms(self, regime):
        base = OPEN_GAINS[self.open] if regime == "open" else thermal.regime_terms(thermal.DEFAULT_FORM, regime)
        return (base + self.extras + (["latent"] if self.latent and regime == "closed" else [])
                + (["k_door"] if self.doors else [])
                + (["k_house"] if self.kind != "one-temp" or self.reading else []))

    def T(self, r):
        """The variant's temperatures in row r, the reading last with a reading node."""
        return r[{"rooms": "T", "floors": "F", "one-temp": "T1"}[self.kind] + ("R" if self.reading else "")]

    def names(self, house):
        return ({"rooms": house.names, "floors": house.floor_names, "one-temp": ["House average"]}[self.kind]
                + (["Reading"] if self.reading else []))

    def views(self, T, house):
        """The rooms', the floors' and the house average's temperatures for
        this variant's temperatures T. A floor stands in for each of its rooms
        (the floors' average for a room on none), and one-temp for every room
        and floor."""
        if self.reading:
            T = T[:-1]
        if self.kind == "rooms":
            return T, house.floor_temps(T), T.mean()
        if self.kind == "floors":
            rooms = np.array([T[f] if f >= 0 else T.mean() for f in house.floor_of])
            return rooms, T, rooms.mean()
        return np.full(len(house.names), T[0]), np.full(len(house.floors), T[0]), T[0]

    def closed(self, r):
        """Whether each of the variant's temperatures is behind a closed door
        in row r: a room's, by door_closed; never the reading's."""
        return np.append(r["door_closed"], False) if self.reading else r["door_closed"]

    def vent_n(self, r, house):
        """How many windows ventilate each of the variant's temperatures in
        row r: every open window, or with vent=floor those on its floor (or
        the room's; the floors' average for a room on none), and every one
        for the reading and one-temp."""
        total = r["open_windows"]
        if self.vent == "all" or self.kind == "one-temp":
            n = np.full(len(self.names(house)) - self.reading, total)
        elif self.kind == "floors":
            n = r["win_floor"]
        else:
            n = np.array([r["win_floor"][f] if f >= 0 else r["win_floor"].mean() for f in house.floor_of])
        return np.append(n, total) if self.reading else n

    def lags(self):
        """{key: (input, hours)} for the smoothed inputs the slow nodes need:
        input "outdoor" or "solar"."""
        out = {}
        if self.envelope:
            out[f"{self.outdoor} outdoor {self.envelope:g}h"] = ("outdoor", self.envelope)
            if self.solar:
                out[f"{self.solar} solar {self.envelope:g}h"] = ("solar", self.envelope)
        if self.crawl:
            out[f"{self.outdoor} outdoor {self.crawl:g}h"] = ("outdoor", self.crawl)
        return out

    def slow(self, r):
        """The row's envelope temperature, envelope sun (kW/m²) and crawlspace
        temperature, 0 for those the variant doesn't have."""
        lag = r.get("lag", {})
        return (lag[f"{self.outdoor} outdoor {self.envelope:g}h"] if self.envelope else 0.0,
                lag[f"{self.solar} solar {self.envelope:g}h"] if self.envelope and self.solar else 0.0,
                lag[f"{self.outdoor} outdoor {self.crawl:g}h"] if self.crawl else 0.0)

    def inputs(self, r):
        """The row's outdoor temperature, irradiance (kW/m²) and wind (mph) for this variant."""
        w = r.get("weather", {})
        return (r.get("ecobee_outdoor", r["outdoor"]) if self.outdoor == "ecobee" else w[self.outdoor]["temp"],
                w[self.solar]["solar"] / 1000 if self.solar else 0.0,
                w[self.wind]["wind"] if self.wind else 0.0)


def add_lags(rows, variants):
    """Give each row r["lag"][key] for every variant's lags(): its outdoor
    temperature or irradiance (kW/m²) smoothed with that time constant, through
    the rows in time order. Across a gap in the input the smoothed value moves
    toward the next reading for the gap's length."""
    want = {}
    for v in variants:
        for key, (field, hours) in v.lags().items():
            want[key] = (v, field, hours)
    for r in rows:
        r["lag"] = {}
    for key, (v, field, hours) in want.items():
        e = last = None
        for r in rows:
            try:
                x = v.inputs(r)[0 if field == "outdoor" else 1]
            except KeyError:
                x = None
            if x is not None:
                if e is None:
                    e = x
                else:
                    e += (1 - np.exp(-(r["dt"] - last).total_seconds() / 3600 / hours)) * (x - e)
                last = r["dt"]
            r["lag"][key] = e


def floor_weights(house):
    """{window: [its share of each floor]}: 1 for its own floor in config.toml
    [openings], split evenly across the floors for one on none of them (the
    staircase's "mid"), or not in [openings]."""
    out = {}
    for w, o in CONFIG.openings.items():
        f = o.get("floor")
        out[w] = np.array([1.0 if f == name else 0.0 for name in house.floor_names])
        if not out[w].any():
            out[w][:] = 1 / len(house.floor_names)
    return out


def house_rows(rows, variants, house, shares=None):
    """Rows with every sensor present and every variant's inputs, each with T
    (the sensors' temperatures as an array, in house.names order), F (the
    floors' averages), T1 (the sensors' average, as a one-element array), each
    again with the thermostat's reading (indoor) appended (TR, FR, T1R), house
    (the sensors' average), dew_in (the indoor dew point), win_floor (the
    windows open on each floor, from shares, load_window_shares's; None where
    it doesn't record the row) and door_closed (whether each sensor's door
    was closed, door_closed's)."""
    needs = set().union(*(v.needs() for v in variants))
    weights = floor_weights(house)
    even = np.full(len(house.floors), 1 / len(house.floors))
    out = []
    for r in rows:
        t = [r["rooms"].get(n) for n in house.names]
        if None in t or any(f not in r.get("weather", {}).get(s, {}) for s, f in needs):
            continue
        T = np.array(t)
        own = r["thermostat_temp"] if r["thermostat_temp"] is not None else r["indoor"]
        temps = {"T": T, "F": house.floor_temps(T), "T1": np.array([T.mean()])}
        sh = (shares or {}).get(r["dt"])
        win_floor = sum((x * weights.get(w, even) for w, x in sh.items()), np.zeros(len(house.floors))) if sh else None
        out.append({**r, **temps, **{k + "R": np.append(v, r["indoor"]) for k, v in temps.items()},
                    "house": float(T.mean()), "dew_in": weather.dewpoint_f(own, r["humidity"]),
                    "win_floor": win_floor,
                    "door_closed": np.array([door_closed(n, r["dt"]) for n in house.names])})
    return out


def mass_drive(v, r):
    """The outdoor side's temperature for the mass in row r, with mass_out:
    the outdoor temperature, plus mass_sun × irradiance (a sol-air
    temperature). None where the row lacks it."""
    try:
        o, s, _ = v.inputs(r)
    except KeyError:
        return None
    return None if o is None else o + v.mass_sun * s


def mass_step(v, m, T, drive):
    """The mass after one interval: toward the room (mass_tau), and with
    mass_out toward the outdoor side too."""
    m = m + (T - m) / v.tau_in
    if v.tau_out and drive is not None:
        m = m + (drive - m) / v.tau_out
    return m


def masses(rows, v):
    """Each room's thermal mass at each row, as thermal.masses does for one
    temperature, with mass_out coupled to the outdoors as well."""
    out = []
    for i, r in enumerate(rows):
        if i == 0 or not 250 <= (r["dt"] - rows[i - 1]["dt"]).total_seconds() <= 350:
            m = v.T(r).copy()
        else:
            m = mass_step(v, m, v.T(rows[i - 1]), mass_drive(v, rows[i - 1]))
        out.append(m)
    return out


def columns(terms, v, rs, M):
    """The terms' features for rows rs (interval starts) with masses M, each
    an (n, rooms) array."""
    T = np.array([v.T(r) for r in rs])
    o, s, w = (np.array(x) for x in zip(*(v.inputs(r) for r in rs)))
    o, s, w = o[:, None], s[:, None], w[:, None]
    h = np.array([r["heat_sec"] for r in rs])[:, None]
    c = np.array([r["cool_sec"] for r in rs])[:, None]
    hour = np.array([r["dt"].hour for r in rs])[:, None]
    day = np.array([is_daytime(r["dt"]) for r in rs])[:, None]
    angle = np.array([thermal.year_angle(r["dt"]) for r in rs])[:, None]
    hourly = day if "gain_night" in terms else np.ones_like(day)
    one = np.ones_like(T)
    dew = np.array([r["dew_in"] if r["dew_in"] is not None else LATENT_BASE for r in rs])[:, None]
    env, env_sun, crawl = (np.array(x)[:, None] for x in zip(*(v.slow(r) for r in rs)))
    shut = np.array([v.closed(r) for r in rs]) if "k_door" in terms else None
    out = []
    for t in terms:
        if t == "alpha":
            f = o - T
        elif t == "alpha_day":
            f = (o - T) * day
        elif t == "alpha_night":
            f = (o - T) * ~day
        elif t == "beta_heat":
            f = h * one
        elif t == "beta_cool":
            f = c * one
        elif t == "gamma_cool":
            f = c * o * one
        elif t == "gain":
            f = one
        elif t == "gain_night":
            f = ~day * one
        elif t.startswith(("gain_h", "gaincos_h", "gainsin_h")):
            f = ((hour == int(t[-2:])) & hourly) * one
            if t.startswith("gaincos"):
                f = f * np.cos(angle)
            elif t.startswith("gainsin"):
                f = f * np.sin(angle)
        elif t == "k_mass":
            f = M - T
        elif t == "k_house":
            f = T.mean(axis=1, keepdims=True) - T
        elif t == "k_door":
            f = (T.mean(axis=1, keepdims=True) - T) * shut
        elif t == "solar_am":
            f = s * (hour < 12) * one
        elif t == "solar_pm":
            f = s * (hour >= 12) * one
        elif t == "wind_vent":
            f = w * (o - T)
        elif t == "latent":
            f = c * (dew - LATENT_BASE) * one
        elif t == "env":
            f = env - T
        elif t == "env_sun":
            f = env_sun * one
        elif t == "crawl":
            f = crawl - T
        else:
            raise ValueError(t)
        out.append(f.astype(float))
    return out


def recorded_open(r):
    return r["window"] == "open" and r["open_windows"] is not None and r["win_floor"] is not None


def fit(rows, v, house):
    """{regime: [coefficients per room]}, fitted on consecutive rows. With
    vent, {"closed": ..., "vent": [{"vent", "n", "r2"} per room]} instead, as
    thermal.fit_vent: the open rows the windows file records, each room's
    closed regime plus vent × windows open (vent_n) × (T_out − T_room)."""
    pairs = thermal.intervals(rows)
    mass = {id(r): m for r, m in zip(rows, masses(rows, v))}
    if v.vent:
        model = {"closed": fit_regime([p for p in pairs if p[0]["window"] == "closed"], v.terms("closed"), v, mass)}
        rp = [p for p in pairs if recorded_open(p[0])]
        if len(rp) < thermal.VENT_MIN:
            raise SystemExit(f"{v.spec!r}: {len(rp)} recorded windows-open intervals, fewer than {thermal.VENT_MIN}")
        r0s = [p[0] for p in rp]
        terms = v.terms("closed")
        cols = columns(terms, v, r0s, np.array([mass[id(r)] for r in r0s]))
        T = np.array([v.T(r) for r in r0s])
        o = np.array([v.inputs(r)[0] for r in r0s])[:, None]
        X = np.array([v.vent_n(r, house) for r in r0s]) * (o - T)
        y = np.array([v.T(b) - v.T(a) for a, b in rp])
        model["vent"] = []
        for k, c in enumerate(model["closed"]):
            yk = y[:, k] - sum(f[:, k] * c.get(t, 0.0) for t, f in zip(terms, cols))
            xk = X[:, k]
            vent = float(xk @ yk / (xk @ xk)) if xk @ xk > 0 else 0.0
            ss_tot = np.sum((yk - yk.mean()) ** 2)
            model["vent"].append({"vent": vent, "n": len(yk),
                                  "r2": float(1 - np.sum((yk - vent * xk) ** 2) / ss_tot) if ss_tot > 0 else 0.0})
        return model
    # As thermal.fit: too few open nights are left out.
    night = thermal.open_night_pairs(pairs)
    if len(night) < thermal.MIN_OPEN_NIGHT:
        skip = {id(p[0]) for p in night}
        pairs = [p for p in pairs if id(p[0]) not in skip]
    return {regime: fit_regime([p for p in pairs if p[0]["window"] == regime], v.terms(regime), v, mass)
            for regime in thermal.REGIMES}


def fit_regime(rp, terms, v, mass):
    """[coefficients per room] for the intervals rp."""
    r0s = [p[0] for p in rp]
    cols = columns(terms, v, r0s, np.array([mass[id(r)] for r in r0s]))
    dT = np.array([v.T(b) - v.T(a) for a, b in rp])
    out = []
    for k in range(dT.shape[1]):
        X, y = np.column_stack([f[:, k] for f in cols]), dT[:, k]
        seen = np.any(X != 0, axis=0)
        names = [t for t, s in zip(terms, seen) if s]
        X = X[:, seen]
        c, _, _, _ = lstsq(X, y, rcond=None)
        if v.nonneg and names[-1] == "k_house" and c[-1] < 0:
            # The error is a convex quadratic, so the best with k_house ≥ 0 is at 0.
            c = np.append(lstsq(X[:, :-1], y, rcond=None)[0], 0.0)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - np.sum((y - X @ c) ** 2) / ss_tot if ss_tot > 0 else 0.0
        out.append({**dict(zip(names, map(float, c))), "n": len(y), "r2": float(r2)})
    return out


def readout(rows, v):
    """Coefficients of the thermostat's reading as a linear fit to the
    variant's temperatures: [constant, one per temperature]."""
    X = np.array([np.append(1.0, v.T(r)) for r in rows])
    return lstsq(X, np.array([r["indoor"] for r in rows]), rcond=None)[0]


STATE_TERMS = {"alpha", "alpha_day", "alpha_night", "wind_vent", "k_mass", "k_house", "k_door", "env", "crawl"}  # those depending on T or M


class Compiled:
    """A fitted model ready to simulate over rows: the model is linear in the
    room and mass temperatures, so per row it's

        ΔT = b + a·(T_out − T) − c·T + k_mass·(M − T) + k_house·(mean(T) − T)

    with b (everything else, with k_env·E and k_crawl·C), a (drift, with wind
    and, with vent, ventilation) and c (k_env + k_crawl) worked out for every
    row at once. With vent, an open row the windows file doesn't record can't
    be stepped: its b is NaN."""

    def __init__(self, model, v, rows, house):
        R = len(v.T(rows[0]))
        self.b = np.zeros((len(rows), R))
        self.a = np.zeros((len(rows), R))
        self.k_mass = np.zeros((len(rows), R))
        self.k_house = np.zeros((len(rows), R))
        self.c = np.zeros((len(rows), R))
        env, _, crawl = (np.array(x)[:, None] for x in zip(*(v.slow(r) for r in rows)))
        self.o = np.array([v.inputs(r)[0] for r in rows])[:, None]
        self.v = v
        self.drive = [mass_drive(v, r) for r in rows]
        w = np.array([v.inputs(r)[2] for r in rows])[:, None]
        day = np.array([is_daytime(r["dt"]) for r in rows])[:, None]
        shut = np.array([v.closed(r) for r in rows]) if v.doors else np.zeros((len(rows), R), dtype=bool)
        if v.vent:  # the closed regime, closed or open, with ventilation added where open
            plan = [("closed", [k for k, r in enumerate(rows) if r["window"] == "closed" or recorded_open(r)])]
        else:
            plan = [(regime, [k for k, r in enumerate(rows) if r["window"] == regime]) for regime in model]
        for regime, idx in plan:
            idx = np.array(idx)
            if not len(idx):
                continue
            coeffs = model[regime]
            g = lambda t: np.array([c.get(t, 0.0) for c in coeffs])[None, :]  # noqa: E731
            rs = [rows[k] for k in idx]
            terms = [t for t in v.terms(regime) if t not in STATE_TERMS]
            zero = np.zeros((len(rs), R))
            for t, f in zip(terms, columns(terms, v, rs, zero)):
                self.b[idx] += f * g(t)
            self.a[idx] = g("alpha") + np.where(day[idx], g("alpha_day"), g("alpha_night")) + g("wind_vent") * w[idx]
            self.k_mass[idx] = g("k_mass")
            self.k_house[idx] = g("k_house") + g("k_door") * shut[idx]
            self.b[idx] += g("env") * env[idx] + g("crawl") * crawl[idx]
            self.c[idx] = g("env") + g("crawl")
        if v.vent:
            vent = np.array([c["vent"] for c in model["vent"]])[None, :]
            for k, r in enumerate(rows):
                if recorded_open(r):
                    self.a[k] += vent[0] * v.vent_n(r, house)
                elif r["window"] == "open":
                    self.b[k] = np.nan

    def can_simulate(self, i, steps):
        return not np.isnan(self.b[i:i + steps]).any()

    def simulate(self, i, steps, T, M):
        """Room temperatures after each of `steps` intervals from row i."""
        out = []
        for k in range(i, i + steps):
            T, M = (T + self.b[k] + self.a[k] * (self.o[k] - T) - self.c[k] * T + self.k_mass[k] * (M - T)
                    + self.k_house[k] * (T.mean() - T)), mass_step(self.v, M, T, self.drive[k])
            out.append(T)
        return out


def summary(model, v, house):
    """Each room's (or floor's) main coefficients, per hour."""
    names = v.names(house)
    if "vent" in model:
        print(f"\n  windows open: as closed, plus ventilation per open window ({'those on its floor' if v.vent == 'floor' else 'every one'}),"
              f" per °F of outdoor − room")
        print(f"  {'':<16}{'vent':>8}{'n':>8}{'R²':>7}")
        for name, c in zip(names, model["vent"]):
            print(f"  {name:<16}{c['vent'] * 12:>+8.4f}{c['n']:>8}{c['r2']:>7.3f}")
    for regime in (r for r in thermal.REGIMES if r in model):
        print(f"\n  windows {regime}")
        print(f"  {'':<16}{'drift':>8}{'night':>8}{'house':>8}{'mass':>8}{'AC':>8}{'heat':>8}{'gain':>8}"
              f"{'sun am':>8}{'sun pm':>8}{'wind':>8}{'latent':>8}{'env':>8}{'env sun':>8}{'crawl':>8}{'door':>8}{'R²':>7}")
        for name, c in zip(names, model[regime]):
            g = lambda k: c.get(k, 0.0)  # noqa: E731
            ac = (g("beta_cool") + g("gamma_cool") * 81) * 300 * 12
            gains = [g(h) + g("gain") for h in thermal.HOURS if h in c] or [g("gain")]
            cells = [(g("alpha") + g("alpha_day")) * 12, g("alpha_night") * 12, g("k_house") * 12, g("k_mass") * 12,
                     ac, g("beta_heat") * 300 * 12, sum(gains) / len(gains) * 12,
                     g("solar_am") * 12, g("solar_pm") * 12, g("wind_vent") * 12, g("latent") * 300 * 12,
                     g("env") * 12, g("env_sun") * 12, g("crawl") * 12, g("k_door") * 12]
            print(f"  {name:<16}" + "".join(f"{x:>+8.3f}" if j < 4 or j in (9, 11, 13, 14) else f"{x:>+8.2f}"
                                            for j, x in enumerate(cells)) + f"{c['r2']:>7.3f}")


SUMMARY_KEY = """Per room (or floor), per hour (×12 the 5-minute coefficients): drift, °F per °F of outdoor − room
(by day, and by night); house, per °F of house − room; mass, per °F of mass − room; AC and heat, °F at full
run (AC at 81°F out); gain, the hourly gains' average over the day, °F; sun am and pm, °F per kW/m²; wind,
per mph per °F of outdoor − room; latent, °F at full AC run per °F of indoor dew point above 55°F; env and
crawl, per °F of the envelope's or crawlspace's temperature − room; env sun, °F per kW/m² of smoothed sun;
door, the change in house with the room's door closed ([doors]), per °F of house − room."""

MODEL = "model"
MODEL_VENT = "model, vent"


def measures(house, rooms=()):
    """(title, whether it has a bias, slice) for each part of an error record:
    the house average, the rooms, each of rooms, the floors, each floor, the
    reading."""
    R, F = len(house.names), len(house.floors)
    out = [("House average", True, slice(0, 1)), ("Rooms (root mean square over rooms)", False, slice(1, 1 + R))]
    out += [(f"Room: {n}", True, slice(1 + house.names.index(n), 2 + house.names.index(n))) for n in rooms]
    if F > 1:
        out.append(("Floors (root mean square over floors)", False, slice(1 + R, 1 + R + F)))
        out += [(f"Floor: {name}", True, slice(1 + R + j, 2 + R + j)) for j, name in enumerate(house.floor_names)]
    return out + [("Thermostat's reading", True, slice(1 + R + F, 2 + R + F))]


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    p.add_argument("reports", nargs="?", help="Downloads directory or file (default: reports in config.toml)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--recorded", action="store_true",
                   help="hold out each day the windows file records in turn, and score those days only")
    p.add_argument("--variant", action="append", help="a variant to fit and validate (see above); repeatable")
    p.add_argument("--weather", help="weather directory or file (default: weather in config.toml)")
    p.add_argument("--room", action="append", default=[], help="also score this room on its own; repeatable")
    p.add_argument("--no-validate", action="store_true", help="only fit and summarize")
    args = p.parse_args()
    variants = [Variant(s) for s in (args.variant or default_variants())]

    rows = load_rows(args.reports)
    house = House(rows)
    used = {s for v in variants for s, _ in v.needs()}
    if used:
        sources = weather.load(args.weather)
        if used - set(sources):
            raise SystemExit(f"no weather source {', '.join(sorted(used - set(sources)))}; "
                             f"there are {', '.join(sorted(sources))}")
        weather.attach(rows, {s: sources[s] for s in used})
    add_lags(rows, variants)
    shares = load_window_shares()
    if not shares and (args.recorded or any(v.vent for v in variants)):
        raise SystemExit(f"no windows file ({CONFIG.windows.name}): nothing records which windows were open")
    if set(args.room) - set(house.names):
        raise SystemExit(f"--room: no sensor {', '.join(sorted(set(args.room) - set(house.names)))}; "
                         f"there are {', '.join(house.names)}")
    rows = house_rows(rows, variants, house, shares)
    if not rows:
        raise SystemExit(f"no rows with all {len(house.names)} sensors ({', '.join(house.names)}) and every "
                         f"variant's inputs; name the sensors to use in config.toml [sensors]")
    print(f"{len(rows)} rows with all {len(house.names)} sensors and every variant's inputs, "
          f"{rows[0]['dt']:%Y-%m-%d} to {rows[-1]['dt']:%Y-%m-%d}")
    print("Floors: " + "; ".join(f"{f}: {', '.join(house.names[i] for i in ix)}"
                                 for f, ix in zip(house.floor_names, house.floors)) + "\n")
    print(SUMMARY_KEY)
    for v in variants:
        print(f"\n{v.spec}:")
        summary(fit(rows, v, house), v, house)
    if args.no_validate:
        return

    run = thermal.runs(rows)
    H = HORIZONS[-1]
    if args.recorded:
        days = sorted({r["dt"].date() for r in rows if r["dt"] in shares})
        fold_index = {d: k for k, d in enumerate(days)}
        fold_of = lambda r: fold_index.get(r["dt"].date(), -1)  # noqa: E731
        folds = len(days)
    else:
        fold_of = lambda r: r["dt"].date().toordinal() % args.folds  # noqa: E731
        folds = args.folds
    starts = [i for i, r in enumerate(rows) if r["dt"].minute == 0 and run[i] >= H and fold_of(r) >= 0]
    mass = {v.spec: masses(rows, v) for v in variants}
    # The main model twice: its windows-open regime fitted from window states alone, as the variants'
    # without vent are, and as model.py fits it, from the windows file's counts
    plain = [{**r, "open_windows": None} for r in rows]
    plain_mass = thermal.masses(plain)
    rows_mass = thermal.masses(rows)
    form = thermal.default_form()

    # err[name][(group, horizon)] = list of arrays: the house average's error, each room's, each floor's,
    # then the thermostat's reading's (NaN where the main model doesn't say)
    err = defaultdict(lambda: defaultdict(list))
    R, F = len(house.names), len(house.floors)
    skipped = 0
    for k in range(folds):
        mine = [i for i in starts if fold_of(rows[i]) == k]
        if not mine:
            continue
        train = [r for r in rows if fold_of(r) != k]
        lo, hi = mine[0], mine[-1] + H + 1
        span = rows[lo:hi]
        models = {v.spec: Compiled(fit(train, v, house), v, span, house) for v in variants}
        readouts = {v.spec: readout(train, v) for v in variants if not v.reading}
        mains = {MODEL: (thermal.fit([r for r in plain if fold_of(r) != k], form), plain, plain_mass),
                 MODEL_VENT: (thermal.fit(train, form), rows, rows_mass)}
        for i in mine:
            if not all(m.can_simulate(i - lo, H) for m in models.values()):
                skipped += 1
                continue
            r0 = rows[i]
            groups = ([r0["window"]] + (["closed, drifting"] if drifting(rows[i:i + H + 1]) else [])
                      + (["evening"] + (["evening, open"] if r0["window"] == "open" else [])
                         if r0["dt"].hour in EVENING else [])
                      + (["night, open"] if r0["window"] == "open" and is_night(r0["dt"]) else []))
            sims = {}
            for v in variants:
                path = models[v.spec].simulate(i - lo, H, v.T(r0).copy(), mass[v.spec][i].copy())
                sims[v.spec] = [(*v.views(T, house), T[-1] if v.reading else readouts[v.spec] @ np.append(1.0, T))
                                for T in path]
            sims["persistence"] = [(r0["T"], r0["F"], r0["house"], r0["indoor"])] * H
            for name, (model, mrows, mmass) in mains.items():
                if (name == MODEL_VENT and "vent" not in model) or not all(
                        thermal.can_step(model, r) for r in mrows[i:i + H]):
                    continue
                path = simulate(model, mrows, i, H, mmass[i])
                sims[name] = [(np.full(R, np.nan), np.full(F, np.nan), np.nan, t) for t in path]
            for h in HORIZONS:
                a = rows[i + h]
                for name, sim in sims.items():
                    rooms, floors, avg, reading = sim[h - 1]
                    e = np.concatenate([[avg - a["house"]], rooms - a["T"], floors - a["F"], [reading - a["indoor"]]])
                    for g in groups:
                        err[name][(g, h)].append(e)

    scored = len(starts) - skipped
    print(f"\n{scored} hourly starts, " + (f"each of {folds} days the windows file records held out in turn"
                                         if args.recorded else f"{folds} folds by day")
          + (f"; {skipped} left out, through windows-open rows the windows file doesn't record" if skipped else ""))
    print("Error in simulated temperature (°F), by window state at the start: RMSE, and bias (mean simulated −")
    print("actual) in brackets. For one-temp, its house average stands in for every room and floor; for")
    print("floors, each floor for its rooms. A variant's thermostat reading is its reading node, or a linear fit")
    print("to its temperatures. Night is from bedtime to day_start.")
    print(f"{MODEL} is the main model ({form}) simulating the reading itself, its windows-open regime fitted")
    print(f"from window states alone; {MODEL_VENT} the same with the windows file's counts, as model.py fits it.")
    names = ["persistence", *(v.spec for v in variants), *(n for n in (MODEL, MODEL_VENT) if err[n])]
    width = max(len(n) for n in names) + 2
    for title, bias, part in measures(house, args.room):
        print(f"\n{title}")
        for h in HORIZONS:
            print(f"\n  {h * 5 // 60} hour{'s' if h > 12 else ''} ahead")
            print(f"  {'':<{width}}" + "".join(f"{f'{g} (n={len(err[names[0]][(g, h)])})':>26}" for g in GROUPS))
            for name in names:
                cells = ""
                for g in GROUPS:
                    e = np.array(err[name][(g, h)])
                    e = e[:, part] if len(e) else e
                    if not len(e) or np.isnan(e).all():
                        cells += f"{'-':>26}"
                        continue
                    cell = f"{np.sqrt(np.mean(e ** 2)):.2f}" + (f" ({np.mean(e):+.2f})" if bias else "")
                    short = name in (MODEL, MODEL_VENT) and len(e) != len(err[names[0]][(g, h)])
                    cells += f"{cell:>20}{f'n={len(e)}' if short else '':>6}"
                print(f"  {name:<{width}}" + cells)


if __name__ == "__main__":
    main()
