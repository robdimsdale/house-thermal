#!/usr/bin/env python3
"""
A thermal model of each room, coupled through the house average: exploratory.

Each sensor in common.ROOMS (the rooms' remote sensors and the thermostat's
own) gets the default form's terms (thermal.DEFAULT_FORM) fitted to its own
temperature, plus one more:

    k_house   (T_house − T_room)   heat to or from the rest of the house

where T_house is the average of all the sensors at the start of the interval,
held at 0 or more. Each room's thermal mass follows that room. The equations
are fitted one room at a time by least squares on the observed temperatures,
which is the joint fit too since no coefficient is shared; they are simulated
together, T_house recomputed every step.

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

and one-temp is the same model of the house average alone (no k_house).

Validated like validate.horizon: days split into folds, fitted on the others,
and from every hour on the hour each room simulated 1, 3 and 6 hours ahead
through the real outdoor temperatures, runtimes and window states, against
persistence (every room stays where it started), for the house average and
the rooms. Only rows every variant has all its inputs for are used, so the
variants are compared on the same hours.

A variant is written as words: rooms or one-temp, then any of
outdoor=SOURCE, solar=SOURCE, wind=SOURCE, latent, open=seasonal|hourly|constant
(the windows-open gains) and free (k_house may go negative). e.g.

    python rooms.py --variant "rooms" --variant "rooms outdoor=asos-<STATION> solar=open-meteo-archive"

Usage: python rooms.py [reports] [--folds 5] [--variant SPEC ...] [--weather DIR] [--no-validate]
"""
import argparse
from collections import defaultdict

import numpy as np
from numpy.linalg import lstsq

import thermal
import weather
from common import ROOMS, is_daytime, load_rows
from validate.horizon import HORIZONS, drifting

NAMES = list(ROOMS)
GROUPS = ("open", "closed", "closed, drifting")
LATENT_BASE = 55.0  # °F dew point
TAU = 12 * thermal.MASS_TAU

OPEN_GAINS = {  # the windows-open regime's gain terms, besides drift toward outdoors
    "seasonal": thermal.regime_terms(thermal.DEFAULT_FORM, "open"),
    "hourly": thermal.regime_terms("hourly", "open"),
    "constant": ["alpha_day", "gain"],
}
DEFAULT_VARIANTS = ["one-temp", "rooms"]


class Variant:
    def __init__(self, spec):
        words = spec.split()
        if not words or words[0] not in ("rooms", "one-temp"):
            raise SystemExit(f"a variant starts with rooms or one-temp: {spec!r}")
        self.spec = spec
        self.rooms = words[0] == "rooms"
        opts = dict(w.split("=", 1) if "=" in w else (w, True) for w in words[1:])
        unknown = set(opts) - {"outdoor", "solar", "wind", "latent", "open", "free"}
        if unknown:
            raise SystemExit(f"{spec!r}: unknown {', '.join(sorted(unknown))}")
        self.outdoor = opts.get("outdoor", "ecobee")
        self.solar, self.wind = opts.get("solar"), opts.get("wind")
        self.latent = bool(opts.get("latent"))
        self.open = opts.get("open", "seasonal")
        self.nonneg = not opts.get("free")
        self.extras = (["solar_am", "solar_pm"] if self.solar else []) + (["wind_vent"] if self.wind else [])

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
                + (["k_house"] if self.rooms else []))

    def T(self, r):
        return r["T"] if self.rooms else r["T1"]

    def inputs(self, r):
        """The row's outdoor temperature, irradiance (kW/m²) and wind (mph) for this variant."""
        w = r.get("weather", {})
        return (r.get("ecobee_outdoor", r["outdoor"]) if self.outdoor == "ecobee" else w[self.outdoor]["temp"],
                w[self.solar]["solar"] / 1000 if self.solar else 0.0,
                w[self.wind]["wind"] if self.wind else 0.0)


def house_rows(rows, variants):
    """Rows with every sensor present and every variant's inputs, each with T
    (the sensors' temperatures as an array, in NAMES order), T1 (their
    average, as a one-element array), indoor set to that average, and dew_in
    (the indoor dew point)."""
    needs = set().union(*(v.needs() for v in variants))
    out = []
    for r in rows:
        t = [r["rooms"][n] for n in NAMES]
        if None in t or any(f not in r.get("weather", {}).get(s, {}) for s, f in needs):
            continue
        T = np.array(t)
        out.append({**r, "T": T, "T1": np.array([T.mean()]), "indoor": float(T.mean()),
                    "dew_in": weather.dewpoint_f(r["rooms"]["Thermostat"], r["humidity"])})
    return out


def masses(rows, v):
    """Each room's thermal mass at each row, as thermal.masses does for one
    temperature."""
    out = []
    for i, r in enumerate(rows):
        if i == 0 or not 250 <= (r["dt"] - rows[i - 1]["dt"]).total_seconds() <= 350:
            m = v.T(r).copy()
        else:
            m = m + (v.T(rows[i - 1]) - m) / TAU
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
        elif t == "solar_am":
            f = s * (hour < 12) * one
        elif t == "solar_pm":
            f = s * (hour >= 12) * one
        elif t == "wind_vent":
            f = w * (o - T)
        elif t == "latent":
            f = c * (dew - LATENT_BASE) * one
        else:
            raise ValueError(t)
        out.append(f.astype(float))
    return out


def fit(rows, v):
    """{regime: [coefficients per room]}, fitted on consecutive rows."""
    pairs = thermal.intervals(rows)
    # As thermal.fit: too few open nights are left out.
    night = thermal.open_night_pairs(pairs)
    if len(night) < thermal.MIN_OPEN_NIGHT:
        skip = {id(p[0]) for p in night}
        pairs = [p for p in pairs if id(p[0]) not in skip]
    mass = {id(r): m for r, m in zip(rows, masses(rows, v))}
    model = {}
    for regime in thermal.REGIMES:
        terms = v.terms(regime)
        rp = [p for p in pairs if p[0]["window"] == regime]
        r0s = [p[0] for p in rp]
        cols = columns(terms, v, r0s, np.array([mass[id(r)] for r in r0s]))
        dT = np.array([v.T(b) - v.T(a) for a, b in rp])
        model[regime] = []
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
            model[regime].append({**dict(zip(names, map(float, c))), "n": len(y), "r2": float(r2)})
    return model


STATE_TERMS = {"alpha", "alpha_day", "alpha_night", "wind_vent", "k_mass", "k_house"}  # those depending on T or M


class Compiled:
    """A fitted model ready to simulate over rows: the model is linear in the
    room and mass temperatures, so per row it's

        ΔT = b + a·(T_out − T) + k_mass·(M − T) + k_house·(mean(T) − T)

    with b (everything else) and a (drift, with wind) worked out for every row
    at once."""

    def __init__(self, model, v, rows):
        R = len(v.T(rows[0]))
        self.b = np.zeros((len(rows), R))
        self.a = np.zeros((len(rows), R))
        self.k_mass = np.zeros((len(rows), R))
        self.k_house = np.zeros((len(rows), R))
        self.o = np.array([v.inputs(r)[0] for r in rows])[:, None]
        w = np.array([v.inputs(r)[2] for r in rows])[:, None]
        day = np.array([is_daytime(r["dt"]) for r in rows])[:, None]
        for regime, coeffs in model.items():
            idx = np.array([k for k, r in enumerate(rows) if r["window"] == regime])
            if not len(idx):
                continue
            g = lambda t: np.array([c.get(t, 0.0) for c in coeffs])[None, :]  # noqa: E731
            rs = [rows[k] for k in idx]
            terms = [t for t in v.terms(regime) if t not in STATE_TERMS]
            zero = np.zeros((len(rs), R))
            for t, f in zip(terms, columns(terms, v, rs, zero)):
                self.b[idx] += f * g(t)
            self.a[idx] = g("alpha") + np.where(day[idx], g("alpha_day"), g("alpha_night")) + g("wind_vent") * w[idx]
            self.k_mass[idx] = g("k_mass")
            self.k_house[idx] = g("k_house")

    def simulate(self, i, steps, T, M):
        """Room temperatures after each of `steps` intervals from row i."""
        out = []
        for k in range(i, i + steps):
            T, M = (T + self.b[k] + self.a[k] * (self.o[k] - T) + self.k_mass[k] * (M - T)
                    + self.k_house[k] * (T.mean() - T)), M + (T - M) / TAU
            out.append(T)
        return out


def summary(model, v):
    """Each room's main coefficients, per hour."""
    names = NAMES if v.rooms else ["House average"]
    for regime in thermal.REGIMES:
        print(f"\n  windows {regime}")
        print(f"  {'':<16}{'drift':>8}{'night':>8}{'house':>8}{'mass':>8}{'AC':>8}{'heat':>8}{'gain':>8}"
              f"{'sun am':>8}{'sun pm':>8}{'wind':>8}{'latent':>8}{'R²':>7}")
        for name, c in zip(names, model[regime]):
            g = lambda k: c.get(k, 0.0)  # noqa: E731
            ac = (g("beta_cool") + g("gamma_cool") * 81) * 300 * 12
            gains = [g(h) + g("gain") for h in thermal.HOURS if h in c] or [g("gain")]
            cells = [(g("alpha") + g("alpha_day")) * 12, g("alpha_night") * 12, g("k_house") * 12, g("k_mass") * 12,
                     ac, g("beta_heat") * 300 * 12, sum(gains) / len(gains) * 12,
                     g("solar_am") * 12, g("solar_pm") * 12, g("wind_vent") * 12, g("latent") * 300 * 12]
            print(f"  {name:<16}" + "".join(f"{x:>+8.3f}" if j < 4 or j == 9 else f"{x:>+8.2f}"
                                            for j, x in enumerate(cells)) + f"{c['r2']:>7.3f}")


SUMMARY_KEY = """Per room, per hour (×12 the 5-minute coefficients): drift, °F per °F of outdoor − room (by day,
and by night); house, per °F of house − room; mass, per °F of mass − room; AC and heat, °F at full run
(AC at 81°F out); gain, the hourly gains' average over the day, °F; sun am and pm, °F per kW/m²; wind,
per mph per °F of outdoor − room; latent, °F at full AC run per °F of indoor dew point above 55°F."""


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    p.add_argument("reports", nargs="?", help="Downloads directory or file (default: reports in config.toml)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--variant", action="append", help="a variant to fit and validate (see above); repeatable")
    p.add_argument("--weather", help="weather directory or file (default: weather in config.toml)")
    p.add_argument("--no-validate", action="store_true", help="only fit and summarize")
    args = p.parse_args()
    variants = [Variant(s) for s in (args.variant or DEFAULT_VARIANTS)]

    rows = load_rows(args.reports)
    used = {s for v in variants for s, _ in v.needs()}
    if used:
        sources = weather.load(args.weather)
        if used - set(sources):
            raise SystemExit(f"no weather source {', '.join(sorted(used - set(sources)))}; "
                             f"there are {', '.join(sorted(sources))}")
        weather.attach(rows, {s: sources[s] for s in used})
    rows = house_rows(rows, variants)
    print(f"{len(rows)} rows with all {len(NAMES)} sensors and every variant's inputs, "
          f"{rows[0]['dt']:%Y-%m-%d} to {rows[-1]['dt']:%Y-%m-%d}\n")
    print(SUMMARY_KEY)
    for v in variants:
        print(f"\n{v.spec}:")
        summary(fit(rows, v), v)
    if args.no_validate:
        return

    run = thermal.runs(rows)
    H = HORIZONS[-1]
    starts = [i for i, r in enumerate(rows) if r["dt"].minute == 0 and run[i] >= H]
    fold_of = lambda r: r["dt"].date().toordinal() % args.folds  # noqa: E731
    mass = {v.spec: masses(rows, v) for v in variants}

    # err[variant][(group, horizon)] = list of arrays: per-room errors, house-average error last
    err = defaultdict(lambda: defaultdict(list))
    for k in range(args.folds):
        train = [r for r in rows if fold_of(r) != k]
        models = {v.spec: Compiled(fit(train, v), v, rows) for v in variants}
        for i in starts:
            if fold_of(rows[i]) != k:
                continue
            groups = [rows[i]["window"]] + (["closed, drifting"] if drifting(rows[i:i + H + 1]) else [])
            sims = {v.spec: models[v.spec].simulate(i, H, v.T(rows[i]).copy(), mass[v.spec][i].copy())
                    for v in variants}
            sims["persistence"] = [rows[i]["T"]] * H
            for h in HORIZONS:
                actual = rows[i + h]["T"]
                for name, sim in sims.items():
                    T = sim[h - 1]
                    e = np.append(T - actual, T.mean() - actual.mean())  # one-temp's T broadcasts to every room
                    for g in groups:
                        err[name][(g, h)].append(e)

    print(f"\n{len(starts)} hourly starts, {args.folds} folds by day")
    print("Error in simulated temperature (°F), by window state at the start: the house average's RMSE and")
    print("bias (mean simulated − actual) in brackets, and the rooms' RMSE (root mean square over rooms;")
    print("for one-temp, its house average standing in for every room).")
    names = ["persistence", *(v.spec for v in variants)]
    width = max(len(n) for n in names) + 2
    for h in HORIZONS:
        print(f"\n  {h * 5 // 60} hour{'s' if h > 12 else ''} ahead")
        print(f"  {'':<{width}}" + "".join(f"{f'{g} (n={len(err[names[0]][(g, h)])})':>28}" for g in GROUPS))
        print(f"  {'':<{width}}" + "".join(f"{'house':>18}{'rooms':>10}" for _ in GROUPS))
        for name in names:
            cells = ""
            for g in GROUPS:
                e = np.array(err[name][(g, h)])
                cells += f"{np.sqrt(np.mean(e[:, -1] ** 2)):>10.2f} ({np.mean(e[:, -1]):+.2f})"
                cells += f"{np.sqrt(np.mean(e[:, :-1] ** 2)):>10.2f}"
            print(f"  {name:<{width}}" + cells)


if __name__ == "__main__":
    main()
