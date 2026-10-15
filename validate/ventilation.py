#!/usr/bin/env python3
"""Compare ways of modelling the open windows, on the days the windows file
records.

Each is the closed regime (thermal.fit's, from the windows-closed rows) plus
ventilation, Σ c·feature·(T_out − T_in), with the c fitted to the recorded
windows-open rows; thermal.fit's vent model is "count". The features come from
which windows were open (the windows file) and where each is (config.toml's
[openings] and [facades]):

  count   windows open
  area    their open area (ft²)
  sqrt    Σ √area: between the two
  floors  windows open below the top floor, and on it, each its own c
  wind    wind speed × area: wind through any opening
  cross   wind speed × the open area facing into the wind in series with
          that facing away (each window's area times how squarely its side
          faces into or away from the wind): air through the house
  stack   low area in series with high × √|T_out − T_in|: warm air out at
          the top, cool in at the bottom (each window's area split by its
          floor's height in [floor_heights], so a mid-floor one is half each)

Areas in series combine as a·b/√(a² + b²): the smaller one limits the flow.
Days are held out one at a time: each variant is fitted on the other recorded
days and simulated from every hour on the hour through the held-out day's
weather and window record, 1, 3 and 6 hours ahead, as validate.horizon does.
Persistence, the closed house with no ventilation, and the windows-open
regime fitted the old way (thermal.fit without the window counts, to every
row the System Setting says was open) are the baselines. The old way is fitted
to every day, the held-out one too, which flatters it a little.

A variant earns a place in thermal.py when it beats count on held-out days,
and its coefficients hold steady from fold to fold and have the sign the
physics says (ventilation can't cool a house that's colder than outdoors).

Usage: python -m validate.ventilation [reports] [--wind SOURCE]
"""
import argparse
import math
from collections import defaultdict

import numpy as np

import thermal
import weather
from common import CONFIG, load_rows, window_names

HORIZONS = (12, 36, 72)  # 5-minute steps: 1, 3 and 6 hours
VARIANTS = {
    "count": ["count"],
    "sqrt": ["sqrt"],
    "area": ["area"],
    "floors": ["down", "up"],
    "count+wind": ["count", "count_wind"],
    "area+wind": ["area", "wind"],
    "area+cross": ["area", "cross"],
    "area+stack": ["area", "stack"],
    "area+wind+cross+stack": ["area", "wind", "cross", "stack"],
}


def series(a, b):
    """Two openings' areas in series."""
    return a * b / math.sqrt(a * a + b * b) if a > 0 and b > 0 else 0.0


def openings(names):
    """{window: (facade bearing, floor 0..1, area)} from config.toml, for
    each window the windows file records."""
    missing = [n for n in names if n not in CONFIG.openings]
    if missing:
        raise SystemExit(f"config.toml [openings] doesn't say where {', '.join(missing)} is")
    out = {}
    for n in names:
        o = CONFIG.openings[n]
        if o["faces"] not in CONFIG.facades:
            raise SystemExit(f"config.toml [openings] {n}: no [facades] {o['faces']}")
        if o["floor"] not in CONFIG.floor_heights:
            raise SystemExit(f"config.toml [openings] {n}: no [floor_heights] {o['floor']}")
        out[n] = (CONFIG.facades[o["faces"]], CONFIG.floor_heights[o["floor"]], float(o["area"]))
    return out


def geometry(shares, u, v, where):
    """A row's features, without the (T_out − T_in) factor: shares is each
    window's share of the row open, u and v the wind from the west and south
    (mph). Scaled to come out near 1."""
    area = sum(shares[n] * a for n, (_, _, a) in where.items())
    speed = math.hypot(u, v) if u is not None and v is not None else 0.0
    into = away = 0.0
    if speed:
        for n, (bearing, _, a) in where.items():
            b = math.radians(bearing)
            c = -(u * math.sin(b) + v * math.cos(b)) / speed  # cos(wind's bearing − the side's)
            into += shares[n] * a * max(c, 0.0)
            away += shares[n] * a * max(-c, 0.0)
    down = sum(shares[n] * a * (1 - f) for n, (_, f, a) in where.items())
    up = sum(shares[n] * a * f for n, (_, f, a) in where.items())
    count = sum(shares.values())
    return {
        "count": count / 10, "area": area / 100,
        "sqrt": sum(shares[n] * math.sqrt(a) for n, (_, _, a) in where.items()) / 30,
        "down": sum(shares[n] for n, (_, f, _) in where.items() if f < 1) / 10,
        "up": sum(shares[n] for n, (_, f, _) in where.items() if f == 1) / 10,
        "count_wind": speed * count / 100, "wind": speed * area / 1000,
        "cross": speed * series(into, away) / 100, "stack": series(down, up) / 10,
    }


def features(names, g, gap):
    return [g[n] * gap * (math.sqrt(abs(gap)) if n == "stack" else 1.0) for n in names]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("reports", nargs="?", help="Downloads directory or file (default: reports in config.toml)")
    p.add_argument("--wind", help="Weather source for wind speed and direction "
                                  "(default: ecowitt-wh90 if there is one, else [sources] wind)")
    args = p.parse_args()

    rows = load_rows(args.reports)
    names = window_names()
    if not names:
        raise SystemExit(f"no windows file ({CONFIG.windows.name}): nothing records which windows were open")
    where = openings(names)
    sources = weather.load()
    wind = args.wind or ("ecowitt-wh90" if "ecowitt-wh90" in sources else CONFIG.wind_source)
    if wind not in sources:
        raise SystemExit(f"no weather source {wind} for wind direction; there are {', '.join(sorted(sources))}")
    weather.attach(rows, {wind: sources[wind]})

    # Each window's share of each recorded row, from the windows file.
    import csv
    from datetime import datetime
    with open(CONFIG.windows, newline="") as f:
        shares = {datetime.fromtimestamp(int(r["time"])): {n: float(r[n] or 0) for n in names}
                  for r in csv.DictReader(f) if r["windows_open"]}

    full = thermal.fit(rows, thermal.default_form())
    if "vent" not in full:
        raise SystemExit(f"fewer than {thermal.VENT_MIN} recorded windows-open intervals: too few to compare")
    closed = full["closed"]
    # The old way: the windows-open regime fitted to every open row, with no counts.
    old = thermal.fit([{**r, "open_windows": None} for r in rows], full["form"])
    mass = thermal.masses(rows)

    rec = [i for i, r in enumerate(rows)
           if r["window"] == "open" and r["open_windows"] is not None and r["dt"] in shares]
    for i in rec:
        w = rows[i].pop("weather")[wind]
        rows[i]["geo"] = geometry(shares[rows[i]["dt"]], w.get("u"), w.get("v"), where)
    recorded = set(rec)
    step = lambda i: i + 1 in recorded and 250 <= (rows[i + 1]["dt"] - rows[i]["dt"]).total_seconds() <= 350  # noqa: E731

    def base(r, t, m):
        return thermal.step(closed, t, r["outdoor"], r["heat_sec"], r["cool_sec"], r["humidity"], r["dt"], m,
                            r.get("solar"), r.get("wind"))

    def fit(terms, idx):
        X, y = [], []
        for i in idx:
            if step(i):
                r = rows[i]
                X.append(features(terms, r["geo"], r["outdoor"] - r["indoor"]))
                y.append(rows[i + 1]["indoor"] - r["indoor"] - base(r, r["indoor"], mass[i]))
        return np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]

    def simulate(i, n, terms=None, c=None):
        t, m = rows[i]["indoor"], mass[i]
        for r in rows[i:i + n]:
            if terms is None and c is None:  # the old way
                d = thermal.step(old["open"], t, r["outdoor"], 0.0, 0.0, r["humidity"], r["dt"], m,
                                 r.get("solar"), r.get("wind"))
            else:
                d = base(r, t, m) + float(np.dot(c, features(terms, r["geo"], r["outdoor"] - t)))
            t, m = t + d, thermal.mass_step(m, t)
        return t

    days = sorted({rows[i]["dt"].date() for i in rec})
    errors, coeffs = defaultdict(list), defaultdict(list)
    for day in days:
        cs = {v: fit(terms, [i for i in rec if rows[i]["dt"].date() != day]) for v, terms in VARIANTS.items()}
        for v, c in cs.items():
            coeffs[v].append(c)
        for i in rec:
            if rows[i]["dt"].date() != day or rows[i]["dt"].minute:
                continue
            for h in HORIZONS:
                if not all(step(j) for j in range(i, i + h)):
                    continue
                actual = rows[i + h]["indoor"]
                errors[("persistence", h)].append(rows[i]["indoor"] - actual)
                errors[("old open regime", h)].append(simulate(i, h) - actual)
                errors[("closed house", h)].append(simulate(i, h, [], np.zeros(0)) - actual)
                for v, terms in VARIANTS.items():
                    errors[(v, h)].append(simulate(i, h, terms, cs[v]) - actual)

    print(f"{len(rec)} recorded windows-open rows over {len(days)} days ({days[0]} to {days[-1]}); "
          f"wind from {wind}. Each day held out in turn.")
    print("\nCoefficients, °F per hour per °F of outdoor − indoor per unit of feature (count: per 10 windows),")
    print("fitted to every recorded day, then to each fold:")
    for v, terms in VARIANTS.items():
        c = fit(terms, rec)
        print(f"  {v:<22} " + ", ".join(f"{t} {x * 12:+.4f}" for t, x in zip(terms, c))
              + "   folds: " + " ".join("[" + ", ".join(f"{x * 12:+.3f}" for x in cc) + "]" for cc in coeffs[v]))
    order = ["persistence", "old open regime", "closed house", *VARIANTS]
    print("\nError in simulated indoor temperature on the held-out day (°F): RMSE, and bias in brackets.")
    print(f"  {'':<22}" + "".join(f"{f'{h * 5 // 60} h ahead (n={len(errors[(order[0], h)])})':>22}" for h in HORIZONS))
    for name in order:
        print(f"  {name:<22}" + "".join(
            f"{np.sqrt(np.mean(np.square(errors[(name, h)]))):>12.2f} ({np.mean(errors[(name, h)]):+.2f})"
            for h in HORIZONS))


if __name__ == "__main__":
    main()
