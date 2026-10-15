#!/usr/bin/env python3
"""
Fit the thermal model to the ecobee downloads and write it to the model file
in config.toml (model.json), which hindsight.py and predict.py read.

Prints the fitted coefficients and what they mean in °F per hour: how fast the
house drifts toward the outdoor temperature with the windows open and closed,
the gains by hour of day (and through the year), the furnace and AC output, and
how strongly the house's thermal mass pulls it back, the outdoor-minus-indoor
range the windows-open data covers, and whether it had enough windows-open
nights (from overrides) to cover those.

The model's form is a choice of terms (thermal.py); validate.horizon compares
them. The default, seasonal+mass, did best on the data it was built on.

Usage:
    python model.py                       # the downloads in config.toml
    python model.py other/                # another directory of downloads
    python model.py --form outdoor+gain
"""
import argparse
import json
import math
from datetime import datetime, time

import numpy as np

import thermal
from common import CONFIG, clock, load_rows, window_set

LABELS = {
    "alpha": "α·(T_out − T_in)",
    "alpha_day": "α_day·(T_out − T_in)",
    "alpha_night": "α_night·(T_out − T_in)",
    "alpha_outdoor": "α_outdoor·(T_out − T_in)·T_out",
    "beta_heat": "β_heat·S_heat",
    "beta_cool": "β_cool·S_cool",
    "gamma_cool": "γ_cool·S_cool·T_out",
    "gain": "gain",
    "beta_humidity": "β_humidity·humidity",
    "k_mass": "k_mass·(T_mass − T_in)",
    "solar_am": "sun_am·irradiance before noon",
    "solar_pm": "sun_pm·irradiance after noon",
    "wind_vent": "wind·speed·(T_out − T_in)",
}
# Days to show the gains on, when they vary through the year.
SEASON_DAYS = [("Jun 21", datetime(2001, 6, 21)), ("Sep 21", datetime(2001, 9, 21)),
               ("Dec 21", datetime(2001, 12, 21)), ("Mar 21", datetime(2001, 3, 21))]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reports", nargs="?", help="Downloads directory or file (default: reports in config.toml)")
    p.add_argument("--form", choices=thermal.FORMS, default=thermal.default_form(),
                   help=f"The model's terms (default: {thermal.default_form()}, from config.toml's [sources])")
    return p.parse_args()


def gain_at(r, hour, day=None):
    """A regime's gain per 5-minute interval in an hour of the day, on a day of
    the year if it varies through the year."""
    g = r.get(f"gain_h{hour:02d}", 0.0)
    if day is not None:
        a = thermal.year_angle(day)
        g += r.get(f"gaincos_h{hour:02d}", 0.0) * math.cos(a) + r.get(f"gainsin_h{hour:02d}", 0.0) * math.sin(a)
    return g


def print_model(model, rows):
    """The fitted coefficients for each regime, and what they mean in °F/hr."""
    form = thermal.FORMS[model["form"]]  # the closed regime's; open has no HVAC or night terms
    gain_terms = set(thermal.HOURS + thermal.COS_HOURS + thermal.SIN_HOURS)
    terms = [t for t in form if t not in gain_terms]
    hourly = any(t in thermal.HOURS for t in form)
    seasonal = any(t in thermal.COS_HOURS for t in form)
    humidity = float(np.median([r["humidity"] for r in rows if r["humidity"] is not None]))
    # Outdoor temperatures to show temperature-dependent terms at: the year's,
    # and while the AC runs (10th, 50th and 90th percentiles).
    year_temps = [round(t) for t in np.percentile([r["outdoor"] for r in rows], [10, 50, 90])]
    cooling = [r["outdoor"] for r in rows if r["cool_sec"] > 0]
    cooling_temps = [round(t) for t in np.percentile(cooling, [10, 50, 90])] if cooling else []

    print(f"\nModel ({model['form']}): ΔT_indoor = "
          + " + ".join([LABELS[t] for t in terms]
                       + (["gain(hour of day, time of year)" if seasonal else "gain(hour of day)"] if hourly else [])))
    print("per 5-minute interval; runtime in seconds.")

    vent = model.get("vent")
    print(f"\n  {'Regime':<8} {'n':>7}  " + " ".join(f"{t:>13}" for t in terms) + f"  {'R²':>6}")
    for key in thermal.REGIMES:
        r = model[key]
        if key == "open" and vent:
            print(f"  {key:<8} {vent['n']:>7}  the closed regime plus vent_window {vent['vent_window']:.4g} × windows open"
                  f" × (T_out − T_in)  {vent['r2']:>6.3f}")
            continue
        if r is None:
            print(f"  {key:<8} (insufficient data)")
            continue
        print(f"  {key:<8} {r['n']:>7}  " + " ".join(f"{r[t]:>13.4g}" if t in r else f"{'-':>13}" for t in terms)
              + f"  {r['r2']:>6.3f}")
    print("  R² is per 5-minute interval, which the thermostat's 0.1°F steps keep low;")
    print("  python -m validate.horizon tests the model over hours.")
    if model.get("open_range"):
        lo, hi = model["open_range"]
        print(f"  The windows-open data covers outdoor − indoor from {lo:+.1f} to {hi:+.1f}°F (5th–95th percentile).")
    seen = len(thermal.open_night_pairs(thermal.intervals(rows)))
    if vent:
        print(f"  Open windows from the windows file only: {vent['n']} intervals ({vent['n'] / 12:.0f} hours), "
              f"{model['open_night'] / 12:.0f} of those hours at night.")
    elif model.get("open_night"):
        print(f"  Windows open at night: {model['open_night']} intervals ({model['open_night'] / 12:.0f} hours), fitted.")
    elif seen:
        print(f"  Windows open at night: {seen} intervals, fewer than {thermal.MIN_OPEN_NIGHT}"
              f" ({thermal.MIN_OPEN_NIGHT // 12} hours), so left out: the model covers open windows by day only.")
    else:
        print("  Windows open at night: none (only overrides say so), so the model covers open windows by day only.")

    print("\nIn °F per hour:")
    for key in thermal.REGIMES:
        r = model[key]
        if r is None:
            continue
        if key == "open" and vent:
            per = vent["vent_window"] * 12
            day, night = window_set("day"), window_set("night")
            print(f"\n  Windows open: as closed (below), plus ventilation of {per:+.4f} per open window "
                  f"per °F of outdoor − indoor")
            print(f"    Day set, {day} windows: {per * day:+.3f} per °F more drift ({per * day * 10:+.1f} at 10°F); "
                  f"night set, {night}: {per * night:+.3f} ({per * night * 10:+.1f} at 10°F)")
            continue
        print(f"\n  Windows {key}:")
        for name, label in (("alpha", ""), ("alpha_day", " by day"), ("alpha_night", " by night")):
            if name not in r:
                continue
            if "alpha_outdoor" in r:
                print(f"    Drift{label}: " + ", ".join(
                    f"{(r[name] + r['alpha_outdoor'] * t) * 12:+.3f} at {t}°F out" for t in year_temps)
                      + " per °F of outdoor − indoor")
            else:
                print(f"    Drift{label}: {r[name] * 12:+.3f} per °F of outdoor − indoor "
                      f"({r[name] * 120:+.1f} at 10°F)")
        if "gain" in r:
            print(f"    Steady gain: {r['gain'] * 12:+.2f}")
        if "gain_night" in r:
            print(f"    Gain by night: {r['gain_night'] * 12:+.2f}")
        hours = [int(t[-2:]) for t in thermal.HOURS if t in r]
        for label, day in (SEASON_DAYS if seasonal else [("", None)]):
            if hours:
                print(f"    Gain by hour{' ' + label if label else ''}: " + ", ".join(
                    f"{clock(time(h))} {gain_at(r, h, day) * 12:+.2f}" for h in hours))
        if "beta_humidity" in r:
            print(f"    Humidity: {r['beta_humidity'] * 12 * humidity:+.2f} at {humidity:.0f}%RH")
        if "solar_am" in r:
            print(f"    Sun: {r['solar_am'] * 12:+.2f} before noon, {r['solar_pm'] * 12:+.2f} after, per kW/m² "
                  f"(clear midday about 0.9)")
        if "wind_vent" in r:
            print(f"    Wind: {r['wind_vent'] * 12:+.4f} per mph per °F of outdoor − indoor "
                  f"({r['wind_vent'] * 1200:+.1f} at 10 mph and 10°F)")
        if "k_mass" in r:
            print(f"    Thermal mass: {r['k_mass'] * 12:+.3f} per °F of mass − indoor ({r['k_mass'] * 120:+.1f} at 10°F); "
                  f"the mass follows the indoor temperature with a {thermal.MASS_TAU}-hour time constant")
        if key == "open":
            continue  # system off: no HVAC terms
        print(f"    Furnace at full run: {r['beta_heat'] * 3600:+.2f}")
        if cooling_temps:
            print("    AC at full run: " + ", ".join(
                f"{(r['beta_cool'] + r['gamma_cool'] * t) * 3600:+.2f} at {t}°F out" for t in cooling_temps))


def main():
    args = parse_args()
    rows = load_rows(args.reports)
    open_share = sum(r["window"] == "open" for r in rows) / len(rows)
    print(f"{len(rows)} rows, {rows[0]['dt']:%Y-%m-%d} to {rows[-1]['dt']:%Y-%m-%d}; "
          f"windows open in {100 * open_share:.0f}% of them.")

    model = thermal.fit(rows, args.form)
    print_model(model, rows)
    with open(CONFIG.model, "w") as f:
        json.dump(model, f, indent=2)
        f.write("\n")
    print(f"\nWrote {CONFIG.model.name}")


if __name__ == "__main__":
    main()
