#!/usr/bin/env python3
"""Validate the thermal model over hours rather than single intervals.

A 5-minute change in indoor temperature is often one or two of the
thermostat's 0.1°F steps, so the per-interval R² that fitting reports says
little about whether the model tracks the house. This tests that instead.

Days are split into folds. For each fold, each form in thermal.FORMS (those
with sun or wind only with weather sources in config.toml) is fitted
on the other days. Then on this fold's days, from every hour on the hour, the
indoor temperature is simulated forward through the real outdoor temperatures,
HVAC runtimes and window states, and compared with the real indoor temperature
1, 3 and 6 hours later. Persistence (indoor stays where it started) is the
baseline to beat. The thermal mass starts where the indoor temperatures before
it put it (thermal.masses); "no history" starts the default form's at the
indoor temperature, as predict.py does.

Starts are split by the window state, and windows-closed starts where the
house gets 3°F (DRIFT) or more beyond a setpoint within the 6 hours are counted
again under "closed, drifting": the hours a model fitted mostly to a house
held at its setpoint is most likely to get wrong.

Usage: python -m validate.horizon [reports] [--folds 5]
"""
import argparse
from collections import defaultdict

import numpy as np

import thermal
from common import load_rows



HORIZONS = (12, 36, 72)  # 5-minute steps: 1, 3 and 6 hours
DRIFT = 3.0  # °F beyond a setpoint
GROUPS = ("open", "closed", "closed, drifting")


def drifting(seg):
    """Whether the windows stay closed and the house gets DRIFT or more beyond
    a setpoint over these rows."""
    return all(r["window"] == "closed" for r in seg) and any(
        (r["cool_set"] is not None and r["indoor"] - r["cool_set"] >= DRIFT)
        or (r["heat_set"] is not None and r["heat_set"] - r["indoor"] >= DRIFT) for r in seg)


def simulate(model, rows, i, steps, mass):
    """Indoor temperature after each of `steps` intervals from row i, driven by
    the rows' outdoor temperature, runtimes, humidity and window state, with
    the thermal mass starting at `mass`."""
    t, m = rows[i]["indoor"], mass
    out = []
    for r in rows[i:i + steps]:
        t, m = (t + thermal.step(thermal.regime(model, r["window"], r.get("open_windows")), t, r["outdoor"], r["heat_sec"], r["cool_sec"], r["humidity"],
                                 r["dt"], m, r.get("solar"), r.get("wind")), thermal.mass_step(m, t))
        out.append(t)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("reports", nargs="?", help="Downloads directory or file (default: reports in config.toml)")
    p.add_argument("--folds", type=int, default=5)
    args = p.parse_args()

    rows = load_rows(args.reports)
    # The forms the rows have the inputs for: with sun and wind only from weather files ([sources]).
    forms = [f for f in thermal.FORMS if all(any(r.get(n) is not None for r in rows) for n in thermal.needs(f))]
    default = thermal.default_form()
    no_history = f"{default}, no history"
    need = set().union(*(thermal.needs(f) for f in forms))
    run = thermal.runs(rows, need_humidity=True, need=need)  # so every form can simulate them
    starts = [i for i, r in enumerate(rows) if r["dt"].minute == 0 and run[i] >= HORIZONS[-1]]
    fold_of = lambda r: r["dt"].date().toordinal() % args.folds
    mass = thermal.masses(rows)

    # errors[name][(regime at start, horizon)] = [simulated − actual, ...]
    errors = defaultdict(lambda: defaultdict(list))
    for k in range(args.folds):
        train = [r for r in rows if fold_of(r) != k]
        models = {form: thermal.fit(train, form) for form in forms}
        for form, m in models.items():
            if m["open"] is None or m["closed"] is None:
                raise SystemExit(f"fold {k}: too little data to fit {form}")
        for i in starts:
            if fold_of(rows[i]) != k:
                continue
            # Open nights the training folds had too few of to fit, or with a vent model,
            # open rows the windows file doesn't count: no model can step them.
            if not all(thermal.can_step(m, r)
                       for m in models.values() for r in rows[i:i + HORIZONS[-1]]):
                continue
            groups = [rows[i]["window"]] + (["closed, drifting"] if drifting(rows[i:i + HORIZONS[-1] + 1]) else [])
            sims = {form: simulate(m, rows, i, HORIZONS[-1], mass[i]) for form, m in models.items()}
            sims[no_history] = simulate(models[default], rows, i, HORIZONS[-1], rows[i]["indoor"])
            for g in groups:
                for h in HORIZONS:
                    errors["persistence"][(g, h)].append(rows[i]["indoor"] - rows[i + h]["indoor"])
                    for name, sim in sims.items():
                        errors[name][(g, h)].append(sim[h - 1] - rows[i + h]["indoor"])

    names = ["persistence", *forms, no_history]
    print(f"{len(starts)} hourly starts over {len({rows[i]['dt'].date() for i in starts})} days, "
          f"{args.folds} folds by day")
    print("Error in simulated indoor temperature (°F), by window state at the start:")
    print("RMSE, and bias (mean simulated − actual) in brackets.")
    for h in HORIZONS:
        print(f"\n  {h * 5 // 60} hour{'s' if h > 12 else ''} ahead")
        print(f"  {'':<26}" + "".join(f"{w + f' (n={len(errors[names[0]][(w, h)])})':>30}" for w in GROUPS))
        for name in names:
            cells = []
            for w in GROUPS:
                e = np.array(errors[name][(w, h)])
                cells.append(f"{np.sqrt(np.mean(e ** 2)):>8.2f} ({np.mean(e):+.2f})" if len(e) else "-")
            print(f"  {name:<26}" + "".join(f"{c:>30}" for c in cells))


if __name__ == "__main__":
    main()
