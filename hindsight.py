#!/usr/bin/env python3
"""
When should the windows have been open? Each past day, replayed with the model.

For each day in the report, from day_start to the next day_start, it shows
HVAC runtime three ways:

  Actual        what the thermostat ran that day.
  Model: yours  the fitted model (model.json, which model.py writes) replaying
                the day with its real outdoor temperatures and your real
                window times.
  Model: best   the same, with the best window times the model finds: a
                stretch by day and one in the evening (plans.py), or kept
                shut, for the least HVAC runtime.

Saving is Model: yours minus Model: best. Comparing two runs of the same model
keeps the model's own error out of it; Actual against Model: yours shows how
big that error is.

The thermostat holds the setpoints while the windows are closed. The best
plan follows plans.py's rules: one open stretch by day and one in the evening,
no opening or closing between bedtime and day_start, open only while that
wouldn't take the house out of the setpoints (the night's from day_end), and among plans within
open_windows_worth HVAC minutes of the cheapest, the windows open longest.
Your timing says how your windows differed from it, where by more than
aligned_within minutes (30 by default). The comfort column says how warm (or cool) the house got while the
system was off, if it left the comfort range: the real indoor temperature,
and in brackets what the model expected at the same times with your windows.
The best plan keeps the model's house in range, so a day you let it get
warmer can cost less than the best plan, a negative saving; and where the real
house got much warmer than the model expected, the model missed that day. The indoor temperature is ecobee's blend of sensors
(Current Temp plus DM Offset), which follows occupied rooms, so it can run
well above most of the house.

Days missing rows are left out, and so are days an override covers (overrides
in config.toml) unless it says only that the windows were open: the replay
assumes the HVAC holds the setpoints whenever the windows are closed. Windows
open at night are replayed if the model has windows-open nights to go on
(thermal.covers), and the day is left out if not. Your timing compares
your windows with the best plan's stretches: your first stretch with its first,
and the rest of yours with its second ("later: opened late").

Usage:
    python hindsight.py [reports] [--since YYYY-MM-DD]
"""
import argparse
import json
from collections import Counter
from datetime import date

import numpy as np

import plans
import thermal
from common import CONFIG, clock, is_daytime, load_rows

DAY = 288  # 5-minute steps, day_start to the next day_start
SLACK = round(CONFIG.aligned_within / 5)  # 5-minute steps: opening or closing this close to the best plan is on time
ALIGNED = "aligned"


def days_text(n):
    return f"{n} day" if n == 1 else f"{n} days"


def comfort(day_rows, trace):
    """Whether the house left the comfort range while the system was off: the
    real indoor readings, and the model's replay of the same times with your
    windows (trace), e.g. 'reached 78.1°F (model 72.9°F)'. 'in range' when
    neither did; '' if the system was never off."""
    off = [k for k, r in enumerate(day_rows) if r["system_setting"] == "off"]
    if not off:
        return ""
    actual = [day_rows[k]["indoor"] for k in off]
    model = [trace[k][0] for k in off]
    if max(actual) > CONFIG.day_cool or max(model) > CONFIG.day_cool:
        return f"reached {max(actual):.1f}°F (model {max(model):.1f}°F)"
    if min(actual) < CONFIG.day_heat or min(model) < CONFIG.day_heat:
        return f"fell to {min(actual):.1f}°F (model {min(model):.1f}°F)"
    return "in range"


def runs(flags):
    """The runs of set flags, as [(first, after last)]."""
    out = []
    for k, f in enumerate([*flags, False]):
        if f and (not out or out[-1][1] is not None):
            out.append([k, None])
        elif not f and out and out[-1][1] is None:
            out[-1][1] = k
    return [tuple(r) for r in out]


def timing(you_open, plan, closed_early):
    """How your windows differed from the best plan's stretches: opened or
    closed early or late, each only if by more than aligned_within minutes;
    '' if you didn't open them. With two stretches in the best plan and two or
    more of yours, your first goes with its first and the rest of yours with
    its second ("later: ..."); otherwise all of yours with the stretch they
    overlap most."""
    yours = runs(you_open)
    best = [(s[0], plans.closes_at(plan, closed_early, i)) for i, s in enumerate(plan) if s is not None]
    if not best:
        return "opened; best kept them closed" if yours else ALIGNED
    if not yours:
        return ""  # you didn't open them: the windows columns already show it
    span = (yours[0][0], yours[-1][1])
    if len(best) == 2 and len(yours) >= 2:
        later = compare((yours[1][0], yours[-1][1]), best[1])
        out = compare(yours[0], best[0]) + [f"later: {v}" for v in later]
        return ", ".join(out) or ALIGNED
    if len(best) == 2:
        overlap = lambda b: min(span[1], b[1]) - max(span[0], b[0])  # noqa: E731
        return ", ".join([*compare(span, max(best, key=overlap)), "best opens twice"])
    return ", ".join(compare(span, best[0])) or ALIGNED


def compare(yours, best):
    """Opened or closed early or late, comparing (open, close) steps."""
    first, last = yours
    a, c = best
    out = []
    if first - a > SLACK:
        out.append("opened late")
    elif a - first > SLACK:
        out.append("opened early")
    if last - c > SLACK:
        out.append("closed late")
    elif c - last > SLACK:
        out.append("closed early")
    return out


def replayable(model, r):
    """Whether a row can be replayed: no override, or one that says only that
    the windows were open, at an hour the model covers them open."""
    if not r["overridden"]:
        return True
    return (r["windows_override"] == "open" and not r["hvac_off"]
            and thermal.covers(model, "open", r["dt"]))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("reports", nargs="?", help="Downloads directory or file (default: reports in config.toml)")
    p.add_argument("--since", type=date.fromisoformat, help="First day to replay")
    args = p.parse_args()

    try:
        with open(CONFIG.model) as f:
            model = json.load(f)
    except FileNotFoundError:
        raise SystemExit(f"{CONFIG.model} not found: run model.py first")

    rows = load_rows(args.reports)
    run = thermal.runs(rows)
    mass = thermal.masses(rows)
    humidity = float(np.median([r["humidity"] for r in rows if r["humidity"] is not None]))
    days = [i for i, r in enumerate(rows)
            if r["dt"].time() == CONFIG.day_start and run[i] >= DAY
            and (args.since is None or r["dt"].date() >= args.since)
            and all(replayable(model, r2) for r2 in rows[i:i + DAY])]
    if not days:
        raise SystemExit("no complete days to replay")

    print(f"Each day runs 24 hours from {clock(CONFIG.day_start)}, so it includes the night after; comfort range "
          f"{CONFIG.day_heat:.0f}–{CONFIG.day_cool:.0f}°F; model {model['form']}.")
    print("HVAC minutes: Actual is what the thermostat ran; Model: yours and Model: best replay the day")
    print("with your window times and with the best ones; Saving is the difference between those two.")
    print(f"Best windows: plans within {CONFIG.open_windows_worth:.0f} HVAC minutes of the cheapest count as "
          f"equal (open_windows_worth), and the one open longest wins. Your timing is aligned within "
          f"{CONFIG.aligned_within:.0f} minutes (aligned_within).")
    print(f"\n  {'':<10}  {'':>9}  {'HVAC minutes':-^41}")
    print(f"  {'Day':<10}  {'Outdoor':>9}  {'Actual':>6}  {'Model: yours':>12}  {'Model: best':>11}  {'Saving':>6}  "
          f"{'Your windows':<26}  {'Best windows':<26}  {'Your timing':<40}  Comfort while the system was off: actual (model)")
    totals = Counter()
    near = 0
    verdicts = Counter()
    out_of_range = 0
    for i0 in days:
        day_rows = rows[i0:i0 + DAY]
        t0 = rows[i0]["dt"]
        actual = sum(r["heat_sec"] + r["cool_sec"] for r in day_rows)
        you_open = [r["window"] == "open" for r in day_rows]
        trace = []
        yours, *_ = plans.simulate(model, day_rows, day_rows[0]["indoor"], lambda k: 0 if you_open[k] else None,
                                  humidity, rules=False, trace=trace, mass=mass[i0])
        results = plans.search(model, day_rows, day_rows[0]["indoor"], humidity, mass=mass[i0])
        best_plan = plans.best(results)
        best, closed_early, *_ = results[best_plan]
        verdict = timing(you_open, best_plan, closed_early)
        verdicts.update(verdict.split(", ") if verdict else ["didn't open"])
        comfort_text = comfort(day_rows, trace)
        out_of_range += comfort_text.startswith(("reached", "fell"))

        totals.update(actual=actual, yours=yours, best=best)
        near += yours - best <= 10 * 60
        outdoor = [r["outdoor"] for r in day_rows if is_daytime(r["dt"])]
        print(f"  {t0.date()!s:<10}  {min(outdoor):>3.0f}–{max(outdoor):>3.0f}°F  "
              f"{actual / 60:>6.0f}  {yours / 60:>12.0f}  {best / 60:>11.0f}  {(yours - best) / 60:>6.0f}  "
              f"{plans.spans(you_open, t0):<26}  {plans.describe(day_rows, best_plan, closed_early):<26}  "
              f"{verdict:<40}  {comfort_text}".rstrip())

    n = len(days)
    per_day = lambda k: totals[k] / 60 / n
    print(f"\nSummary of {days_text(n)}")
    saving = per_day("yours") - per_day("best")
    print("  HVAC minutes per day, on average:")
    print(f"    Actual: what the thermostat ran        {per_day('actual'):>5.0f}")
    print(f"    Model: yours, with your windows        {per_day('yours'):>5.0f}")
    print(f"    Model: best, with the best windows     {per_day('best'):>5.0f}")
    print(f"    Saving: Model: yours − Model: best     {saving:>5.0f}"
          + (f"   (negative: the best plan keeps the house in the comfort range, which you didn't always,"
             f" and spends up to {CONFIG.open_windows_worth:.0f} minutes for longer open windows)"
             if saving < 0 else ""))
    print(f"  Your behavior was within 10 HVAC minutes of the predicted optimum on {days_text(near)} "
          f"({100 * near / n:.0f}% of the time)")
    print("  Your timing:")
    for v, c in sorted(verdicts.items(), key=lambda vc: (vc[0] != ALIGNED, -vc[1])):
        print(f"    {v:<28} {days_text(c):>9} ({100 * c / n:.0f}%)")
    if sum(verdicts.values()) > n:
        print("  (A day can be both opened and closed early or late, so these add up to more than the days.)")
    print(f"  House outside {CONFIG.day_heat:.0f}–{CONFIG.day_cool:.0f}°F with the system off, actual or model: "
          f"{days_text(out_of_range)} ({100 * out_of_range / n:.0f}%)")

if __name__ == "__main__":
    main()
