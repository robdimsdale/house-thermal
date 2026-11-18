#!/usr/bin/env python3
"""
When to open and close the windows today, from a forecast.

Reads an hourly forecast from Open-Meteo (open-meteo.com: free, no API key),
saved to a file as the API returns it, e.g.

    curl "https://api.open-meteo.com/v1/forecast?latitude=..&longitude=..&hourly=temperature_2m,shortwave_radiation,wind_speed_10m&temperature_unit=fahrenheit&timezone=auto&forecast_days=2" > forecast.json

It uses hourly.time and hourly.temperature_2m, interpolated to 5-minute steps,
and for a model with sun or wind terms ([sources] in config.toml),
shortwave_radiation and wind_speed_10m.
Temperatures may be °C or °F (hourly_units says which); times may be ISO or
unix seconds. With the house's timezone in the request (timezone=auto) they are
taken in that zone; without (GMT, the default) they are converted to this
computer's local time. A response for several models (models=...) has
temperature_2m_<model> instead: pick one with --model.

The house now comes from the command line: the indoor temperature, and whether
the windows are open. The indoor temperature is the measured one, not what the
thermostat shows: in an ecobee download, Current Temp plus DM Offset. The
display is close enough if that's all there is.

The house's thermal mass (thermal.py) isn't measured. With only --indoor it
starts at the indoor temperature, as if the house had been there for hours,
which after a hot or cold day it hasn't. --history gives a report of the hours
up to now (an ecobee download), and the mass starts where those indoor
temperatures put it; give at least a day (two time constants).
validate.horizon's "no history" row shows what starting without it costs.

It plans from now to the next day_start, then the day after that: from
day_start to the following one, starting from the house, and the windows, as
the first plan leaves them. The fitted model (model.json, which model.py
writes) is run for each plan: a stretch by day and one in the evening, up to
bedtime, either of which can be left out (plans.py). plans.py has the rules:
the thermostat holds the setpoints while the windows are closed, the windows
are open only while that's harmless, nobody opens or closes them between
bedtime and day_start, and among plans within open_windows_worth HVAC minutes
of the cheapest, the longest open wins. With the windows open now, "now" is a
plan too. With discomfort_worth set, a plan may also have the
thermostat off (plans.py), and the headline says when; the HVAC column says
"off" where it is. Evenings need a model fitted to some windows-open nights
(the windows file, or off_means_open_at_night_from or overrides in config.toml).

Tomorrow is less certain than today: the forecast's overnight and morning
temperatures, which decide how long the windows can stay open, are the least
reliable part of it.

Usage:
    python predict.py forecast.json (--indoor TEMP | --history REPORT [--indoor TEMP]) [--windows open|closed]
                      [--model MODEL] [--humidity RH] [--now "YYYY-MM-DD HH:MM"]
                      [--try HH:MM-HH:MM ...] [--sweep [all]]

--try 10:00-13:00 (or now-13:00, and as often as you like) also runs the
windows open for that stretch, the first time it comes, whatever it does to
the house, and closed otherwise: what that would cost in HVAC time, against
keeping them closed and against the plan, and how warm or cool the house would
get. The house after the stretch, however far it got from the setpoints, is
where the thermostat starts from.

--sweep weighs closing the windows earlier or later. The windows open once,
from the plan's opening time or the earliest they can (day_start, or now),
or are open now, and stay open whatever it does to the house until they close;
for each closing time, every quarter hour, the HVAC time to the next
day_start, how long the house spends in each temperature band ([comfort]
bands in config.toml; to the degree, as the thermostat shows it), and a
discomfort score: hours outside the comfort range, each weighted by the square
of how far outside, so 4 hours 1°F too warm count 4 and 30 minutes 10°F too
warm count 50. It shows only the closing times
no other beats on both HVAC time and discomfort, and not past [comfort]
max_indoor or min_indoor, besides keeping them closed and the plan's; --sweep
all shows every one.
"""
import argparse
import json
import math
from bisect import bisect_left
from datetime import datetime, time, timedelta, timezone

import plans
import thermal
from common import CONFIG, can_change, clock, is_daytime, load_rows


class Forecast(list):
    """[(local datetime, °F)], with solar and wind: [(local datetime, W/m²)]
    and [(local datetime, mph)], each empty if the forecast hasn't it."""
    solar = wind = ()


MPH = {"mp/h": 1.0, "mph": 1.0, "km/h": 0.621371, "m/s": 2.23694, "kn": 1.15078}


def load_forecast(path, model=None, need=()):
    """The Forecast in an Open-Meteo hourly forecast, with solar and wind if
    need has them (a model with sun or wind terms needs them)."""
    with open(path) as f:
        data = json.load(f)
    hourly = data.get("hourly", {})
    key = f"temperature_2m_{model}" if model else "temperature_2m"
    if key not in hourly:
        models = [k.removeprefix("temperature_2m_") for k in hourly if k.startswith("temperature_2m_")]
        if models:
            raise SystemExit(f"no hourly {key} in {path}; pick a model with --model: {', '.join(models)}")
        if model and "temperature_2m" in hourly:
            raise SystemExit(f"no hourly {key} in {path}: it was fetched without models=, so it has only "
                             f"the default temperature_2m. Fetch it again with &models={model}, or leave out --model.")
        raise SystemExit(f"no hourly {key} in {path}")
    offset = timedelta(seconds=data.get("utc_offset_seconds", 0))
    house_zone = data.get("timezone", "GMT") not in ("GMT", "UTC")

    def local(t):
        if isinstance(t, (int, float)):
            utc = datetime.fromtimestamp(t, timezone.utc)
        else:
            utc = datetime.fromisoformat(t).replace(tzinfo=timezone.utc) - offset
        return (utc + offset if house_zone else utc.astimezone()).replace(tzinfo=None)

    units = data.get("hourly_units", {})
    celsius = units.get(key, "°C") == "°C"
    out = Forecast(sorted((local(t), v * 9 / 5 + 32 if celsius else v)
                          for t, v in zip(hourly["time"], hourly[key]) if v is not None))
    suffix = f"_{model}" if model else ""
    for field, var, conv, shift in (
            # Radiation is the mean over the hour before its stamp: stamped at the hour's middle.
            ("solar", "shortwave_radiation", lambda v, u: v, timedelta(minutes=-30)),
            ("wind", "wind_speed_10m", lambda v, u: v * MPH.get(u, 0.621371), timedelta())):
        if field not in need:
            continue
        k = var + suffix
        if k not in hourly:
            raise SystemExit(f"the model has {field} terms, but {path} has no hourly {k}: "
                             f"fetch it with &hourly=temperature_2m,shortwave_radiation,wind_speed_10m")
        setattr(out, field, sorted((local(t) + shift, conv(v, units.get(k)))
                                   for t, v in zip(hourly["time"], hourly[k]) if v is not None))
    return out


def at(series, t):
    """A [(datetime, value)] series interpolated linearly at t, or None outside it."""
    i = bisect_left(series, (t,))
    if i < len(series) and series[i][0] == t:
        return series[i][1]
    if i == 0 or i == len(series):
        return None
    (t0, a), (t1, b) = series[i - 1], series[i]
    return a + (t - t0) / (t1 - t0) * (b - a)


def interpolate(forecast, start, end):
    """5-minute steps from start to end, outdoor temperature (and solar and
    wind, where the forecast has them) interpolated linearly between forecast
    times."""
    if not forecast or forecast[0][0] > start or forecast[-1][0] < end:
        have = f"{forecast[0][0]} to {forecast[-1][0]}" if forecast else "nothing"
        raise SystemExit(f"forecast covers {have}; need {start} to {end}")
    steps, j = [], 0
    t = start
    while t < end:
        while forecast[j + 1][0] < t:
            j += 1
        (t0, a), (t1, b) = forecast[j], forecast[j + 1]
        f = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        steps.append({"dt": t, "outdoor": a + f * (b - a), "humidity": None,
                      "solar": at(forecast.solar, t) if forecast.solar else None,
                      "wind": at(forecast.wind, t) if forecast.wind else None})
        t += timedelta(minutes=5)
    return steps


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("forecast", help="Open-Meteo hourly forecast JSON")
    p.add_argument("--indoor", type=float,
                   help="Indoor temperature now, °F, as measured (not the humidity-adjusted display); "
                        "with --history, its last reading by default")
    p.add_argument("--history", help="A report (an ecobee download) of the hours up to now, to start "
                                     "the thermal mass where they put it")
    p.add_argument("--windows", choices=["open", "closed"], default="closed",
                   help="Whether the windows are open now (default closed)")
    p.add_argument("--model", help="The Open-Meteo model to use, in a response for several")
    p.add_argument("--humidity", type=float, default=50.0,
                   help="Indoor humidity now, %%RH, for a model with a humidity term (default 50)")
    p.add_argument("--now", type=datetime.fromisoformat, help="Plan as if it were this time")
    p.add_argument("--try", dest="tries", type=parse_try, action="append", default=[], metavar="HH:MM-HH:MM",
                   help="Also show what having the windows open for this stretch would cost")
    p.add_argument("--sweep", nargs="?", const="front", choices=["front", "all"],
                   help="Also weigh each closing time: HVAC time against time too warm or cool "
                        "(all: every quarter hour, not just the ones worth considering)")
    args = p.parse_args()

    try:
        with open(CONFIG.model) as f:
            model = json.load(f)
    except FileNotFoundError:
        raise SystemExit(f"{CONFIG.model} not found: run model.py first")

    forecast = load_forecast(args.forecast, args.model, thermal.needs(model["form"]))
    humidity, windows = args.humidity, args.windows

    now = args.now or datetime.now()
    now = now.replace(second=0, microsecond=0) - timedelta(minutes=now.minute % 5)
    mass, history = None, ""
    if args.history:
        indoor, mass, history = mass_from_history(args.history, now, args.indoor)
    elif args.indoor is None:
        raise SystemExit("give --indoor, or --history to take it from")
    else:
        indoor = args.indoor

    gaps = [(b[0] - a[0]).total_seconds() / 3600 for a, b in zip(forecast, forecast[1:]) if b[0] > now]
    rh = f", {humidity:.0f}%RH" if "beta_humidity" in model["closed"] else ""
    every = f"{min(gaps):.0f}" if min(gaps) == max(gaps) else f"{min(gaps):.0f}–{max(gaps):.0f}"
    print(f"Now {now:%a %Y-%m-%d} {clock(now.time())}: indoor {indoor:.1f}°F{rh}, windows {windows}.")
    if history:
        print(history)
    print(f"Forecast every {every} hours, interpolated; model {model['form']}; "
          f"windows open within {CONFIG.day_heat:.0f}–{CONFIG.day_cool:.0f}°F by day, "
          f"{CONFIG.night_heat:.0f}–{CONFIG.night_cool:.0f}°F from {clock(CONFIG.day_end)}.")

    # From now to the next day_start; then from there to the one after.
    first_end = datetime.combine(now.date() + timedelta(days=now.time() >= CONFIG.day_start), CONFIG.day_start)
    title = (f"Today, {now:%a %b %-d}" if is_daytime(now) else "Tonight") if now.time() >= CONFIG.day_start \
        else f"Until {clock(CONFIG.day_start)}"
    state = plan_day(model, forecast, now, first_end, indoor, windows, humidity, title, now=True,
                     tries=args.tries, mass=mass, sweep=args.sweep)
    left = args.tries
    if state is not None:
        indoor, windows, mass, left = state
        day = first_end.date()
        title = f"{'Today' if day == now.date() else 'Tomorrow'}, {day:%a %b %-d}"
        state = plan_day(model, forecast, first_end, first_end + timedelta(days=1), indoor, windows, humidity, title,
                         now=False, tries=left, mass=mass, sweep=args.sweep)
        left = state[-1] if state is not None else left
    for spec in left:
        print(f"\n--try {spec[2]}: its opening time isn't a 5-minute step in the days planned.")


HISTORY_GAP = timedelta(hours=3)  # longest the history's last reading may be before now


def mass_from_history(path, now, indoor=None):
    """(indoor now, thermal mass now, a line saying so) from a report of the
    hours up to now: the mass follows the report's indoor temperatures
    (Current Temp plus DM Offset) as thermal.masses does, across gaps up to
    thermal.MASS_GAP (it starts again after a longer one), and then the indoor
    temperature now (the report's last reading unless given) up to now."""
    rows = [r for r in load_rows(path, sources=False) if r["dt"] <= now]
    if not rows:
        raise SystemExit(f"{path}: no readings up to {now}")
    if now - rows[-1]["dt"] > HISTORY_GAP:
        raise SystemExit(f"{path}: the last reading is at {rows[-1]['dt']}, more than "
                         f"{HISTORY_GAP.total_seconds() / 3600:.0f} hours before now")
    m = thermal.masses(rows)[-1]
    start = next((r1["dt"] for r0, r1 in zip(rows[::-1][1:], rows[::-1]) if r1["dt"] - r0["dt"] > thermal.MASS_GAP),
                 rows[0]["dt"])
    t = rows[-1]["indoor"] if indoor is None else indoor
    for _ in range(round((now - rows[-1]["dt"]).total_seconds() / 300)):
        m = thermal.mass_step(m, t)
    hours = (now - start).total_seconds() / 3600
    short = (f"; only {hours:.0f} hours, so it's still partly where it started"
             if hours < 2 * thermal.MASS_TAU else "")
    return t, m, (f"Thermal mass {m:.1f}°F, from the indoor temperatures since "
                  f"{start:%a} {clock(start.time())}{short}.")


def plan_day(model, forecast, start, end, indoor, windows, humidity, title, now, tries=(), mass=None,
             sweep=None):
    """Plan the windows from `start` to `end` (a day_start), print the
    headline and hourly table, and each of `tries` (parse_try's) whose opening
    time is in it. `mass` is the thermal mass's temperature at the start, or
    None for the same as indoor: with only the indoor temperature now, the
    first plan assumes the house has been there a while. Return the simulated
    (indoor temperature, windows, thermal mass) at the end and the tries left,
    or None if the forecast doesn't reach it. `now` says whether start is the
    present, for the wording. `sweep`, "front" or "all", also prints
    close_sweep's tables."""
    if not forecast or forecast[0][0] > start or forecast[-1][0] < end:
        print(f"\n{title}: the forecast doesn't reach {clock(end.time())} {end:%a}, so no plan.")
        return None
    steps = interpolate(forecast, start, end)

    tail_end = min(end + timedelta(minutes=5 * plans.TAIL), forecast[-1][0])
    tail = interpolate(forecast, end, tail_end) if tail_end > end else []
    by_off = plans.search_all(model, steps, indoor, humidity, open_now=windows == "open", mass=mass, tail=tail)
    off, best_plan = plans.best_of(by_off)
    results = by_off[off]
    hvac, closed_early, discomfort, after = results[best_plan]
    trace = []
    plans.simulate(model, steps, indoor, plans.wants(best_plan), humidity, trace=trace, mass=mass, off=off)

    def when(k):
        dt = start + timedelta(minutes=5 * k)
        return clock(dt.time()) + ("" if dt.date() == start.date() else f" {dt:%a}")

    print(f"\n{title}: {headline(best_plan, closed_early, windows, len(steps), when, now)}"
          + thermostat_off(steps, trace, off))
    if windows == "open" and not thermal.covers(model, "open", start):
        print("(The model has had no windows-open nights to fit, so it doesn't keep them open overnight. "
              "Record some in the windows file, set off_means_open_at_night_from, or record some as "
              "[[overrides]] with windows = \"open\", "
              "and rerun model.py.)")
    shut = by_off[None][plans.SHUT][0]
    print(f"HVAC {hvac / 60:.0f} min from {'now' if now else clock(start.time())} to {clock(end.time())} {end:%a}"
          + (f" (keeping the windows closed: {shut / 60:.0f} min)."
             if best_plan != plans.SHUT or off is not None else "."))
    if off is not None:
        held = by_off[None][plans.best(by_off[None])]
        drift = [s[0] for s in trace if not s[5]]
        hours = len(tail) * 5 / 60
        print(f"With the thermostat off, the house goes {min(drift):.1f}–{max(drift):.1f}°F: "
              f"{discomfort:.1f}°F²·hours outside the setpoints, worth {discomfort * CONFIG.discomfort_worth:.0f} "
              f"min of HVAC (discomfort_worth). With {hours:.0f} hours more to bring the house back, "
              f"{(hvac + after) / 60:.0f} min of HVAC, against {(held[0] + held[3]) / 60:.0f} min for the best plan "
              f"holding the setpoints.")

    table(steps, trace, when, lambda k, t, o, dt, is_open: reason(
        model, steps, trace, k, t, o, dt, is_open, results, best_plan, closed_early, when, humidity, now),
        extremes=lambda k, t: left_open(model, steps, k, t, trace[k][4], humidity, when))
    print("\nExtremes if left open: the coolest and warmest the house gets with the windows open from that "
          "hour (or kept open) until the plan ends, or by day until day_end if the model has had no "
          "windows-open nights, nothing else running; * where the model is extrapolating, beyond the "
          "windows-open data.")

    if sweep:
        close_sweep(model, steps, indoor, humidity, windows, best_plan, closed_early, when, now, mass,
                    show_all=sweep == "all")

    left = []
    for spec in tries:
        stretch = place(steps, spec)
        if stretch is None:
            left.append(spec)
        else:
            try_stretch(model, steps, indoor, humidity, stretch, spec, shut, hvac, when, mass)
    open_at_end = trace[-2][1] if len(trace) > 1 else False
    return trace[-1][0], "open" if open_at_end else "closed", trace[-1][4], left


def table(steps, trace, when, label, extremes=None):
    """The hourly table of a traced simulation: each hour the windows could
    change (by day, and in the evening up to bedtime), each hour they're open
    overnight, and each hour the HVAC runs. HVAC is the heating or cooling
    from that row to the next hour; label(k, t, o, dt, is_open) gives the
    Windows column, and extremes(k, t), if given, an Extremes if left open
    column after it."""
    rows = []
    for k, st in enumerate(steps):
        dt = st["dt"]
        if not (k == 0 or dt.minute == 0 or dt.time() in (CONFIG.day_start, CONFIG.day_end)):
            continue
        hour = trace[k:k + 1] + [s for j, s in enumerate(trace[k + 1:len(steps)], k + 1)
                                 if steps[j]["dt"] < dt.replace(minute=0) + timedelta(hours=1)]
        heat, cool = sum(s[2] for s in hour), sum(s[3] for s in hour)
        if not (k == 0 or can_change(dt) or trace[k][1] or trace[k - 1][1] or heat or cool):
            continue
        t, is_open = trace[k][:2]
        o = st["outdoor"]
        rows.append((f"  {when(k):>8}  {o:>5.0f}°F  {t:>5.1f}°F  {runtime(hour, heat, cool):>11}  ",
                     label(k, t, o, dt, is_open), extremes(k, t) if extremes else ""))
    width = max([len("Windows"), *(len(r[1]) for r in rows)])
    print(f"\n  {'Time':>8}  {'Outdoor':>7}  {'Indoor':>7}  {'HVAC':>11}  {'Windows':<{width}}"
          + ("  Extremes if left open" if extremes else ""))
    for head, windows, ext in rows:
        print(f"{head}{windows:<{width}}  {ext}".rstrip() if ext else f"{head}{windows}")


def left_open(model, steps, k, t, m, humidity, when):
    """The coolest and warmest the house gets with the windows open from step
    k, with the house at t and the thermal mass at m, until the steps end
    (day_start: they can't close overnight), or by day until day_end if the
    model doesn't cover open nights, e.g. '71.9°F at 4am Thu, 74.8°F at
    8:20pm', with a * if the model extrapolates on the way. '' where they
    can't be opened at k."""
    if not (thermal.covers(model, "open", steps[k]["dt"]) and can_change(steps[k]["dt"])):
        return ""
    cold, hot, beyond = (t, k), (t, k), False
    for j in range(k, len(steps)):
        s = steps[j]
        if j > k and not thermal.covers(model, "open", s["dt"]):
            break
        beyond |= not plans.in_open_range(model, t, s["outdoor"])
        t, m = (t + thermal.step(thermal.open_at(model, s["dt"]), t, s["outdoor"], 0.0, 0.0, humidity, s["dt"],
                                 m, s["solar"], s["wind"]), thermal.mass_step(m, t))
        cold, hot = min(cold, (t, j + 1)), max(hot, (t, j + 1))
    if round(cold[0], 1) == round(hot[0], 1):
        return f"{hot[0]:.1f}°F" + ("*" if beyond else "")
    return f"{cold[0]:.1f}°F at {when(cold[1])}, {hot[0]:.1f}°F at {when(hot[1])}" + ("*" if beyond else "")


def parse_try(s):
    """A --try stretch, e.g. '10:00-13:00' or 'now-13:00', as (opening time or
    None for now, closing time), with the text for messages."""
    try:
        a, b = s.split("-")
        return (None if a.strip() == "now" else time.fromisoformat(a.strip()),
                time.fromisoformat(b.strip()), s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected e.g. 10:00-13:00 or now-13:00, not {s!r}")


def place(steps, spec):
    """A --try stretch as (open step, close step) in these steps: opening at
    the first step at its opening time (step 0 for now), closing at the next
    step at its closing time after that, or after the last step. None if the
    opening time isn't in these steps."""
    t_open, t_close, _ = spec
    a = 0 if t_open is None else next((k for k, s in enumerate(steps) if s["dt"].time() == t_open), None)
    if a is None:
        return None
    b = next((k for k in range(a + 1, len(steps)) if steps[k]["dt"].time() == t_close), len(steps))
    return a, b


def try_stretch(model, steps, indoor, humidity, stretch, spec, shut, planned, when, mass=None):
    """Print what the windows open for the given stretch, whatever it does to
    the house, and closed otherwise, would cost: the HVAC time against keeping
    them closed and against the plan, how warm or cool the house gets, and the
    hourly table."""
    trace = []
    hvac, *_ = plans.simulate(model, steps, indoor, plans.wants((stretch, None)), humidity,
                             rules=False, trace=trace, mass=mass)
    a, b = stretch
    lo, hi = CONFIG.day_heat, CONFIG.day_cool
    day = [(k, s[0]) for k, s in enumerate(trace[:len(steps)]) if is_daytime(steps[k]["dt"])]
    outside = sum(max(0.0, t - hi) + max(0.0, lo - t) for _, t in day) * 5 / 60
    k_hot, t_hot = max(day, key=lambda x: x[1], default=(0, indoor))
    k_cold, t_cold = min(day, key=lambda x: x[1], default=(0, indoor))
    beyond = sum(not plans.in_open_range(model, trace[k][0], steps[k]["outdoor"]) for k in range(a, b))
    until = "overnight" if b >= len(steps) else when(b)
    print(f"\nTrying the windows open {when(a)}–{until} ({spec[2]}), whatever it does to the house:")
    print(f"HVAC {hvac / 60:.0f} min: {(hvac - shut) / 60:+.0f} min on keeping them closed, "
          f"{(hvac - planned) / 60:+.0f} min on the plan.")
    print(f"By day the house ranges {t_cold:.1f}°F ({when(k_cold)}) to {t_hot:.1f}°F ({when(k_hot)}), "
          f"{outside:.1f}°F·hours outside {lo:.0f}–{hi:.0f}°F.")
    if beyond:
        print(f"(For {beyond * 5} min of it, outdoor-minus-indoor is beyond the windows-open data, "
              f"so the model is extrapolating.)")
    table(steps, trace, when, lambda k, t, o, dt, is_open: "open" if is_open else "closed")


def close_sweep(model, steps, indoor, humidity, windows, plan, closed_early, when, now, mass, show_all=False):
    """Print, for each opening time worth weighing, what each closing time
    would mean: the windows open from then, whatever it does to the house,
    until closing, and closed after. The opening times: now, if they're open
    now and can stay so; otherwise the earliest they can open and the plan's
    first opening, if that's later. The closing times: every quarter hour
    while they can be open, the last moment they can, and the plan's."""
    can_open = [thermal.covers(model, "open", s["dt"]) and can_change(s["dt"]) for s in steps]
    if not any(can_open):
        return
    first = can_open.index(True)
    stretches = [(i, s) for i, s in enumerate(plan) if s is not None]
    if windows == "open" and first == 0:
        trunks = [(0, "open now" if now else f"open at {when(0)}")]
    else:
        trunks = [(first, f"opening at {when(first)}, the earliest")]
        if stretches and stretches[0][1][0] > first:
            trunks.append((stretches[0][1][0], f"opening at {when(stretches[0][1][0])}, the plan's"))
    shut_row = (("close now" if now else f"close {when(0)}") if windows == "open" else "keep closed", None,
                *sweep_outcome(model, steps, indoor, humidity, plans.SHUT, mass))
    for a, label in trunks:
        end = next((k for k in range(a, len(steps)) if not can_open[k]), len(steps))
        closes = {k for k in range(a + 1, end) if steps[k]["dt"].minute % 15 == 0} | {end}
        mine = [i for i, s in stretches if s[0] == a]
        plan_close = plans.closes_at(plan, closed_early, mine[0]) if mine else None
        if plan_close is not None and a < plan_close <= end:
            closes.add(plan_close)
        rows = [shut_row]
        for c in sorted(closes):
            name = ("leave open overnight" if c >= len(steps) else f"close {when(c)}") \
                + ("  ← plan" if c == plan_close else "")
            rows.append((name, c, *sweep_outcome(model, steps, indoor, humidity, ((a, c), None), mass)))
        print(f"\nClosing time, the windows {label}:")
        sweep_table(rows, show_all, keep={None, plan_close})


def sweep_outcome(model, steps, indoor, humidity, plan, mass):
    """(HVAC seconds, discomfort, minutes in each band, coolest, warmest) with
    the windows following plan, whatever it does to the house."""
    trace = []
    total, *_ = plans.simulate(model, steps, indoor, plans.wants(plan), humidity, rules=False, trace=trace,
                              mass=mass)
    temps = [s[0] for s in trace[:len(steps)]]
    lo, hi = CONFIG.day_heat, CONFIG.day_cool
    discomfort = sum(max(0.0, t - hi) ** 2 + max(0.0, lo - t) ** 2 for t in temps) * 5 / 60
    edges = CONFIG.bands
    minutes = [0] * (len(edges) + 1)
    for t in temps:  # to the degree, as the thermostat shows it, so holding a setpoint isn't past it
        minutes[sum(round(t) > e for e in edges)] += 5
    return total, discomfort, minutes, min(temps), max(temps)


def sweep_table(rows, show_all, keep=()):
    """Print close_sweep's rows: (name, close step, HVAC seconds, discomfort,
    band minutes, coolest, warmest). Unless show_all, only the rows no other
    beats on both HVAC time and discomfort, among those within max_indoor and
    min_indoor, and those closing at a step in `keep` (None for never open)
    whatever they are."""
    def key(r):
        return round(r[2] / 60), round(r[3], 1)

    def too_far(r):
        return ((CONFIG.max_indoor is not None and r[6] > CONFIG.max_indoor)
                or (CONFIG.min_indoor is not None and r[5] < CONFIG.min_indoor))

    shown = rows
    if not show_all:
        ok = [r for r in rows if not too_far(r)]
        # Beaten: another is no worse on both and better on one; of ties, the windows open longest stays.
        shown = [r for r in rows if r[1] in keep
                 or r in ok
                 and not any(key(o) != key(r) and key(o)[0] <= key(r)[0] and key(o)[1] <= key(r)[1] for o in ok)
                 and not any(key(o) == key(r) and (o[1] or 0) > (r[1] or 0) for o in ok)]
        if len(ok) < len(rows):
            print(f"({len(rows) - len(ok)} closing times take the house past "
                  + " or ".join(f"{name} {v:.0f}°F" for name, v in (("max_indoor", CONFIG.max_indoor),
                                                                  ("min_indoor", CONFIG.min_indoor))
                                if v is not None) + "; left out.)")
    edges = CONFIG.bands
    names = [f"<{edges[0]:g}"] + [f"{a:g}–{b:g}" for a, b in zip(edges, edges[1:])] + [f">{edges[-1]:g}"]
    comfort = edges.index(CONFIG.day_heat) + 1
    cols = [j for j in range(len(names)) if j == comfort or any(r[4][j] for r in shown)]
    hm = lambda m: f"{m // 60}h{m % 60:02d}" if m else ""  # noqa: E731
    print(f"  {'':<26}  {'House':>11}  " + "  ".join(f"{names[j]:>6}" for j in cols)
          + f"  {'Discomfort':>10}  {'HVAC':>8}  {'vs above':>8}")
    prev = None
    for name, _, hvac, discomfort, minutes, cool, warm in shown:
        vs = "" if prev is None else f"{(hvac - prev) / 60:+.0f} min"
        print(f"  {name:<26}  {cool:>4.1f}–{warm:>4.1f}°F  " + "  ".join(f"{hm(minutes[j]):>6}" for j in cols)
              + f"  {discomfort:>10.1f}  {hvac / 60:>4.0f} min  {vs:>8}")
        prev = hvac


def runtime(steps, heat, cool):
    """The heating and cooling over some traced steps, e.g. '35 min AC',
    '0 min', 'off' if the thermostat is off whenever the windows are closed,
    or '' if the windows are open throughout."""
    if all(s[1] for s in steps):
        return ""
    if not (heat or cool) and all(s[1] or not s[5] for s in steps):
        return "off"
    parts = [f"{sec / 60:.0f} min {mode}" for sec, mode in ((heat, "heat"), (cool, "AC")) if sec]
    return ", ".join(parts) or "0 min"


def reason(model, steps, trace, k, t, o, dt, is_open, results, plan, closed_early, when, humidity, now=True):
    """Why the windows are open or closed at step k under the plan, with
    trace the plan's (simulate's) and results search's; `now` says whether
    step 0 is the present."""
    lo, hi = plans.setpoints(dt)
    # Where the house heads with the windows open: outdoor air, sun, other gains and the thermal mass.
    covered = thermal.covers(model, "open", dt)
    sw, w, m = steps[k]["solar"], steps[k]["wind"], trace[k][4]
    warming = covered and thermal.step(thermal.open_at(model, dt), t, o, 0.0, 0.0, humidity, dt, m, sw, w) > 0
    why = f"the house {'warming' if warming else 'cooling'} within {lo:.0f}–{hi:.0f}°F"
    if is_open:
        overnight = "" if can_change(dt) else f"; left open overnight"
        return f"open: {o:.1f}°F outside, {why}{overnight}"
    if k > 0 and not can_change(dt):
        return f"closed: no opening or closing between {clock(CONFIG.bedtime)} and {clock(CONFIG.day_start)}"
    if not covered:
        return "closed: the model has had no windows-open nights to fit"
    if not plans.in_open_range(model, t, o):
        a, b = model["open_range"]
        side = "warmer" if o > t else "cooler"
        return (f"closed: {o:.1f}°F outside, {abs(o - t):.0f}°F {side} than the house; "
                f"beyond the windows-open data ({a:+.0f} to {b:+.0f}°F)")
    if not plans.harmless(model, t, o, humidity, dt, sw, w, mass=m):
        hour = t
        for s in steps[k:k + 12]:
            hour, m = (hour + thermal.step(thermal.open_at(model, s["dt"]), hour, s["outdoor"], 0.0, 0.0, humidity,
                                           s["dt"], m, s["solar"], s["wind"]), thermal.mass_step(m, hour))
        return (f"closed: with {o:.1f}°F outside, open windows would take the house past "
                f"{hi if warming else lo:.0f}°F ({hour:.1f}°F in an hour)")
    # They could open: what the plans opening here cost, against this one.
    later = [s for i, s in enumerate(plan) if s is not None and k < plans.closes_at(plan, closed_early, i)]
    n = sum(s is not None for s in plan)
    alt = (f"opening at {when(later[0][0])}" if later else "keeping them closed" if n == 0
           else f"the plan's {'stretch' if n == 1 else f'{n} stretches'}")
    opening = "opening now" if k == 0 and now else f"opening at {when(k)}"
    costs = [plans.cost(o) for p, o in results.items() if any(s is not None and s[0] == k for s in p)]
    limit = open_limit(model, steps, trace, k, humidity)
    stuck = f"; left open, at {when(limit[0])} {limit[2]}" if limit and limit[1] else ""
    # Opened then, why they'd close sooner than the plan's, by day.
    sooner = (f"; opened {'now' if k == 0 and now else f'at {when(k)}'}, they'd close at {when(limit[0])}, "
              f"{limit[2]}" if limit and not limit[1] else stuck)
    if not costs:
        if limit and not limit[1] and limit[0] - k < plans.MIN_SECOND:
            return f"closed: {sooner[2:]}, too soon to be worth opening"
        return f"closed: {alt} costs less{stuck}"
    if min(costs) == math.inf:
        return f"closed: {opening} can't last the night{stuck}"
    extra = (min(costs) - plans.cost(results[plan])) / 60
    hvac = "HVAC" if CONFIG.discomfort_worth is None else "HVAC, counting discomfort,"
    if extra >= 0.5:
        return f"closed: {opening} costs {extra:.0f} min more {hvac} than {alt}{stuck}"
    if extra > -0.5:
        return f"closed: {opening} is no cheaper than {alt}, which has them open longer{sooner}"
    return (f"closed: {opening} saves {-extra:.0f} min of {hvac.rstrip(',')}, but {alt} has them open longer "
            f"(open_windows_worth){sooner}")


def open_limit(model, steps, trace, k, humidity):
    """Where windows opened at step k (the house as trace has it) and left open
    first can't stay open: (step, whether it's between bedtime and day_start,
    so they can't close, why), e.g. (36, True, 'beyond the windows-open data,
    the house 12.4°F warmer than outside'), or None if they can stay open to
    the end."""
    t, m = trace[k][0], trace[k][4]
    for j in range(k, len(steps)):
        s = steps[j]
        o, rh = s["outdoor"], s.get("humidity") or humidity
        stuck = j > k and not can_change(s["dt"])
        margin = CONFIG.open_range_margin if stuck else 0.0
        coeffs = thermal.open_at(model, s["dt"])
        nxt = t + thermal.step(coeffs, t, o, 0.0, 0.0, rh, s["dt"], m, s["solar"], s["wind"])
        if not plans.harmless(model, t, o, rh, s["dt"], s["solar"], s["wind"], margin, m):
            if not thermal.covers(model, "open", s["dt"]):
                cause = "the model has had no windows-open nights to fit"
            elif not plans.in_open_range(model, t, o, margin):
                cause = (f"beyond the windows-open data, the house {abs(t - o):.1f}°F "
                         f"{'warmer' if t > o else 'cooler'} than outside")
            else:
                lo, hi = plans.setpoints(s["dt"])
                cause = f"the house past {hi if nxt > t else lo:.0f}°F"
            return j, stuck, cause
        t, m = nxt, thermal.mass_step(m, t)
    return None


def thermostat_off(steps, trace, off):
    """When the plan has the thermostat off, e.g. ' Thermostat off 6pm–5:45am.',
    or '' if never."""
    if off is None:
        return ""
    return f" Thermostat off {plans.spans([not s[5] for s in trace[:len(steps)]], steps[0]['dt'])}."


def headline(plan, closed_early, windows, n, when, now=True):
    """The plan as instructions, over n steps; `now` says whether step 0 is
    the present."""
    at0 = "now" if now else f"at {when(0)}"
    if plan == plans.SHUT:
        if windows == "open":
            return f"Close the windows {at0}, and keep them closed."
        return "Keep the windows closed."
    out = []
    stretches = [(i, s) for i, s in enumerate(plan) if s is not None]
    if windows == "open" and stretches[0][1][0] != 0:
        out.append(f"Close the windows {at0}.")
    for i, (a, _) in stretches:
        close = plans.closes_at(plan, closed_early, i)
        until = "and leave them open overnight" if close >= n else f"and close them at {when(close)}"
        if a == 0 and windows == "open":
            out.append(f"Keep the windows open overnight." if close >= n else
                       f"Keep the windows open, {until}.")
        else:
            verb = "Open the windows" if not out else "Open them again"
            out.append(f"{verb} {'now' if a == 0 and now else f'at {when(a)}'}, {until}.")
    return " ".join(out)


if __name__ == "__main__":
    main()
