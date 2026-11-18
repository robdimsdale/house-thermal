"""Window plans, shared by hindsight.py and predict.py: simulate a stretch of
5-minute steps with the windows open for part of the day, and find the plan
with the least HVAC runtime.

A step is a dict with dt, outdoor and humidity, and solar and wind where the
model has terms for them (report rows are). Whenever the
windows are closed, the thermostat holds the day setpoints during the day and
the night setpoints overnight, heating or cooling at full output.

A plan is up to two open stretches a day, either of which can be None, so
the windows can be closed for the heat of the afternoon and opened again
after it:

- First: open now (the first step), at day_start or at a whole hour of the
  day, close at a later one or at day_end.
- Second: open at a whole hour at least an hour after the first closes, up
  to bedtime, and close at a later whole hour up to bedtime, or leave them
  open until the next day_start. It has to stay open at least an hour, or
  it's not worth reopening.

Nobody opens or closes windows between bedtime and day_start. With a model
fitted to the windows file, an open stretch opens config.toml's day window
set, and the night set from bedtime (thermal.open_at). Open windows
after day_end need a model fitted to windows-open nights (thermal.covers);
without one, they close at day_end.

The windows are open only while that's harmless: while the
outdoor-minus-indoor temperature is within what the windows-open data covers
(the model's open_range, so it isn't extrapolating), and the next 5 minutes
with them open wouldn't take the house out of the setpoints the thermostat
would hold with them closed (day_heat..day_cool by day, night_heat..night_cool
from day_end), or would bring it back toward them. Past those, the HVAC would
only have to undo it once they close, and overnight the house would be warmer
or cooler than the night setpoints ask for, so on an evening warmer than
night_cool they stay closed. That allows
pre-cooling a house toward day_heat on a summer morning, and pre-warming it
toward day_cool on a winter afternoon. The same test decides opening and
staying open, so a stretch closes early the moment it fails; once closed early
it stays closed. A stretch that would have to close between bedtime and
day_start can't, so that plan is out; there, open_range_margin °F beyond the
open_range still passes, so a brief excursion overnight doesn't rule out
leaving the windows open.

The search is in two passes: the best first stretch on its own, then the best
second stretch after it, or with no first stretch. Among plans within
open_windows_worth HVAC minutes of the cheapest, the one with the windows open
longest is best.

With discomfort_worth set, a plan may also turn the thermostat off (OFFS):
overnight (from day_end to day_start), by day, or throughout. While it's off
and the windows are closed, nothing runs and the house drifts as the closed
model has it. Plans are then compared on their cost: HVAC minutes plus
discomfort_worth for each °F²·hour outside the setpoints for the time of day
(an hour 1°F out, or 15 minutes 2°F out), which with the thermostat holding
them is about none. Both include a tail: the hours after the steps (TAIL),
windows closed and the thermostat on, so a plan that lets the house drift
overnight pays for bringing it back in the morning. Going past [comfort]
min_indoor or max_indoor with the thermostat off rules the plan out. Without
discomfort_worth, the thermostat is always on and the cost is the HVAC
minutes.
"""
import math
from datetime import timedelta

import thermal
from common import CONFIG, can_change, clock, is_daytime

SHUT = (None, None)  # (first stretch, second stretch), each (open step, close step) or None
FIRST, SECOND = 0, 1
MIN_GAP = 12  # 5-minute steps: the second stretch opens at least this long after the first closes
MIN_SECOND = 12  # ... and stays open at least this long
TAIL = 36  # 5-minute steps after the plan's, for the HVAC to bring the house back (with discomfort_worth)
OFFS = (None, "night", "day", "always")  # when a plan has the thermostat off: never, ... throughout


def setpoints(dt):
    if is_daytime(dt):
        return CONFIG.day_heat, CONFIG.day_cool
    return CONFIG.night_heat, CONFIG.night_cool


def holds(off, dt):
    """Whether the thermostat holds the setpoints at dt, off as in OFFS."""
    return off is None or (off == "night" and is_daytime(dt)) or (off == "day" and not is_daytime(dt))


def discomfort(t, dt):
    """°F²·hours outside the setpoints at dt for a 5-minute step at t."""
    lo, hi = setpoints(dt)
    return (max(0.0, t - hi) ** 2 + max(0.0, lo - t) ** 2) * 5 / 60


def in_open_range(model, t, o, margin=0.0):
    """Whether outdoor-minus-indoor is within what the windows-open data covers,
    so the open regime isn't extrapolating, or within margin °F of it."""
    lo, hi = model.get("open_range") or (float("-inf"), float("inf"))
    return lo - margin <= o - t <= hi + margin


def harmless(model, t, o, humidity=None, dt=None, solar=None, wind=None, margin=0.0, mass=None):
    """Whether the windows can be open for the 5 minutes from dt, with the house
    at t, the outdoors at o and the thermal mass at mass (None: at t), and the
    sun and wind at solar, wind: the model
    has seen the windows open in such conditions (give or take margin °F), and
    its next step with them open doesn't take the house further out of the
    setpoints at dt (setpoints; the day's without dt)."""
    if dt is not None and not thermal.covers(model, "open", dt):
        return False
    if not in_open_range(model, t, o, margin):
        return False
    lo, hi = setpoints(dt) if dt is not None else (CONFIG.day_heat, CONFIG.day_cool)
    nxt = t + thermal.step(thermal.open_at(model, dt), t, o, 0.0, 0.0, humidity, dt, mass, solar, wind)
    return not ((nxt > hi and nxt > t) or (nxt < lo and nxt < t))


def wants(plan):
    """wants_open for simulate: the stretch (FIRST or SECOND) a plan has the
    windows open in at step k, or None."""
    def f(k):
        for i, s in enumerate(plan):
            if s is not None and s[0] <= k < s[1]:
                return i
        return None
    return f


def simulate(model, steps, indoor, wants_open, humidity=None, rules=True, trace=None, mass=None, off=None,
             tail=()):
    """HVAC seconds over the steps starting from `indoor`, {stretch: step it
    closed early at}, the discomfort (°F²·hours outside the setpoints), and
    the HVAC seconds over the `tail` steps after them, windows closed and the
    thermostat on (its discomfort counts in the discomfort). wants_open(k) gives the stretch the windows would be
    open in at step k, or None. With `rules`, they don't open, or are closed
    early, when that isn't harmless, and once a stretch closes early it stays
    closed; if that would be between bedtime and day_start (after step 0), the
    plan can't be followed and the HVAC seconds are infinite. Without `rules`,
    the windows follow wants_open, as for replaying a real day, and as many
    are open as the step's open_windows says, where it does. Otherwise, the
    window set for the time of day (common.planned_windows). `humidity`
    stands in for steps without one. `mass` is the thermal mass's temperature
    at the start (thermal.masses), or None for the same as indoor. `off` (as
    in OFFS) is when the thermostat is off; with it off, the discomfort is
    infinite past min_indoor or max_indoor. `trace`, a list, gets each step's
    (indoor at its start, windows open, heating seconds, cooling seconds,
    thermal mass at its start, thermostat holding), then (indoor after the
    last step, False, 0, 0, thermal mass then, True)."""
    t = indoor
    m = indoor if mass is None else mass
    hvac = discomfort_ = 0.0
    closed_early = {}
    for k, s in enumerate(steps):
        held = holds(off, s["dt"])
        discomfort_ += discomfort(t, s["dt"])
        if not held and ((CONFIG.min_indoor is not None and t < CONFIG.min_indoor)
                         or (CONFIG.max_indoor is not None and t > CONFIG.max_indoor)):
            discomfort_ = math.inf
        o = s["outdoor"]
        rh = s["humidity"] if s["humidity"] is not None else humidity
        i = wants_open(k)
        is_open = i is not None and i not in closed_early
        sw, w = s.get("solar"), s.get("wind")
        stuck = k > 0 and not can_change(s["dt"])
        if rules and is_open and not harmless(model, t, o, rh, s["dt"], sw, w,
                                              CONFIG.open_range_margin if stuck else 0.0, m):
            if stuck:
                return math.inf, closed_early, discomfort_, 0.0
            closed_early[i], is_open = k, False
        if is_open:
            if trace is not None:
                trace.append((t, True, 0.0, 0.0, m, held))
            n = s.get("open_windows") if not rules else None
            coeffs = thermal.regime(model, "open", n) if n else thermal.open_at(model, s["dt"])
            t, m = t + thermal.step(coeffs, t, o, 0.0, 0.0, rh, s["dt"], m, sw, w), thermal.mass_step(m, t)
            continue
        heat_set, cool_set = setpoints(s["dt"])
        heat_s, cool_s = (0.0, 0.0) if not held else (300.0, 0.0) if t < heat_set else \
            (0.0, 300.0) if t > cool_set else (0.0, 0.0)
        if trace is not None:
            trace.append((t, False, heat_s, cool_s, m, held))
        t, m = (t + thermal.step(model["closed"], t, o, heat_s, cool_s, rh, s["dt"], m, sw, w),
                thermal.mass_step(m, t))
        hvac += heat_s + cool_s
    if trace is not None:
        trace.append((t, False, 0.0, 0.0, m, True))
    after = 0.0
    for s in tail:
        heat_set, cool_set = setpoints(s["dt"])
        heat_s, cool_s = (300.0, 0.0) if t < heat_set else (0.0, 300.0) if t > cool_set else (0.0, 0.0)
        rh = s["humidity"] if s["humidity"] is not None else humidity
        t, m = (t + thermal.step(model["closed"], t, s["outdoor"], heat_s, cool_s, rh, s["dt"], m, s.get("solar"),
                                 s.get("wind")), thermal.mass_step(m, t))
        after += heat_s + cool_s
        discomfort_ += discomfort(t, s["dt"])
    return hvac, closed_early, discomfort_, after


def first_stretches(steps):
    """(open, close) step pairs to try first: open at step 0 (now, or
    day_start), day_start or a whole hour of the day, and close at a later
    one, or at day_end."""
    day = [k for k, s in enumerate(steps) if is_daytime(s["dt"])]
    if not day:
        return []
    end = day[-1] + 1
    opens = [k for k in day if steps[k]["dt"].minute == 0 or steps[k]["dt"].time() == CONFIG.day_start]
    if is_daytime(steps[0]["dt"]) and 0 not in opens:
        opens.insert(0, 0)
    closes = sorted(set(opens[1:]) | {end})
    return [(a, b) for a in opens for b in closes if b > a]


def second_stretches(model, steps, after, open_now=False):
    """(open, close) step pairs to try second, after step `after`: open at a
    whole hour (or day_end) up to bedtime where the model covers open windows
    (or at step 0, if at night they're open already or may open then), and close at a later one up to
    bedtime, or after the last step (left open until day_start)."""
    marks = [k for k in range(after + 1, len(steps))
             if can_change(steps[k]["dt"])
             and (steps[k]["dt"].minute == 0 or steps[k]["dt"].time() == CONFIG.day_end)]
    opens = [k for k in marks if thermal.covers(model, "open", steps[k]["dt"])]
    if after < 0 and not is_daytime(steps[0]["dt"]) and 0 not in opens and (
            open_now or (can_change(steps[0]["dt"]) and thermal.covers(model, "open", steps[0]["dt"]))):
        opens = [0, *opens]
    closes = sorted({*marks, len(steps)})
    return [(a, b) for a in opens for b in closes if b > a]


def search(model, steps, indoor, humidity=None, open_now=False, mass=None, off=None, tail=()):
    """Every plan's outcome: {(first, second): (HVAC seconds, {stretch: step
    closed early at}, discomfort, HVAC seconds in the tail)}, SHUT for
    keeping them shut. The first stretch on its own; then a second after the
    best of those, or alone. `mass`, `off` and `tail` as for simulate."""
    run = lambda plan: simulate(model, steps, indoor, wants(plan), humidity, mass=mass, off=off,  # noqa: E731
                                tail=tail)
    results = {SHUT: run(SHUT)}
    for f in first_stretches(steps):
        results[(f, None)] = run((f, None))
    first = best(results)[FIRST]
    for f in ([first, None] if first else [None]):
        after = closes_at((f, None), results[(f, None)][1], FIRST) + MIN_GAP - 1 if f else -1
        for s2 in second_stretches(model, steps, after, open_now and f is None):
            if (f, s2) in results:
                continue
            outcome = run((f, s2))
            if closes_at((f, s2), outcome[1], SECOND) - s2[0] >= MIN_SECOND:
                results[(f, s2)] = outcome
    return results


def search_all(model, steps, indoor, humidity=None, open_now=False, mass=None, tail=()):
    """search's results for each time the thermostat can be off: {off:
    results}. Only {None: results}, and no tail, without discomfort_worth;
    and only the OFFS that differ over these steps (from day_end to
    day_start, "day" is the same as None). `tail`: up to TAIL steps after
    these, for simulate."""
    if CONFIG.discomfort_worth is None:
        return {None: search(model, steps, indoor, humidity, open_now, mass)}
    day = [is_daytime(s["dt"]) for s in steps]
    offs = [None] + ["night"] * (not all(day)) + ["day"] * any(day) + ["always"] * (any(day) and not all(day))
    return {off: search(model, steps, indoor, humidity, open_now, mass, off, tail[:TAIL]) for off in offs}


def cost(outcome):
    """A plan's outcome (search's) in HVAC seconds, the tail's too, counting
    discomfort at discomfort_worth HVAC minutes per °F²·hour."""
    hvac, _, discomfort_, after = outcome
    if CONFIG.discomfort_worth is None:
        return hvac + after
    return hvac + after + (CONFIG.discomfort_worth * 60 * discomfort_ if discomfort_ else 0.0)


def closes_at(plan, closed_early, i):
    """The step stretch i of a plan really closes at."""
    return min(plan[i][1], closed_early[i]) if i in closed_early else plan[i][1]


def open_steps(plan, closed_early):
    """How many steps a plan really has the windows open."""
    return sum(closes_at(plan, closed_early, i) - s[0] for i, s in enumerate(plan) if s is not None)


def best(results):
    """The plan in search's results with the windows open longest, among those
    within open_windows_worth HVAC minutes of the cheapest (by cost); then
    the cheapest of those; then the one with fewer stretches."""
    return best_of({None: results})[1]


def best_of(by_off):
    """(off, plan): best's choice among search_all's results for every time
    the thermostat can be off; of equals, the one with it off least."""
    cheapest = min(cost(o) for results in by_off.values() for o in results.values())
    good = {(i, off, plan): o for i, (off, results) in enumerate(by_off.items()) for plan, o in results.items()
            if cost(o) <= cheapest + CONFIG.open_windows_worth * 60}
    i, off, plan = min(good, key=lambda key: (-open_steps(key[2], good[key][1]), cost(good[key]),
                                              sum(s is not None for s in key[2]), key[0]))
    return off, plan


def describe(steps, plan, closed_early):
    """When a plan really has the windows open, e.g. '6am–11:25am, 8pm–5:45am',
    or '' if never."""
    flags = [False] * len(steps)
    for i, s in enumerate(plan):
        if s is not None:
            for k in range(s[0], closes_at(plan, closed_early, i)):
                flags[k] = True
    return spans(flags, steps[0]["dt"])


def spans(flags, t0):
    """The runs of steps set in flags, as 'H:MM–H:MM' from datetime t0."""
    out, start = [], None
    for k, f in enumerate([*flags, False]):
        if f and start is None:
            start = k
        elif not f and start is not None:
            a = (t0 + timedelta(minutes=5 * start)).time()
            b = (t0 + timedelta(minutes=5 * k)).time()
            out.append(f"{clock(a)}–{clock(b)}")
            start = None
    return ", ".join(out)
