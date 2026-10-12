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

Nobody opens or closes windows between bedtime and day_start. Open windows
after day_end need a model fitted to windows-open nights (thermal.covers);
without one, they close at day_end.

The windows are open only while that's harmless: while the
outdoor-minus-indoor temperature is within what the windows-open data covers
(the model's open_range, so it isn't extrapolating), and the next 5 minutes
with them open wouldn't take the house out of the day comfort range
(day_heat..day_cool), or would bring it back toward the range. That allows
pre-cooling a house toward day_heat on a summer morning, and pre-warming it
toward day_cool on a winter afternoon. The same test decides opening and
staying open, so a stretch closes early the moment it fails; once closed early
it stays closed. A stretch that would have to close between bedtime and
day_start can't, so that plan is out.

The search is in two passes: the best first stretch on its own, then the best
second stretch after it, or with no first stretch. Among plans within
open_windows_worth HVAC minutes of the cheapest, the one with the windows open
longest is best.
"""
import math
from datetime import timedelta

import thermal
from common import CONFIG, can_change, clock, is_daytime

SHUT = (None, None)  # (first stretch, second stretch), each (open step, close step) or None
FIRST, SECOND = 0, 1
MIN_GAP = 12  # 5-minute steps: the second stretch opens at least this long after the first closes
MIN_SECOND = 12  # ... and stays open at least this long


def setpoints(dt):
    if is_daytime(dt):
        return CONFIG.day_heat, CONFIG.day_cool
    return CONFIG.night_heat, CONFIG.night_cool


def in_open_range(model, t, o):
    """Whether outdoor-minus-indoor is within what the windows-open data covers,
    so the open regime isn't extrapolating."""
    lo, hi = model.get("open_range") or (float("-inf"), float("inf"))
    return lo <= o - t <= hi


def harmless(model, t, o, humidity=None, dt=None, solar=None, wind=None):
    """Whether the windows can be open for the 5 minutes from dt, with the house
    at t and the outdoors at o (and the sun and wind at solar, wind): the model
    has seen the windows open in such conditions, and its next step with them
    open doesn't take the house further out of the comfort range."""
    if dt is not None and not thermal.covers(model, "open", dt):
        return False
    if not in_open_range(model, t, o):
        return False
    nxt = t + thermal.step(model["open"], t, o, 0.0, 0.0, humidity, dt, solar=solar, wind=wind)
    return not ((nxt > CONFIG.day_cool and nxt > t) or (nxt < CONFIG.day_heat and nxt < t))


def wants(plan):
    """wants_open for simulate: the stretch (FIRST or SECOND) a plan has the
    windows open in at step k, or None."""
    def f(k):
        for i, s in enumerate(plan):
            if s is not None and s[0] <= k < s[1]:
                return i
        return None
    return f


def simulate(model, steps, indoor, wants_open, humidity=None, rules=True, trace=None, mass=None):
    """HVAC seconds over the steps starting from `indoor`, and {stretch: step
    it closed early at}. wants_open(k) gives the stretch the windows would be
    open in at step k, or None. With `rules`, they don't open, or are closed
    early, when that isn't harmless, and once a stretch closes early it stays
    closed; if that would be between bedtime and day_start (after step 0), the
    plan can't be followed and the HVAC seconds are infinite. Without `rules`,
    the windows follow wants_open, as for replaying a real day. `humidity`
    stands in for steps without one. `mass` is the thermal mass's temperature
    at the start (thermal.masses), or None for the same as indoor. `trace`, a
    list, gets each step's (indoor at its start, windows open, heating
    seconds, cooling seconds, thermal mass at its start), then (indoor after
    the last step, False, 0, 0, thermal mass then)."""
    t = indoor
    m = indoor if mass is None else mass
    hvac = 0.0
    closed_early = {}
    for k, s in enumerate(steps):
        o = s["outdoor"]
        rh = s["humidity"] if s["humidity"] is not None else humidity
        i = wants_open(k)
        is_open = i is not None and i not in closed_early
        sw, w = s.get("solar"), s.get("wind")
        if rules and is_open and not harmless(model, t, o, rh, s["dt"], sw, w):
            if k > 0 and not can_change(s["dt"]):
                return math.inf, closed_early
            closed_early[i], is_open = k, False
        if is_open:
            if trace is not None:
                trace.append((t, True, 0.0, 0.0, m))
            t, m = t + thermal.step(model["open"], t, o, 0.0, 0.0, rh, s["dt"], m, sw, w), thermal.mass_step(m, t)
            continue
        heat_set, cool_set = setpoints(s["dt"])
        heat_s, cool_s = (300.0, 0.0) if t < heat_set else (0.0, 300.0) if t > cool_set else (0.0, 0.0)
        if trace is not None:
            trace.append((t, False, heat_s, cool_s, m))
        t, m = (t + thermal.step(model["closed"], t, o, heat_s, cool_s, rh, s["dt"], m, sw, w),
                thermal.mass_step(m, t))
        hvac += heat_s + cool_s
    if trace is not None:
        trace.append((t, False, 0.0, 0.0, m))
    return hvac, closed_early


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


def search(model, steps, indoor, humidity=None, open_now=False, mass=None):
    """Every plan's outcome: {(first, second): (HVAC seconds, {stretch: step
    closed early at})}, SHUT for keeping them shut. The first stretch on its
    own; then a second after the best of those, or alone. `mass` as for
    simulate."""
    run = lambda plan: simulate(model, steps, indoor, wants(plan), humidity, mass=mass)  # noqa: E731
    results = {SHUT: run(SHUT)}
    for f in first_stretches(steps):
        results[(f, None)] = run((f, None))
    first = best(results)[FIRST]
    for f in ([first, None] if first else [None]):
        after = closes_at((f, None), results[(f, None)][1], FIRST) + MIN_GAP - 1 if f else -1
        for s2 in second_stretches(model, steps, after, open_now and f is None):
            if (f, s2) in results:
                continue
            hvac, closed_early = run((f, s2))
            if closes_at((f, s2), closed_early, SECOND) - s2[0] >= MIN_SECOND:
                results[(f, s2)] = hvac, closed_early
    return results


def closes_at(plan, closed_early, i):
    """The step stretch i of a plan really closes at."""
    return min(plan[i][1], closed_early[i]) if i in closed_early else plan[i][1]


def open_steps(plan, closed_early):
    """How many steps a plan really has the windows open."""
    return sum(closes_at(plan, closed_early, i) - s[0] for i, s in enumerate(plan) if s is not None)


def best(results):
    """The plan in search's results with the windows open longest, among those
    within open_windows_worth HVAC minutes of the cheapest; then the cheapest
    of those; then the one with fewer stretches."""
    cheapest = min(hvac for hvac, _ in results.values())
    good = {plan: outcome for plan, outcome in results.items()
            if outcome[0] <= cheapest + CONFIG.open_windows_worth * 60}
    return min(good, key=lambda plan: (-open_steps(plan, good[plan][1]), good[plan][0],
                                       sum(s is not None for s in plan)))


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
