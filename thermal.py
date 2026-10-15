"""The thermal model, shared by the fitting, validation and prediction scripts.

Per 5-minute interval, the change in indoor temperature is a sum of terms, each
a coefficient times a feature of the interval's conditions:

    alpha           (T_out − T_in)          drift toward outdoors
    alpha_day       (T_out − T_in) by day   ... during day_start..day_end
    alpha_night     (T_out − T_in) by night ... outside it
    alpha_outdoor   (T_out − T_in)·T_out    drift rate varying with outdoor temp
    beta_heat       S_heat                  heating, seconds of runtime
    beta_cool       S_cool                  cooling, seconds of runtime
    gamma_cool      S_cool·T_out            AC weaker in hotter weather
    gain            1                       steady gains: people, appliances, sun
    gain_hHH        1 in hour HH            the same, by hour of day (the sun moves)
    gaincos_hHH     cos(year) in hour HH    ... and how it changes through the year:
    gainsin_hHH     sin(year) in hour HH    year is the angle from the summer solstice
    gain_night      1 by night              one gain for the whole night (windows open only)
    beta_humidity   humidity (%RH)
    k_mass          (T_mass − T_in)         heat to or from the house's thermal mass

The house's thermal mass (walls, floors, furniture) is a second, hidden
temperature, T_mass, that follows the indoor air with a MASS_TAU time
constant: each interval it moves (T_in − T_mass)/(12·MASS_TAU) of the way
toward it. With the AC or furnace holding the air at a setpoint, the gains in
a one-temperature model are fitted against the HVAC that cancels them, and
come out too large away from the setpoint: on a day the system was off the
house warmed far slower than that model said, as heat went into the mass, and
cooled faster that evening. Given MASS_TAU, T_mass is a filter of the indoor
temperatures in the data (masses()), so the fit stays least squares. Only the
windows-closed regime has the term: fitted to the windows-open data, it comes
out small and negative. The mass still follows the air with the windows open.

A form is a choice of terms. Each regime (windows open, closed) has its own
coefficients, fitted by least squares on consecutive 5-minute rows. The windows
are open only when the system is off, so the open regime has no HVAC terms;
terms a regime never sees are left out.

The windows are open at night only where an override says so (common.py), so
the open regime sees few nights, if any. Through an open night the
outdoor-minus-indoor gap shrinks steadily, hour by hour, so gains by hour would
soak up the drift and leave alpha_night meaningless. Instead, in a form with
gains by hour, the open regime's nights get one gain, gain_night, and the
hourly gains apply by day only. With fewer than MIN_OPEN_NIGHT intervals of
open nights, the fit leaves them out, and the model doesn't cover open windows
at night (covers()).

The fit also records the range of outdoor-minus-indoor temperature the
windows-open data covers (5th to 95th percentile): beyond it the open regime
is extrapolating, and plans.py doesn't keep the windows open there (overnight,
more than open_range_margin °F beyond it).

Where the windows file records which windows were open (common.load_windows),
the open regime is instead the closed house plus ventilation through each open
window ("vent"):

    vent_window     n·(T_out − T_in)        n the number of windows open

fitted to the recorded open rows only, on top of the closed regime's step
(its drift, gains, sun, wind and thermal mass, with the HVAC as it ran). The
rows the System Setting says were open are left out of it: before the record
they include days with the system off and the windows shut. Day and night are
alike, so open nights need nothing more. It needs VENT_MIN intervals of
record; with fewer, the open regime is fitted as above. validate.ventilation
compares this with other ways of counting the open windows (area, wind
through them, cross-ventilation, stack effect): with the first days of
record, the count did best. regime() gives the coefficients for n windows
open; model["open"] has them for the day window set.
"""
import math
from datetime import timedelta

import numpy as np
from numpy.linalg import lstsq

from common import CONFIG, is_daytime, planned_windows, window_set

HOURS = [f"gain_h{h:02d}" for h in range(24)]
COS_HOURS = [f"gaincos_h{h:02d}" for h in range(24)]
SIN_HOURS = [f"gainsin_h{h:02d}" for h in range(24)]


def year_angle(dt):
    """Where dt falls in the year, as an angle from the summer solstice (June 21)."""
    return 2 * math.pi * (dt.timetuple().tm_yday - 172) / 365.25

TERMS = {
    "alpha": lambda i, o, h, c, rh, dt, sw=0.0, w=0.0: o - i,
    "alpha_day": lambda i, o, h, c, rh, dt, sw=0.0, w=0.0: o - i if is_daytime(dt) else 0.0,
    "alpha_night": lambda i, o, h, c, rh, dt, sw=0.0, w=0.0: 0.0 if is_daytime(dt) else o - i,
    "alpha_outdoor": lambda i, o, h, c, rh, dt, sw=0.0, w=0.0: (o - i) * o,
    "beta_heat": lambda i, o, h, c, rh, dt, sw=0.0, w=0.0: h,
    "beta_cool": lambda i, o, h, c, rh, dt, sw=0.0, w=0.0: c,
    "gamma_cool": lambda i, o, h, c, rh, dt, sw=0.0, w=0.0: c * o,
    "gain": lambda i, o, h, c, rh, dt, sw=0.0, w=0.0: 1.0,
    **{name: (lambda i, o, h, c, rh, dt, sw=0.0, w=0.0, hour=hour: float(dt.hour == hour)) for hour, name in enumerate(HOURS)},
    **{name: (lambda i, o, h, c, rh, dt, sw=0.0, w=0.0, hour=hour: math.cos(year_angle(dt)) if dt.hour == hour else 0.0)
       for hour, name in enumerate(COS_HOURS)},
    **{name: (lambda i, o, h, c, rh, dt, sw=0.0, w=0.0, hour=hour: math.sin(year_angle(dt)) if dt.hour == hour else 0.0)
       for hour, name in enumerate(SIN_HOURS)},
    "gain_night": lambda i, o, h, c, rh, dt, sw=0.0, w=0.0: 0.0 if is_daytime(dt) else 1.0,
    "beta_humidity": lambda i, o, h, c, rh, dt, sw=0.0, w=0.0: rh,
    "solar_am": lambda i, o, h, c, rh, dt, sw=0.0, w=0.0: sw if dt.hour < 12 else 0.0,
    "solar_pm": lambda i, o, h, c, rh, dt, sw=0.0, w=0.0: sw if dt.hour >= 12 else 0.0,
    "wind_vent": lambda i, o, h, c, rh, dt, sw=0.0, w=0.0: w * (o - i),
}
SOLAR_TERMS = {"solar_am", "solar_pm"}
WIND_TERMS = {"wind_vent"}
HOURLY_GAINS = set(HOURS + COS_HOURS + SIN_HOURS)
MASS_TAU = 12  # hours: validate.horizon did best with 6 to 12 on the data it was built on

BASIC = ["alpha", "beta_heat", "beta_cool", "gamma_cool"]
OUTDOOR = ["alpha", "alpha_outdoor", "beta_heat", "beta_cool", "gamma_cool"]
FORMS = {
    "basic": BASIC,
    "basic+gain": BASIC + ["gain"],
    "outdoor": OUTDOOR,
    "outdoor+gain": OUTDOOR + ["gain"],
    "outdoor+humidity": OUTDOOR + ["beta_humidity"],
    "hourly": ["alpha_day", "alpha_night", "beta_heat", "beta_cool", "gamma_cool"] + HOURS,
    "seasonal": ["alpha_day", "alpha_night", "beta_heat", "beta_cool", "gamma_cool"] + HOURS + COS_HOURS + SIN_HOURS,
}
FORMS["seasonal+mass"] = FORMS["seasonal"] + ["k_mass"]
FORMS["seasonal+mass+sun"] = FORMS["seasonal+mass"] + ["solar_am", "solar_pm"]
FORMS["seasonal+mass+wind"] = FORMS["seasonal+mass"] + ["wind_vent"]
FORMS["seasonal+mass+sun+wind"] = FORMS["seasonal+mass"] + ["solar_am", "solar_pm", "wind_vent"]
DEFAULT_FORM = "seasonal+mass"  # validate.horizon: the best of these on the data it was built on, without weather files


def default_form():
    """The default form for the weather sources config.toml names: DEFAULT_FORM
    with sun and wind terms where there's a source for them (rooms.py: the
    best of these with them)."""
    return DEFAULT_FORM + ("+sun" if CONFIG.solar_source else "") + ("+wind" if CONFIG.wind_source else "")


def needs(form):
    """The row fields a form's terms need besides the report's: solar, wind."""
    terms = set(FORMS[form])
    return ({"solar"} if terms & SOLAR_TERMS else set()) | ({"wind"} if terms & WIND_TERMS else set())


REGIMES = ("open", "closed")
HVAC_TERMS = {"beta_heat", "beta_cool", "gamma_cool"}
MIN_OPEN_NIGHT = 72  # 5-minute intervals (6 hours) of windows open at night before the fit uses them


def regime_terms(form, regime):
    """The form's terms that apply in a regime: no HVAC with the windows open,
    and with gains by hour, one gain for open nights (see the module)."""
    terms = FORMS[form]
    if regime == "closed":
        return list(terms)
    terms = [t for t in terms if t not in HVAC_TERMS and t != "k_mass"]
    return terms + ["gain_night"] if any(t in HOURLY_GAINS for t in terms) else terms


def features(terms, indoor, outdoor, heat_sec, cool_sec, humidity, dt, mass=None, solar=None, wind=None):
    """The terms' features for one interval starting at dt, or None if one
    needs humidity, solar (irradiance, W/m²) or wind (mph) and there is none.
    With gain_night among the terms, the hourly gains are 0 by night. k_mass's
    is mass − indoor (0 without a mass)."""
    if ((humidity is None and "beta_humidity" in terms) or (solar is None and SOLAR_TERMS & set(terms))
            or (wind is None and WIND_TERMS & set(terms))):
        return None
    sw, w = (solar or 0.0) / 1000, wind or 0.0
    night_gain = "gain_night" in terms and not is_daytime(dt)
    return [(0.0 if mass is None else mass - indoor) if t == "k_mass"
            else 0.0 if night_gain and t in HOURLY_GAINS
            else TERMS[t](indoor, outdoor, heat_sec, cool_sec, humidity, dt, sw, w)
            for t in terms]


def mass_step(mass, indoor):
    """The thermal mass's temperature after one interval with the house at
    indoor."""
    return mass + (indoor - mass) / (12 * MASS_TAU)


MASS_GAP = timedelta(hours=6)  # longest gap in the indoor temperatures to carry the mass across


def masses(rows):
    """The thermal mass's temperature at each row, following the indoor
    temperatures in the data. Across a gap in them of up to MASS_GAP it follows
    the indoor temperature interpolated between the readings either side;
    after a longer one it starts again at the indoor temperature."""
    out = []
    for i, r in enumerate(rows):
        gap = r["dt"] - rows[i - 1]["dt"] if i else None
        if gap is None or gap > MASS_GAP:
            m = r["indoor"]
        else:
            a, b, n = rows[i - 1]["indoor"], r["indoor"], max(1, round(gap.total_seconds() / 300))
            for k in range(n):
                m = mass_step(m, a + (b - a) * k / n)
        out.append(m)
    return out


def covers(model, regime, dt):
    """Whether the model can step this regime from dt: it was fitted, and for
    windows open at night, the fit had open nights (a vent model covers them
    as it does days)."""
    if model[regime] is None:
        return False
    return regime == "closed" or is_daytime(dt) or model.get("open_night", 0) > 0 or "vent" in model


def can_step(model, row):
    """Whether the model can step a report row: covers() its window state, and
    for a vent model with the windows open, the row says how many were."""
    return covers(model, row["window"], row["dt"]) and not (
        "vent" in model and row["window"] == "open" and row.get("open_windows") is None)


_regimes = {}  # (id(closed coeffs), windows open): (closed coeffs, open coeffs)


def open_coeffs(closed, vent, n):
    """The closed regime's coefficients with ventilation through n windows
    added to its drift toward outdoors."""
    c = dict(closed)
    for k in [k for k in ("alpha", "alpha_day", "alpha_night") if k in closed] or ["alpha"]:
        c[k] = c.get(k, 0.0) + vent * n
    return c


def regime(model, window, n=None):
    """A regime's coefficients: closed, or open with n windows open (a vent
    model; n None, or another model, is model["open"]). The same n gives the
    same dict, so step() compiles it once."""
    if window == "closed" or n is None or "vent" not in model:
        return model[window]
    key = (id(model["closed"]), round(n, 1))
    entry = _regimes.get(key)
    if entry is None or entry[0] is not model["closed"]:
        entry = _regimes[key] = (model["closed"], open_coeffs(model["closed"], model["vent"]["vent_window"], round(n, 1)))
    return entry[1]


def open_at(model, dt):
    """The open regime's coefficients for a plan with the windows open at dt:
    the window set it opens then (common.planned_windows)."""
    return regime(model, "open", planned_windows(dt) if dt is not None else None)


_compiled = {}  # id(coeffs): (coeffs, step function), keeping coeffs alive so ids stay unique


def _compile(c):
    """One regime's coefficients as a fast step function: the same sum as
    features() times the coefficients, without a call per term."""
    g = lambda k: c.get(k, 0.0)
    alpha, alpha_day, alpha_night, alpha_outdoor = g("alpha"), g("alpha_day"), g("alpha_night"), g("alpha_outdoor")
    beta_heat, beta_cool, gamma_cool, gain, beta_humidity, k_mass = (
        g("beta_heat"), g("beta_cool"), g("gamma_cool"), g("gain"), g("beta_humidity"), g("k_mass"))
    gain_night = c.get("gain_night")
    solar_am, solar_pm, wind_vent = g("solar_am"), g("solar_pm"), g("wind_vent")
    hourly = [g(name) for name in HOURS]
    hourly_cos = [g(name) for name in COS_HOURS]
    hourly_sin = [g(name) for name in SIN_HOURS]
    seasonal = any(hourly_cos) or any(hourly_sin)
    fitted = [c[name] for name in HOURS if name in c]
    mean_hourly = sum(fitted) / len(fitted) if fitted else 0.0

    def f(i, o, h, cs, rh, dt, m, sw, w):
        day = dt is None or is_daytime(dt)
        v = (alpha + (alpha_day if day else alpha_night) + alpha_outdoor * o + wind_vent * w) * (o - i)
        if sw:
            v += (solar_am if dt is None or dt.hour < 12 else solar_pm) * sw
        v += beta_heat * h + beta_cool * cs + gamma_cool * cs * o + gain
        if dt is None:
            v += mean_hourly
        elif gain_night is not None and not day:
            v += gain_night
        else:
            v += hourly[dt.hour]
            if seasonal:
                a = year_angle(dt)
                v += hourly_cos[dt.hour] * math.cos(a) + hourly_sin[dt.hour] * math.sin(a)
        if beta_humidity:
            v += beta_humidity * rh
        if k_mass and m is not None:
            v += k_mass * (m - i)
        return v
    return f


def step(coeffs, indoor, outdoor, heat_sec, cool_sec, humidity=None, dt=None, mass=None, solar=None, wind=None):
    """The change in indoor temperature over one 5-minute interval starting at
    dt, from one regime's coefficients, with the thermal mass at `mass`
    (without one, as if it were at indoor), irradiance `solar` (W/m²) and
    wind (mph), each none if None. Without dt, it's a daytime interval with
    the average of the hourly gains over the day and the year."""
    entry = _compiled.get(id(coeffs))
    if entry is None or entry[0] is not coeffs:
        entry = _compiled[id(coeffs)] = (coeffs, _compile(coeffs))
    return entry[1](indoor, outdoor, heat_sec, cool_sec, humidity, dt, mass, (solar or 0.0) / 1000, wind or 0.0)


def intervals(rows):
    """Consecutive rows 5 minutes apart, as (row, next row)."""
    return [(r0, r1) for r0, r1 in zip(rows, rows[1:])
            if 250 <= (r1["dt"] - r0["dt"]).total_seconds() <= 350]


def runs(rows, need_humidity=False, need=()):
    """For each row, how many consecutive 5-minute steps follow it (with
    humidity present at each, if need_humidity, and each field in need)."""
    run = [0] * len(rows)
    for i in range(len(rows) - 2, -1, -1):
        gap = (rows[i + 1]["dt"] - rows[i]["dt"]).total_seconds()
        if (250 <= gap <= 350 and (rows[i]["humidity"] is not None or not need_humidity)
                and all(rows[i].get(f) is not None for f in need)):
            run[i] = run[i + 1] + 1
    return run


def fit_regime(pairs, terms, mass):
    """Coefficients for one regime, plus n and the per-interval R². Terms whose
    feature is always zero in this regime are left out. mass maps id(row) to
    the thermal mass's temperature there (masses())."""
    X, y = [], []
    for r0, r1 in pairs:
        f = features(terms, r0["indoor"], r0["outdoor"], r0["heat_sec"], r0["cool_sec"], r0["humidity"], r0["dt"],
                     mass[id(r0)], r0.get("solar"), r0.get("wind"))
        if f is not None:
            X.append(f)
            y.append(r1["indoor"] - r0["indoor"])
    if len(y) < 20:
        return None
    X, y = np.array(X), np.array(y)
    seen = np.any(X != 0, axis=0)
    terms, X = [t for t, s in zip(terms, seen) if s], X[:, seen]
    c, _, _, _ = lstsq(X, y, rcond=None)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum((y - X @ c) ** 2) / ss_tot if ss_tot > 0 else 0.0
    return {**dict(zip(terms, map(float, c))), "n": len(y), "r2": float(r2)}


def open_night_pairs(pairs):
    """The intervals with the windows open at night."""
    return [p for p in pairs if p[0]["window"] == "open" and not is_daytime(p[0]["dt"])]


VENT_MIN = 144  # recorded windows-open intervals (12 hours) before the open regime is fitted as vent


def fit_vent(pairs, closed, mass):
    """vent_window for the recorded open intervals, on top of the closed
    regime's step, plus n and the per-interval R² of what's left."""
    X, y = [], []
    for r0, r1 in pairs:
        base = step(closed, r0["indoor"], r0["outdoor"], r0["heat_sec"], r0["cool_sec"], r0["humidity"], r0["dt"],
                    mass[id(r0)], r0.get("solar"), r0.get("wind"))
        X.append(r0["open_windows"] * (r0["outdoor"] - r0["indoor"]))
        y.append(r1["indoor"] - r0["indoor"] - base)
    X, y = np.array(X), np.array(y)
    c = float(X @ y / (X @ X)) if X @ X > 0 else 0.0
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {"vent_window": c, "n": len(y), "r2": float(1 - np.sum((y - c * X) ** 2) / ss_tot) if ss_tot > 0 else 0.0}


def fit(rows, form):
    """The model of the given form fitted to rows: {"form", "open", "closed",
    "open_range", "open_night"}, a regime None if it has too little data,
    open_range the [low, high] outdoor-minus-indoor °F the windows-open data
    covers, and open_night the intervals of open nights fitted: 0 if there
    were fewer than MIN_OPEN_NIGHT, which are then left out. With VENT_MIN
    recorded open intervals, "vent" ({"vent_window", "n", "r2"}) and
    "open_windows" (the day set) too, and "open" is the closed regime plus
    ventilation through that many (see the module); open_range and open_night
    are then from the recorded rows."""
    pairs = intervals(rows)
    recorded = [p for p in pairs if p[0]["window"] == "open" and p[0].get("open_windows") is not None]
    closed = None
    if len(recorded) >= VENT_MIN:
        mass = {id(r): m for r, m in zip(rows, masses(rows))}
        closed = fit_regime([p for p in pairs if p[0]["window"] == "closed"], regime_terms(form, "closed"), mass)
    if closed is not None:
        vent = fit_vent(recorded, closed, mass)
        n = window_set("day")
        model = {"form": form, "closed": closed, "vent": vent, "open_windows": n,
                 "open": {**open_coeffs(closed, vent["vent_window"], n), "n": vent["n"], "r2": vent["r2"]}}
        gaps = [r0["outdoor"] - r0["indoor"] for r0, _ in recorded]
        model["open_range"] = [float(v) for v in np.percentile(gaps, [5, 95])]
        model["open_night"] = sum(not is_daytime(r0["dt"]) for r0, _ in recorded)
        return model
    night = open_night_pairs(pairs)
    if len(night) < MIN_OPEN_NIGHT:
        skip = {id(p[0]) for p in night}
        pairs = [p for p in pairs if id(p[0]) not in skip]
        night = []
    mass = {id(r): m for r, m in zip(rows, masses(rows))}
    model = {"form": form,
             **{w: fit_regime([p for p in pairs if p[0]["window"] == w], regime_terms(form, w), mass)
                for w in REGIMES}}
    gaps = [r0["outdoor"] - r0["indoor"] for r0, _ in pairs if r0["window"] == "open"]
    model["open_range"] = [float(v) for v in np.percentile(gaps, [5, 95])] if gaps else None
    model["open_night"] = len(night)
    return model


def recover(coeffs, indoor, outdoor, setpoint, mode, humidity=None, max_steps=200):
    """Run the heat or AC flat out (300 s per interval) from `indoor` until it
    reaches `setpoint`, with the windows closed and outdoor temperature fixed.
    Returns (steps, HVAC seconds), or None if it doesn't get there in
    max_steps."""
    heat_s, cool_s = (300.0, 0.0) if mode == "heat" else (0.0, 300.0)
    t = indoor
    for n in range(1, max_steps + 1):
        t += step(coeffs, t, outdoor, heat_s, cool_s, humidity)
        if (mode == "cool" and t <= setpoint) or (mode == "heat" and t >= setpoint):
            return n, n * 300
    return None
