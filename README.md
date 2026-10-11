# house-thermal

A thermal model of a house, fitted to an ecobee thermostat's 5-minute history:
how fast it gains and loses heat with the windows open and closed, and what the
HVAC does about it. From the model: when the windows should have been open on
past days, and, with a forecast, when to open and close them today.

It reads ecobee's own report, the CSV from **Download Data** on ecobee.com
(HomeIQ → System Monitor → Download Data). No API keys; your data and settings
stay out of the repo.

It assumes a house with single-stage central heating and AC, whose windows you
open with the system off (see Configuration and Known limitations).

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp config.example.toml config.toml        # then edit it; see below
```

Python 3.12 or later.

## Data

ecobee's download covers about a month per file. Put every file you download in
`data/` (`reports` in the config); downloads may overlap. Each script reads
them all and merges them in memory: by column name, since ecobee adds columns
over time, with rows that appear in more than one file merged into one. ecobee
sometimes skips an hour or two of outdoor temperature; gaps up to 3 hours are
interpolated, so the day they fall in isn't lost.

```bash
python -m validate.reports   # what's there: coverage, gaps, overlaps that disagree, implausible values
```

`data/` and every `*.csv` are git-ignored.

## Configuration

`config.toml` holds everything specific to one house; `config.example.toml`
documents each setting. The one assumption to know about: **the analysis takes
System Setting "off" during the day to mean the windows are open**, i.e. that
you turn the system off when you open them. Outside `day_start`..`day_end` the
windows are taken as closed (i.e. the windows are assumed closed overnight).

Where that's wrong, or the report is, say what the house was doing in
`[[overrides]]`: a start and end (dates, or times), and `windows = "open"` or
`"closed"`, `hvac = "off"`, or both. An override beats both the System Setting
and the overnight default. Use `windows = "closed"` for days away with the
system off. Use `hvac = "off"` when the HVAC breaks while the thermostat keeps
calling for it (a dead blower, say): the report still shows it running, and the
model takes the runtime there as 0, so the house's drift with nothing running
is fitted, not counted as the AC or furnace losing. A long stretch of that, with
the windows closed, is data the model rarely gets. `hindsight.py` leaves out
days an override covers, unless it says only `windows = "open"`.

**Windows open at night** (after `day_end`) are recorded one of two ways:

- Set `off_means_open_at_night_from` to the date you start opening them in the
  evening. From then on, System Setting "off" means open at night too, so turn
  the system off when you open them, as by day. Nights away with the system
  off then need `windows = "closed"` overrides.
- Or give each such night its own `[[overrides]]` with `windows = "open"`.

Once there are at least 6 hours of them, `model.py` fits how the house drifts
with the windows open at night (it says how many it had), and the plans can
keep the windows open after `day_end`, until `bedtime` or overnight.
`hindsight.py` replays those nights. Until then, the model covers open windows
by day only: plans close them at `day_end`, and `hindsight.py` leaves days
with open-night overrides out.

The model has one heating and one cooling term, read from the runtime columns
in `[columns]` (stage 1 by default). The outdoor temperatures `model.py`'s
tables cover come from the data: the year's range, and the range when the AC
and the heat actually run.

The indoor temperature throughout is the report's Current Temp plus its DM
Offset (blank counts as 0): the blend of sensors the thermostat measures.
Current Temp is that blend with ecobee's humidity-based offset taken off, which
can reach several °F on a humid morning and which no
room sensor sees. With it added back, the indoor temperature always lies
within the room sensors' range; Current Temp alone often doesn't. On
windows-open mornings, when humidity rises and the offset with it, Current Temp
had the model learning large early-morning gains that weren't there.
The thermostat still controls to Current Temp, so with the windows closed it
holds the measured temperature at the setpoint plus the offset; the
simulations assume no offset (with the AC on it's usually small, though not
always). Individual remote sensors' columns aren't used.
Adding them to the model explained nothing it didn't already (each room added
almost nothing to R²), since the HVAC responds to the blend, not to any one room.

The models are fitted to all the downloads, as one house. If the building
changed (insulation, new windows), give the scripts a directory holding only
the downloads since, and to compare, run them on each period's directory.

## Running it

From the repo root, with the virtualenv active (`source .venv/bin/activate`, or
`activate.fish` in fish), or with `.venv/bin/python` in place of `python`:

```bash
python -m validate.reports              # check the downloads
python model.py                         # fit the model, write model.json, print the analysis
python -m validate.horizon              # check the model tracks the house
python hindsight.py                     # every past day: when the windows should have been open
python predict.py forecast.json --indoor 72   # today, from a saved forecast
```

`model.py` must run first: `hindsight.py` and `predict.py` read the
`model.json` it writes. Run it again after adding downloads.

Each script reads the downloads in the config's `reports` directory, or the
directory or file given as its first argument. Some options:

```bash
python model.py other/                  # another directory of downloads
python model.py --form outdoor+gain     # a different set of model terms (see The model)
python hindsight.py --since 2024-07-01  # only days from then on
python predict.py forecast.json --indoor 74 --windows open
python predict.py forecast.json --indoor 72 --model ncep_nbm_conus   # a forecast with several models
python predict.py forecast.json --indoor 72 --now "2024-07-15 06:00" # plan as if it were then
python predict.py forecast.json --indoor 72 --try 09:00-13:00   # what having them open 9am–1pm would cost
python predict.py forecast.json --indoor 74 --windows open --sweep   # what closing them earlier or later would mean
```

## Scripts

| Script | What it does |
| --- | --- |
| `model.py` | Fits the model, prints its coefficients and what they mean in °F per hour (drift with the windows open and closed, gains by hour and through the year, furnace and AC output), and writes it to `model.json`. `--form` picks the model's terms. |
| `hindsight.py` | Each past day replayed with the model: HVAC runtime with the windows as you had them, against the best time to have opened and closed them. `--since DATE` limits the days. |
| `predict.py` | The same from now to the next `day_start`, then the day after, from a forecast file: for each, one line saying what to do ("Keep the windows closed", "Open the windows at 5:45am, and close them at 9:15am. Open them again at 8pm, and leave them open overnight", ...), then each hour the windows could change, each hour they're open overnight, and each hour the HVAC runs, with the outdoor temperature, the house under that plan, the minutes of heating or AC to the next hour, and why the windows are open or closed then. The second plan starts from the house, and the windows, as the first leaves them. `--try 09:00-13:00` also runs the windows open for that stretch whatever it does to the house, with the HVAC time against keeping them closed and against the plan, how warm or cool the house gets, and its own hourly table. `--sweep` weighs closing the windows earlier or later (below). |

Both choose plans the way you would: up to two open stretches a day, the
first by day and the second opening at least an hour after the first closes,
up to `bedtime` (so the windows can close for the heat of the afternoon and
open again after it, until bedtime or overnight); no opening or closing
between `bedtime` and `day_start`, so a plan that would need the windows
closed overnight is out; open only while that's harmless (outdoor-minus-indoor within what the
windows-open data covers, and the next 5 minutes with them open wouldn't take
the house out of the comfort range, so pre-cooling on a summer morning is
fine), and among plans within `open_windows_worth` HVAC minutes of the
cheapest, open longest.

`hindsight.py` replays each day with the setpoints in your config
(`[setpoints]` and `day_start`..`day_end`), not the ones your thermostat's
comfort-setting schedule actually used. On days your schedule differed, e.g. a
daytime comfort setting with much wider setpoints than `day_heat`..`day_cool`,
Model: yours and Model: best replay a different day from the one you had, and
Actual can be far from Model: yours. This affects the replay only: the model
is fitted on the real runtime, whatever the setpoints were.

`predict.py` reads an hourly forecast from [Open-Meteo](https://open-meteo.com/),
which is free and needs no API key, saved as the API returns it:

```bash
curl "https://api.open-meteo.com/v1/forecast?latitude=<lat>&longitude=<lon>&hourly=temperature_2m&temperature_unit=fahrenheit&timezone=auto&forecast_days=2" > forecast.json
```

It reads `hourly.time` and `hourly.temperature_2m`, in °C or °F, with ISO or
unix times. With `timezone=auto` the times are in the house's zone; without,
they're taken as UTC and converted to the computer's local time. A request for
several models (`models=...`) returns `temperature_2m_<model>` instead; pick one
with `--model`. The house now comes from the command line: `--indoor` (required),
the measured temperature rather than the thermostat's humidity-adjusted display
(in an ecobee download, Current Temp plus DM Offset; the display is close
enough if that's all you have), and
`--windows` (default closed).

`--sweep` is for deciding when to close the windows. For each day planned, it
opens them once and closes them at each quarter hour, with them staying open
whatever it does to the house in between:

- With the windows open now, from now: the choice is just when to close.
- Otherwise, from the earliest they can open (`day_start`, or now), and again
  from the plan's opening time if that's later.

For each closing time it shows the house's coolest and warmest, how long it
spends in each temperature band (`[comfort] bands`, to the degree as the
thermostat shows it), a discomfort score, and the HVAC time to the next
`day_start`. "vs above" is the HVAC time that closing at that time saves or
costs against the row above it. The discomfort score counts the hours outside the comfort range, each
weighted by the square of how far outside: 4 hours at 1°F too warm count 4, and 30
minutes at 10°F too warm count 50, so a short time far too warm outweighs a long
time a little warm. It shows only the closing times that no other one beats on both HVAC time
and discomfort, leaving out any that take the house past `[comfort]
max_indoor` or `min_indoor`. It always shows keeping the windows closed (or
closing them now), and the plan's closing time. `--sweep all` shows every
quarter hour. It covers one open stretch: until the model has windows-open
nights to fit, a second stretch can only be in the afternoon, and replaying
past days shows that one hardly ever saves anything.

The scripts in `validate/` check the downloads and the model. Run them as
modules, e.g. `python -m validate.horizon`, or `python -m validate.horizon other/`
for another directory:

| Script | What it checks |
| --- | --- |
| `reports.py` | The downloads as merged: each file's dates, gaps, overlaps that disagree, empty and implausible values. |
| `horizon.py` | Each form of the model simulated 1, 3 and 6 hours ahead on days it wasn't fitted to, against the real indoor temperature and against assuming it stays put, from windows-open and closed hours, and from closed hours where the house got 3°F or more beyond a setpoint. The test of whether the model tracks the house. |

`common.py` holds what they share: the config, the report loader (blank cells
and ecobee's `-5002` "no value" are missing), and the window-state rule.
`thermal.py` is the model, and `plans.py` the window plans that `hindsight.py`
and `predict.py` simulate.

## The model

Per 5-minute interval, by default (the `seasonal+mass` form):

```
ΔT_indoor = α·(T_out − T_in) + β_heat·S_heat + β_cool·S_cool + γ_cool·S_cool·T_out + gain(hour, time of year)
            + k_mass·(T_mass − T_in)
```

with `S_heat`, `S_cool` the seconds of heating and cooling in the interval,
`gain` the heat of people, appliances and the sun, by hour of day and varying
smoothly through the year (one annual cycle per hour), and α separate by day
and by night, all fitted separately for windows open and closed. With the
windows open the system is off, so that regime has no HVAC terms.

`T_mass` is the temperature of the house's thermal mass (walls, floors,
furniture): hidden, it follows the indoor temperature with a 12-hour time
constant (`thermal.MASS_TAU`), so it's a smoothed history of the indoor
temperatures, and the fit stays least squares. It's what lets a house that
the AC has held at its setpoint all summer warm slowly on a day the system is
off, as the heat goes into the mass, and cool quickly once it's back on. Only
the windows-closed regime has the term. Open
windows at night are rare (only overrides say so), and through such a night
the outdoor-minus-indoor gap shrinks hour by hour, so gains by hour would soak
up the drift. So the open regime's nights get one gain for the whole night
instead, and a model with fewer than 6 hours of open nights leaves them out.
Other forms (`thermal.FORMS`) leave out the mass (`seasonal`), use gains by hour alone (`hourly`) or one
constant gain, let α vary with outdoor temperature, or add a humidity term;
`validate.horizon` compares them, and `model.py --form` picks one.

The gains also absorb anything regular that isn't heat: the blended
temperature can jump when the comfort setting changes and the thermostat
counts different sensors, and that shows up as a large gain at that hour.

The fit also records the range of outdoor-minus-indoor temperature the
windows-open data covers (5th to 95th percentile). Outside it the open-window
model would be extrapolating, so `hindsight.py` and `predict.py` don't keep
the windows open there. If you rarely have the windows open when it's warmer
outside than in, the model can't say what that would do, and won't recommend
it.

### Known limitations

The model assumes each second of heating or cooling moves the indoor
temperature by the same amount: one β per mode. Equipment whose output per
second varies breaks that assumption:

- **Multi-stage systems.** A two-stage furnace or compressor delivers more per
  second on stage 2. `[columns]` names one runtime column per mode, so the fit
  covers that stage only; pick the one that does most of the work.
- **Aux heat.** A heat pump's backup resistance strips (or a dual-fuel furnace)
  heat far faster than the heat pump and run in the coldest weather. Their
  runtime is in separate "Aux Heat (sec)" columns the model doesn't read, so
  heating fits are wrong for houses that rely on them.
- **Inverter (variable-speed) units.** They modulate their own output, but
  wired to a conventional thermostat they report as a fixed stage running:
  300 s of runtime could be 30% or 100% capacity. Nothing in the report shows
  the difference, and the fit simply gets worse.

Separate systems with separate thermostats (e.g. one per floor) are separate
reports; run the analysis on each. Heat moving between the zones isn't
modelled.

**Far from the setpoint.** With the windows closed the house is almost always
within a degree of the setpoint, the AC or furnace holding it there, so a
one-temperature model can't tell the house's gains from the HVAC that cancels
them: the `seasonal` form learns large steady gains even at
midnight, which offset the HVAC near the setpoint and validate well there, but
not away from it. Replayed with its actual AC runtime, a day with the house
closed and the AC off came out several degrees too hot by evening. The thermal
mass in the default `seasonal+mass` form fixes most of that (and
`validate.horizon`'s "closed, drifting" error at 6 hours falls by about a
third), but:

- `predict.py` is given only the indoor temperature now, so it starts the
  mass there, as if the house had been at that temperature for hours. After a
  day that ran hot or cold that's wrong, and `validate.horizon`'s "no
  history" row shows the cost: most of the gain on drifting hours is lost.
  `hindsight.py` and `validate.horizon` start it from the indoor temperatures
  before, so they get the whole of it.
- The windows-open regime has no mass term (fitted, it comes out small and
  negative) and keeps the old shape: a weak drift toward outdoors and about
  a steady gain whatever the outdoors, so open windows warm the house
  all day and `predict.py`'s Left open peak is always the last hour they can
  be open. Days with the system off and the windows shut, counted as open,
  would make it look like that; overrides are the fix.
