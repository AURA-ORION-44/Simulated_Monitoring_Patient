# Physiological signal simulators: data export

🇫🇷 [Français](SIMULATEURS.md) | 🇬🇧 English

This folder contains four synthetic physiological signal simulators.
Each one can be used in two ways:

1. through an interactive matplotlib window (sliders, presets, buttons);
2. directly from Python, through generation and streaming-export functions.

The monitor `monitor.py` puts the four windows in a single one: one button per signal
(ECG, SpO2, ABP, CO2), one interface shown at a time (see `README.md`).

| File | Signal | Short name |
|---|---|---|
| `capnography.py` | Capnogram (exhaled CO2) | `capno` |
| `pression_arterielle.py` | Invasive arterial blood pressure (ABP) | `abp` |
| `spo2.py` | Pulse oximetry (plethysmogram + SpO2) | `spo2` |
| `ecg.py` | Electrocardiogram (ECGSYN) | `ecg` |
| `stream_export.py` | Streaming (real-time) export shared by the four signals | — |
| `monitor.py` | Monitor: the four interfaces in a single window | — |

---

## 1. Requirements

- [uv](https://docs.astral.sh/uv/): installs Python 3.13 and the dependencies (`numpy`, `scipy`,
  `matplotlib`, see `pyproject.toml`):

```bash
uv sync
```

---

## 2. Local use (matplotlib window)

```bash
uv run python monitor.py        # the four signals in a single window
uv run python capnography.py    # or pression_arterielle.py, spo2.py, ecg.py: one signal
```

Buttons available in every window:

| Button | Purpose |
|---|---|
| **Start export / Stop export** | Starts / stops the real-time streaming export of the curve |
| **Hide points / Show points** | Hides or shows the curve's control points (and their legend) |
| **Reset** | Resets every slider to its initial value |
| **New beats / New breaths** | Generates a new random curve with the same parameters |
| *Clinical presets* | Applies typical parameters for a clinical situation |

The ECG window has its own buttons: **+ Add wave**, **- Remove wave**, **Hide points**, **Reset**, **Start export**
and the *Clinical presets* (Healthy heart, Atrial fibrillation, Ventricular fibrillation,
Tachycardia, Myocardial infarction (STEMI), Stroke (AVC)); **Reset** goes back to Healthy heart.

### The "Start export" button

One click creates a timestamped file in the `exports/` folder and **deletes older stream files
of the same type** (files of the other signals are kept)
(created automatically **in the folder the script is launched from**):

```
exports/capnography_stream_20261201_142530.jsonl
```

While the export runs, the curve is "played" in real time: every 100 ms, the samples whose
time has elapsed are appended to the file. The file therefore grows over time, like a
monitor's data stream. Clicking again ("Stop export") or closing the window stops it:
**it never stops on its own**.

While recording, the button turns **red** ("Stop export") and the window shows
`● REC mm:ss (N lines)` every second. When stopped, it shows the recorded duration,
the number of lines and the file path.

- If you move a slider (or use a preset, Reset, New beats…) during the export, the rest of the
  stream uses the new parameters right away; time keeps increasing normally.
- The curve is generated in 20 s chunks (`CHUNK_SECONDS` in `stream_export.py`),
  each with a new random seed.
- The ECG export follows the window's waves, including those added with "+ Add wave",
  and the file contains every parameter used ("parameters" lines, see section 3).

---

## 3. Export format: JSON Lines (`.jsonl`)

One JSON object **per line**, one line per sample (plus, for ECG, "parameters" lines, see
below). Each line is valid JSON on its own, so the
file can be read while it is still being written (which a single big JSON array does not allow).

```json
{"type": "capnography", "time": "2026-12-01T10:35:23.840", "value": 38.009, "etco2": 37.7, "rr": 15.2, "mark": "EtCO2"}
{"type": "capnography", "time": "2026-12-01T10:35:23.850", "value": 37.120, "etco2": 37.7, "rr": 15.2, "mark": null}
```

| Field | Content |
|---|---|
| `type` | `ecg`, `spo2`, `capnography` or `pression_arterielle` |
| `time` | real date and time of the sample (ISO 8601, to the millisecond): time of the "Start export" click + time elapsed on the curve |
| `value` | value of the curve at that moment (see table below) |
| monitor readings | the numbers a patient monitor displays (see table below) |
| `mark` | name of the control point at that moment, `null` otherwise |

| `type` | `value` | Monitor readings | Updated at every | Markers (`mark`) |
|---|---|---|---|---|
| `ecg` | ECG (mV) | `hr` (/min), `rr_ms` (ms), `rr_cv`, `st` (mV), `qt`, `qtc` (ms), `rhythm`, `level`, `alarms` (see below) | R peak (every second if there is no R wave, e.g. ventricular fibrillation) | wave names of the preset: P, Q, R, S, T (+ ST, U… depending on the preset or added waves); none in ventricular fibrillation |
| `capnography` | CO2 (mmHg) | `etco2` (mmHg), `rr` (/min) | EtCO2 point (end of expiration) | Phase II start, Phase III start, EtCO2, Baseline |
| `pression_arterielle` | pressure (mmHg) | `sys`, `dia`, `map`, `pp` (mmHg), `hr` (/min), `ppv` (%), `alarm` (see below) | beat foot | Systolic peak, Dicrotic notch, Dicrotic wave, Diastolic (foot) |
| `spo2` | plethysmogram (% of DC) | `spo2` (%), `pr` (/min), `pi`, `pvi` (%), `alarm` (see below); plus `sao2` (true, %), `red`, `ir` | pulse foot | Foot, Systolic peak, Dicrotic notch, Diastolic peak |

The readings behave like on a real monitor:
- they are measured over the last seconds of curve already elapsed (10 s; 20 s for
  capnography), never on the future;
- they are updated once per beat / breath, and stay constant between two updates;
- they are `null` only at the very start of the export, before the first measurement
  (e.g. `etco2`, `rr` during the first breaths).

### ECG "parameters" lines

The ECG file contains every parameter used to generate the curve: a line with
`"record": "parameters"` is written when the export starts, then at every change
(slider, preset, + Add wave / - Remove wave, Reset), just before the first sample
generated with the new parameters. Sample lines have no `record` field.

```json
{"type": "ecg", "time": "2026-12-04T09:30:29.228", "record": "parameters", "preset": "Healthy heart", "kind": "sinus", "sfecg": 256, "sfint": 512, "hrmean": 70.0, "hrstd": 1.0, "lfhfratio": 0.6, "rrjitter": 0.0, "fwave": 0.0, "anoise": 0.0, "waves": [{"name": "P", "ti": -70.0, "ai": 1.2, "bi": 0.25}, ...], "units": {"value": "mV", ...}}
```

| Field | Content |
|---|---|
| `time` | moment from which these parameters apply |
| `preset` | last preset chosen (sliders may have been changed since: the exact values are in the other fields) |
| `kind` | `sinus` (organized rhythm, ECGSYN) or `vf` (ventricular fibrillation) |
| `sfecg`, `sfint` | sampling frequency of the curve / internal (Hz) |
| `hrmean`, `hrstd`, `lfhfratio` | mean heart rate (/min), its standard deviation, LF/HF ratio |
| `rrjitter`, `fwave`, `anoise` | RR irregularity, fibrillation wave amplitude (mV), noise |
| `waves` | active waves: `name`, position `ti` (degrees), amplitude `ai`, width `bi` |
| `units` | units of the columns |

### ECG readings

| Field | Meaning | Normal values (adult) |
|---|---|---|
| `hr` | heart rate (/min) | 60–100 |
| `rr_ms` | mean interval between two R peaks (ms) | 600–1000 |
| `rr_cv` | RR irregularity: standard deviation / mean | < 0.10 |
| `st` | ST-segment level (mV), 40 ms after the S wave (80 ms after R if there is no S), relative to the PR segment | between −0.1 and +0.1 |
| `qt` | Q onset → T end (ms), tangent method | depends on HR |
| `qtc` | corrected QT (Bazett, QT / √RR) (ms) | < 450 (M), < 470 (F) |
| `rhythm` | `SINUS RHYTHM`, `SINUS TACHYCARDIA` / `TACHYCARDIA` (> 100), `SINUS BRADYCARDIA` / `BRADYCARDIA` (< 60), `ATRIAL FIBRILLATION` (irregular RR without P wave), `IRREGULAR RHYTHM`, `VENTRICULAR FIBRILLATION`, `ANALYSING...` (fewer than two R peaks yet) | — |
| `level` | `ok`, `warning` or `critical` | `ok` |
| `alarms` | list: `ST ELEVATION` (ST ≥ 0.20 mV, critical), `ST DEPRESSION` (ST ≤ −0.15 mV), `LONG QT` (QTc > 480 ms; critical > 500), `NO ORGANIZED RHYTHM` (ventricular fibrillation) | `[]` |

Measurements: median over the beats of the last 10 seconds. A measurement that is impossible
(wave missing from the preset, e.g. no P wave) is `null`. These are measurements **of the
simulated curve**; the thresholds are in the `ecg_readings` function of `ecg.py`.

### Arterial pressure and SpO2 readings

| Field | Meaning | Normal values (adult) |
|---|---|---|
| `sys` / `dia` | systolic / diastolic pressure (mmHg) | 90–140 / 60–90 |
| `map` | mean arterial pressure (mmHg) | 70–105 (≥ 65 to perfuse the organs) |
| `pp` | pulse pressure = sys − dia (mmHg): narrow (shock, aortic stenosis), wide (aortic regurgitation) | 30–60 |
| `ppv` | respiratory pulse pressure variation (%): > 13 % = likely fluid responsive | < 13 |
| `spo2` | saturation displayed by the oximeter (%) | 95–100 |
| `pr` | pulse rate (/min) | 60–100 |
| `pi` | perfusion index (%) | 0.3–10 |
| `pvi` | Pleth Variability Index, respiratory variation of PI (%): > 14 % = likely fluid responsive | < 14 |
| `sao2` | true saturation (simulator reference, not shown by a real monitor) | — |
| `red`, `ir` | raw red / infrared light intensities (for research) | — |

`alarm` is `null` or the reasons separated by `; `:
- arterial pressure: SYS < 90 or > 160, MAP < 65, HR < 50 or > 120
  (limits `SYS_LOW`, `SYS_HIGH`, `MAP_LOW`, `HR_LOW`, `HR_HIGH` at the top of `pression_arterielle.py`);
- SpO2: SpO2 < 90, pulse < 50 or > 120, PI < 0.3 (perfusion too low)
  (limits `SPO2_LOW`, `PR_LOW`, `PR_HIGH`, `PI_LOW` at the top of `spo2.py`).

As on a real oximeter, the SpO2 alarm uses the **displayed** SpO2: with CO poisoning, SpO2
stays normal while the true `sao2` is low, and no alarm is raised.

Reading the file in Python:

```python
import json
with open("exports/ecg_stream_20261201_142530.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

from datetime import datetime
instant = datetime.fromisoformat(rows[0]["time"])     # text -> Python date and time
```

---

## 4. Python use (no GUI)

`capnography.py`, `pression_arterielle.py` and `spo2.py` expose the same functions
(capnography example; for ECG, see below):

```python
from capnography import generate_capno, stream_chunk, DEFAULT_PARAMS
from stream_export import StreamExporter

data = generate_capno({"rr_resp": 20, "etco2": 45})   # partial parameters are accepted
print(data["readings"])                               # {'etco2': ..., 'rr': ...}

# Streaming export without a window: call tick() regularly
exporter = StreamExporter("capnography", lambda d, k: stream_chunk(DEFAULT_PARAMS, d, k))
exporter.start()      # creates the .jsonl file
exporter.tick()       # writes the samples elapsed since start()
exporter.stop()
```

| Function / constant | Purpose |
|---|---|
| `generate_xxx(params)` | Parameters → data dictionary (`time_to_draw` window) |
| `stream_chunk(params, duration, k)` | `duration`-second chunk for the streaming export (seed `seed + k`) |
| `DEFAULT_PARAMS` | Default value of every parameter |
| `PARAM_SPECS` | Label, minimum and maximum of each adjustable parameter |
| `PRESETS` | Predefined clinical situations |

`xxx` = `capno`, `abp` or `spo2`. The streaming export itself lives in `stream_export.py`.

The ECG works with presets:

```python
import numpy as np
from ecg import PRESETS, preset_params, ecg_from_preset, ecg_readings

s, peaks = ecg_from_preset("Atrial fibrillation", duration=10)   # hrmean=..., etc. to override
t = np.arange(len(s)) / 256
names = [w[0] for w in preset_params("Atrial fibrillation")["waves"]]
print(ecg_readings(t, np.asarray(s), np.asarray(peaks).astype(int), 10, names))
```

| Function / constant (`ecg.py`) | Purpose |
|---|---|
| `PRESETS`, `preset_params(name)` | Clinical presets; full parameters of a preset |
| `ecg_from_preset(name, sfecg, duration, **overrides)` | ECG curve of a preset → `(s, peaks)` |
| `ecg_readings(t, s, peaks, window, names, kind)` | Monitor readings (see "ECG readings") |
| `ecg_stream_chunk(params, waves, duration)` | Curve chunk for the streaming export |

**Good to know:**
- An unknown or out-of-range parameter raises a `ValueError`.
- Same parameters (including `seed`) → **same curve**. For a new random curve, change `seed`
  (except ECG: every call gives a new random curve).
- ABP: `sys` must be greater than `dia`.

---

## 5. Known limitations

- Between two 20 s chunks (and when a slider is moved during the export), the curve restarts
  from a new beat / cycle, so there may be a small jump in value at that moment.
- SpO2: the desaturation (`desat_t`) repeats in every 20 s chunk it falls into.
- The ECG window has no New beats button.
- The windows and the monitor need a display.
