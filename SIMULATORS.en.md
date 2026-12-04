# Physiological signal simulators: data export

🇫🇷 [Français](SIMULATEURS.md) | 🇬🇧 English

This folder contains four synthetic physiological signal simulators.
Each one can be used in two ways:

1. through an interactive matplotlib window (sliders, presets, buttons);
2. directly from Python, through generation and streaming-export functions.

| File | Signal | Short name |
|---|---|---|
| `capnography.py` | Capnogram (exhaled CO2) | `capno` |
| `pression_arterielle.py` | Invasive arterial blood pressure (ABP) | `abp` |
| `spo2.py` | Pulse oximetry (plethysmogram + SpO2) | `spo2` |
| `ecg.py` | Electrocardiogram (ECGSYN) | `ecg` |
| `stream_export.py` | Streaming (real-time) export shared by the four signals | — |

---

## 1. Requirements

- Python **3.10 or later**
- Dependencies:

```
numpy
scipy
matplotlib
```

---

## 2. Local use (matplotlib window)

```bash
py capnography.py           # or pression_arterielle.py, spo2.py, ecg.py
```

Buttons available in every window:

| Button | Purpose |
|---|---|
| **Start export / Stop export** | Starts / stops the real-time streaming export of the curve |
| **Hide points / Show points** | Hides or shows the curve's control points (and their legend) |
| **Reset** | Resets every slider to its initial value |
| **New beats / New breaths** | Generates a new random curve with the same parameters |
| *Clinical presets* | Applies typical parameters for a clinical situation (not for ECG) |

The ECG window has its own buttons: **+ Add wave**, **- Remove wave**, **Reset** and **Start export**.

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
- The ECG export follows the window's waves, including those added with "+ Add wave".

---

## 3. Export format: JSON Lines (`.jsonl`)

One JSON object **per line**, one line per sample. Each line is valid JSON on its own, so the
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
| `ecg` | ECG (mV) | `hr` (/min), `rr`, `pr`, `qrs`, `qt`, `qtc` (ms), `st` (mV), `rhythm`, `alarm` (see below) | R peak | P, Q, R, S, T (+ U, V, W if added) |
| `capnography` | CO2 (mmHg) | `etco2` (mmHg), `rr` (/min) | EtCO2 point (end of expiration) | Phase II start, Phase III start, EtCO2, Baseline |
| `pression_arterielle` | pressure (mmHg) | `sys`, `dia`, `map`, `pp` (mmHg), `hr` (/min), `ppv` (%), `alarm` (see below) | beat foot | Systolic peak, Dicrotic notch, Dicrotic wave, Diastolic (foot) |
| `spo2` | plethysmogram (% of DC) | `spo2` (%), `pr` (/min), `pi`, `pvi` (%), `alarm` (see below); plus `sao2` (true, %), `red`, `ir` | pulse foot | Foot, Systolic peak, Dicrotic notch, Diastolic peak |

The readings behave like on a real monitor:
- they are measured over the last seconds of curve already elapsed (10 s; 20 s for
  capnography), never on the future;
- they are updated once per beat / breath, and stay constant between two updates;
- they are `null` only at the very start of the export, before the first measurement
  (e.g. `etco2`, `rr` during the first breaths).

### ECG readings

| Field | Meaning | Normal values (adult) |
|---|---|---|
| `hr` | heart rate (/min) | 60–100 |
| `rr` | interval between two R peaks (ms) | 600–1000 |
| `pr` | P onset → QRS onset (ms): atrioventricular conduction | 120–200 |
| `qrs` | QRS duration (ms): conduction in the ventricles | < 120 |
| `qt` | QRS onset → T end (ms) | depends on HR |
| `qtc` | corrected QT (Bazett, QT / √RR) (ms) | < 450 (M), < 470 (F) |
| `st` | ST-segment shift relative to the PR segment (mV), 60 ms after the end of QRS (40 ms if HR > 100) | between −0.1 and +0.1 |
| `rhythm` | `Sinus rhythm`, `Sinus bradycardia` (< 60), `Sinus tachycardia` (> 100), `No P wave` | — |
| `alarm` | `null` or reasons separated by `; `: HR < 50, HR > 120, QTc > 500 ms, ST beyond ±0.2 mV | — |

Measurements: QRS onset / end from the slope, P onset and T end with the tangent method
(the standard QT method), median over the complete beats of the last 10 seconds.
A measurement that is impossible (wave removed or too small) is `null`.

These are measurements **of the simulated curve**: with the default settings, the ECGSYN
model gives a slightly wide QRS at slow rates (≈ 120 ms at 60 /min) and a slight ST elevation
at fast rates (≈ 0.15 mV), because the T wave starts right after the QRS. The alarm limits can
be changed at the top of `ecg.py` (`HR_LOW`, `HR_HIGH`, `QTC_HIGH`, `ST_LIMIT`).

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

Every file exposes the same functions (capnography example):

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
| `PRESETS` | Predefined clinical situations (not for ECG) |

`xxx` = `capno`, `abp`, `spo2` or `ecg`. The streaming export itself lives in `stream_export.py`.

**Good to know:**
- An unknown or out-of-range parameter raises a `ValueError`.
- Same parameters (including `seed`) → **same curve**. For a new random curve, change `seed`.
- ABP: `sys` must be greater than `dia`.

---

## 5. Known limitations

- Between two 20 s chunks (and when a slider is moved during the export), the curve restarts
  from a new beat / cycle, so there may be a small jump in value at that moment.
- SpO2: the desaturation (`desat_t`) repeats in every 20 s chunk it falls into.
- The ECG window has no Hide points / New beats buttons.
- The matplotlib window cannot run inside Docker (no display); only the Python functions can.
