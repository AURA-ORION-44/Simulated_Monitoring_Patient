# Simulated Monitoring Patient

## Multi-parameter monitor

A desktop window with four buttons: ECG, SpO2, arterial blood pressure (ABP) and CO2 (capnography).
Each button shows, in the same window, the full matplotlib interface of that simulator
(sliders, presets, Reset, export, Hide points...). Only one interface is shown at a time.

### Requirements

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.13 and the dependencies)

### Run

From the project folder:

```bash
uv sync                      # first time only: install the dependencies
uv run python monitor.py     # open the monitor window
```

Click a button to show its interface. Close the window to quit
(an export in progress is stopped when you switch interface or quit).

Each simulator can still be run alone in its own window:

```bash
uv run python ecg.py
uv run python spo2.py
uv run python pression_arterielle.py
uv run python capnography.py
```

### Files

- `monitor.py`: the monitor window (Tkinter), shows `interactive_ecg`, `interactive_spo2`,
  `interactive_abp` or `interactive_capno` in the window
- `ecg.py`, `spo2.py`, `pression_arterielle.py`, `capnography.py`: the simulators
  (see `SIMULATEURS.md`)

## ecgsyn-python [![](https://img.shields.io/appveyor/ci/gruntjs/grunt.svg)](https://github.com/lingfliu/ecgsyn-python)

A python implementation of ecgsyn from lingfliu


## Original reference: 

[ECGSYN: A realistic ECG waveform generator](https://www.physionet.org/physiotools/ecgsyn/)

## Implemented with:
- python: 3.6
- numpy: 1.15
- scipy: 1.10

## Modifications: 

- replaced ide45 with ideint
- converted indice from matlab format (starting from 1) to python form (starting from 0)

## Usage: 

To generate by default parameters, simply run:

```python
(sig, idx) = ecgsyn()
```

where sig is the generated ECG sequences, and idx is the PQRST peak indice sequence marked as [0,1,2,3,4] respectively (-1 for others).



