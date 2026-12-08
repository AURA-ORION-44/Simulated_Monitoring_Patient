import math

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

from ecg import rrprocess   # same RR process as the ECG (heart rate variability)
from stream_export import StreamExporter, add_stream_button, causal_readings, make_chunk, measured_only

r'''
spo2syn implementation —— synthetic pulse oximeter
(plethysmographic curve + SpO2 computation, like a finger sensor)
Written on the model of ecgsyn:

function [pleth, imarks, red, ir, spo2, sao2] = spo2syn(sfppg, N, anoise, hrmean, hrstd,
                                   lfhfratio, sao2, pi, reflect, pvi, fresp, cohb,
                                   motion, desat, desat_t, desat_dur, seed, T)

Principle of the pulse oximeter:
  The sensor sends two lights through the finger: red (660 nm) and infrared (940 nm).
  - Oxygenated hemoglobin (HbO2) absorbs little red light, deoxygenated (Hb) absorbs a lot.
  - At each beat, the volume of arterial blood increases: the light that goes through drops.
    This is the pulsatile "AC" part, on top of a constant "DC" part (tissues, venous blood).
  - The device computes the "ratio of ratios":
        R = (AC_rouge / DC_rouge) / (AC_ir / DC_ir)
    then turns it into a saturation with an empirical calibration curve:
        SpO2 ≈ 110 - 25 * R        (R ≈ 0.5 -> ~98 %,  R ≈ 1 -> ~85 %)
  Here we go the other way to generate the signals, then we do the computation again
  like a real oximeter to get the SpO2 shown.

Outputs:
pleth:    plethysmographic curve shown (% of the infrared DC), like on a monitor
imarks:   array of the same length as pleth, that marks the key points:
          0 = foot of the wave (start of the beat)
          1 = systolic peak
          2 = dicrotic notch
          3 = diastolic peak (reflected wave)
          -1 = ordinary point
red, ir:  raw light intensities received by the sensor (arbitrary units)
spo2:     SpO2 shown (%), averaged over 4 beats, NaN before the 1st result
sao2:     real arterial saturation at the finger (%), to compare

Inputs:
sfppg:    sampling frequency (Hz)
N:        number of heart beats
anoise:   uniform electronic noise (% of DC), a problem mostly when the perfusion is low
hrmean:   mean heart rate (beats/minute)
hrstd:    standard deviation of the heart rate
lfhfratio:LF/HF ratio (see rrprocess in ecg.py)
sao2:     real arterial saturation (%), normal 95~100
pi:       perfusion index = infrared AC/DC (%), normal ~1~5;
          < 0.5 = poor perfusion (cold, shock, vasoconstriction)
reflect:  relative amplitude of the diastolic (reflected) wave, bigger if the arteries are stiff
pvi:      respiratory variation of the plethysmogram amplitude (%);
          high in hypovolemia (equivalent of the PPV of the arterial pressure)
fresp:    respiratory frequency (Hz)
cohb:     carboxyhemoglobin (%); the oximeter takes it for HbO2 -> falsely normal SpO2
motion:   amplitude of the motion artifact (% of DC);
          it affects red and infrared the same way -> R goes to 1 -> SpO2 ~85 %
desat:    depth of a temporary desaturation (% points), 0 = none
desat_t:  moment of the bottom of the desaturation (s)
desat_dur:length of the desaturation (s)
seed:     random seed; once fixed, the curve does not jump when the sliders move
T:        imposed beat durations (s), e.g. the rhythm shared with the ECG and the pressure;
          None = drawn here by beat_durations (otherwise N = len(T))

Shape of a beat (sum of two gaussians, like the PQRST waves of ecgsyn):

  pleth |      1 systolic peak
        |     /\
        |    /  \ 2 notch
        |   /    \_  3 diastolic peak (often just a shoulder)
        |  /       \
        |_0         \_____0 (next beat)
        +--------------------------> t
'''


def beat_durations(N, hrmean, hrstd, lfhfratio):
    '''
    Length (s) of each beat, from the RR process of ecg.py.
    rrprocess gives an RR series sampled at 1 Hz; we read the value
    at the moment each beat starts.
    '''
    rrmean = 60 / hrmean
    Nrr = 2 ** max(2, math.ceil(np.log2(N * rrmean * 1.5 + 2)))
    rr0 = rrprocess(0.1, 0.25, 0.01, 0.01, lfhfratio, hrmean, hrstd, 1, Nrr)
    T = np.empty(N)
    t = 0.0
    for k in range(N):
        T[k] = np.interp(t, np.arange(Nrr), rr0)
        t += T[k]
    return np.clip(T, 0.25, 3.0)


def delay_beats(T, delay):
    '''
    Pulse delay (transit time from the heart): returns (T2, shift).
    T2 = T with enough beats before it (of length T[0]) to cover `delay`.
    If the first `shift` seconds of the curve generated with T2 are cut,
    beat k of T starts exactly at starts[k] + delay, and the curve
    is filled from t = 0 (no gap at the start).
    '''
    T = np.asarray(T, dtype=float)
    n_before = int(np.ceil(delay / T[0]))
    shift = n_before * T[0] - delay
    return np.concatenate((np.full(n_before, T[0]), T)), shift


def local_min(x, i0, i1):
    '''First local minimum of x in [i0, i1), or None if there is none'''
    i0 = max(i0, 1)
    i1 = min(i1, len(x) - 1)
    for i in range(i0, i1):
        if x[i] <= x[i - 1] and x[i] < x[i + 1]:
            return i
    return None


def spo2syn(sfppg=125,
            N=10,
            anoise=0,
            hrmean=75,
            hrstd=1,
            lfhfratio=0.6,
            sao2=98,
            pi=3.0,
            reflect=0.5,
            pvi=5,
            fresp=0.2,
            cohb=0,
            motion=0,
            desat=0,
            desat_t=40,
            desat_dur=40,
            seed=None,
            T=None):

    if seed is not None:
        np.random.seed(seed)    # rrprocess and the noise use np.random
    N = int(N)

    # ---------- 1. Length of each beat ----------
    if T is None:
        T = beat_durations(N, hrmean, hrstd, lfhfratio)
    else:
        T = np.asarray(T, dtype=float)      # shared rhythm, given by the caller
        N = len(T)
    starts = np.concatenate(([0.0], np.cumsum(T)[:-1]))

    n = int(np.floor(np.sum(T) * sfppg))
    t = np.arange(n) / sfppg

    # ---------- 2. "Clean" pulse wave: two gaussians per beat ----------
    # The positions and widths change with sqrt(RR), like the systole in ecgsyn.
    # The systolic wave is asymmetric: fast rise (width 0.05), slow fall (0.10).
    def gauss(tb, mu, s_up, s_down):
        s = np.where(tb < mu, s_up, s_down)
        return np.exp(-0.5 * ((tb - mu) / s) ** 2)

    p = np.zeros(n)
    for k in range(N):
        sq = math.sqrt(T[k])
        # amplitude modulated by breathing (origin of the PVI)
        amp = 1 + (pvi / 200) * np.sin(2 * np.pi * fresp * starts[k])
        i0 = max(int((starts[k] - 0.5) * sfppg), 0)
        i1 = min(int((starts[k] + T[k] + 1.0) * sfppg), n)
        tb = t[i0:i1] - starts[k]
        p[i0:i1] += amp * (gauss(tb, 0.17 * sq, 0.05 * sq, 0.10 * sq)
                           + reflect * gauss(tb, 0.40 * sq, 0.12 * sq, 0.12 * sq))

    # Normalization: median foot -> 0, median peak -> 1
    bidx = (starts * sfppg).astype(int)
    bend = np.append(bidx[1:], n)
    pmax = np.median([p[i:j].max() for i, j in zip(bidx, bend)])
    pmin = np.median([p[i:j].min() for i, j in zip(bidx, bend)])
    p = (p - pmin) / (pmax - pmin)

    # ---------- 3. Real saturation at the finger (with a possible desaturation) ----------
    sat = np.full(n, float(sao2))
    if desat > 0:
        x = (t - desat_t) / desat_dur
        bump = np.where(np.abs(x) < 0.5, 0.5 * (1 + np.cos(2 * np.pi * x)), 0)
        sat = sat - desat * bump
    sat = np.clip(sat, 0, 100)

    # What the oximeter "sees": COHb absorbs red light like HbO2
    sat_seen = np.clip(sat + cohb, 0, 100)
    R = (110 - sat_seen) / 25                     # inverse of the calibration curve

    # ---------- 4. Light intensities received (simplified Beer-Lambert law) ----------
    # The more blood in the finger, the less light goes through: I = DC * (1 - AC/DC * p)
    DC_ir, DC_red = 1.0, 0.6
    ir = DC_ir * (1 - (pi / 100) * p)
    red = DC_red * (1 - R * (pi / 100) * p)

    # Small oscillation of the baseline with breathing (venous blood)
    wander = 1 + 0.003 * np.sin(2 * np.pi * fresp * t)
    ir *= wander
    red *= wander

    # Motion artifact: low frequency noise (0.3~4 Hz), the same on both lights
    if motion > 0:
        b, a = signal.butter(2, [0.3, 4], btype="bandpass", fs=sfppg)
        m = signal.filtfilt(b, a, np.random.randn(n))
        m /= np.std(m)
        ir *= 1 + (motion / 100) * m
        red *= 1 + (motion / 100) * m

    # Independent electronic noise on each channel
    ir += DC_ir * (anoise / 100) * (2 * np.random.rand(n) - 1)
    red += DC_red * (anoise / 100) * (2 * np.random.rand(n) - 1)

    # ---------- 5. SpO2 computation, like a real oximeter ----------
    # For each beat: AC = max - min, DC = mean, then R and SpO2.
    # (A real device must first detect the beats; here we use
    #  the known beat starts to keep it simple.)
    spo2_beat = np.full(N, np.nan)
    for k in range(N):
        i, j = bidx[k], bend[k]
        if j - i < 3:
            continue
        ac_r, dc_r = np.ptp(red[i:j]), np.mean(red[i:j])
        ac_i, dc_i = np.ptp(ir[i:j]), np.mean(ir[i:j])
        Rk = (ac_r / dc_r) / (ac_i / dc_i)
        spo2_beat[k] = np.clip(110 - 25 * Rk, 0, 100)

    # Value shown: mean of the last 4 beats, updated at the end of each
    # beat (hence a small delay, like on a real monitor)
    spo2 = np.full(n, np.nan)
    for k in range(N):
        val = np.nanmean(spo2_beat[max(0, k - 3):k + 1])
        spo2[bend[k] - 1:] = np.round(val)

    # ---------- 6. Curve shown and key points ----------
    pleth = (1 - ir / DC_ir) * 100                # in % of DC, so the amplitude equals the PI

    imarks = -np.ones(n, dtype=int)
    for k in range(N):
        s, e = bidx[k], bend[k]
        sq = math.sqrt(T[k])
        if e - s < 4:
            continue
        # 0: foot = minimum just before the systolic rise
        i0 = max(s - int(0.05 * sfppg), 0)
        i1 = min(s + int(0.18 * sq * sfppg), n)
        if i1 > i0:
            imarks[i0 + int(np.argmin(p[i0:i1]))] = 0
        # 1: systolic peak
        i1 = min(s + int(0.35 * sq * sfppg), n)
        peak = s + int(np.argmax(p[s:i1]))
        imarks[peak] = 1
        # 2 and 3: notch then diastolic peak.
        # If the notch makes a real dip, we take the local minimum then the maximum that follows.
        # Otherwise (frequent case: just a "shoulder"), we use the curvature:
        # notch = maximum upward curvature, diastolic peak = maximum downward curvature.
        w1 = min(peak + int(0.4 * sq * sfppg), e)
        nt = local_min(p, peak + 1, w1)
        if nt is not None:
            imarks[nt] = 2
            j1 = min(nt + int(0.25 * sq * sfppg), n)
            if j1 > nt + 1:
                imarks[nt + int(np.argmax(p[nt:j1]))] = 3
        elif reflect > 0.05:
            j0 = peak + int(0.05 * sq * sfppg)
            if w1 - j0 > 4:
                d2 = np.gradient(np.gradient(p[j0:w1]))
                nt = j0 + int(np.argmax(d2))
                imarks[nt] = 2
                j1 = min(nt + int(0.2 * sq * sfppg), e)
                if j1 - nt > 2:
                    d2b = np.gradient(np.gradient(p[nt:j1]))
                    imarks[nt + int(np.argmin(d2b))] = 3

    return (pleth, imarks, red, ir, spo2, sat)


MARK_COLORS = ["#2878B5", "#D62728", "#2CA02C", "#9467BD"]
MARK_LABELS = ["Foot", "Systolic peak", "Dicrotic notch", "Diastolic peak"]


def monitor_readings(t, pleth, imarks, spo2, sao2):
    '''
    Like a monitor: SpO2, pulse rate (PR), perfusion index (PI)
    and its respiratory variation (PVI, Pleth Variability Index),
    plus the true SaO2 at the end of the window (to compare) and the SpO2 < 90 % alarm.
    Returns a dictionary of numbers (None if the value can not be measured).
    '''
    t, pleth, imarks = np.asarray(t), np.asarray(pleth), np.asarray(imarks)
    spo2 = np.asarray(spo2, dtype=float)
    sao2 = np.asarray(sao2, dtype=float)

    shown = spo2[~np.isnan(spo2)]
    readings = {
        "spo2": float(shown[-1]) if len(shown) else None,
        "pr": None,
        "pi": None,
        "sao2": float(sao2[-1]) if len(sao2) else None,
    }
    readings["pvi"] = None
    feet = np.where(imarks == 0)[0]
    if len(feet) >= 2:
        readings["pr"] = float(60 / np.mean(np.diff(t[feet])))
        pis = [np.ptp(pleth[a:b]) for a, b in zip(feet[:-1], feet[1:])]
        readings["pi"] = float(np.mean(pis))
        # PVI (Pleth Variability Index): respiratory variation of the PI, in %
        if len(pis) >= 3 and max(pis) > 0:
            readings["pvi"] = float(100 * (max(pis) - min(pis)) / max(pis))
    readings["alarm"] = readings["spo2"] is not None and readings["spo2"] < 90
    return readings


def format_monitor(readings):
    '''Text shown in the black monitor-like box'''
    r = readings
    spo2_txt = f"{r['spo2']:3.0f}" if r["spo2"] is not None else " --"
    pr_txt = f"{r['pr']:4.0f}" if r["pr"] is not None else "  --"
    pi_txt = f"{r['pi']:4.1f}" if r["pi"] is not None else "  --"
    return (f"SpO2  {spo2_txt} %\n"
            f"PR   {pr_txt} /min\n"
            f"PI   {pi_txt} %")


def to_list(x, decimals):
    '''numpy array -> JSON list (NaN become None, because JSON does not accept NaN)'''
    x = np.round(np.asarray(x, dtype=float), decimals)
    return [None if np.isnan(v) else float(v) for v in x]


def main():
    sfppg = 125
    pleth, marks, red, ir, spo2, sao2 = spo2syn(sfppg=sfppg, N=8, seed=0)
    t = np.arange(len(pleth)) / sfppg

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(t, pleth, color="#0097A7", linewidth=1.6, label="Pleth")
    for i in range(4):
        idx = np.where(marks == i)[0]
        ax.scatter(t[idx], pleth[idx], color=MARK_COLORS[i], s=25,
                   zorder=5, label=MARK_LABELS[i])

    ax.set_title("Synthetic Photoplethysmogram (pulse oximetry)", fontsize=17,
                 fontweight="bold", pad=15)
    ax.set_xlabel("Time (seconds)", fontsize=12)
    ax.set_ylabel("Pleth (% of DC)", fontsize=12)
    ax.set_xlim(0, t[-1])
    ax.grid(color="#DDDDDD", linewidth=0.5)
    ax.legend(loc="upper right", ncol=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig("synthetic_SpO2.png", dpi=300, bbox_inches="tight")


def calc_N(hrmean, time_to_draw):
    # a few more beats to fill the window even if the heart slows down
    return max(int(np.ceil(hrmean / 60 * time_to_draw * 1.3)) + 2, 3)


# Preset parameters for common clinical situations
_BASE = dict(time_to_draw=10, hrmean=75, sao2=98, pi=3.0, pvi=5, reflect=0.5,
             cohb=0, motion=0, anoise=0, desat=0)
PRESETS = {
    "Normal": dict(_BASE),
    "Hypoxemia": dict(_BASE, hrmean=105, sao2=85, pi=2.0),
    "Low perfusion": dict(_BASE, hrmean=95, sao2=96, pi=0.3, anoise=0.03, reflect=0.2),
    "Motion artifact": dict(_BASE, motion=1.5),
    "CO poisoning": dict(_BASE, hrmean=100, sao2=75, cohb=22),
    "Apnea desaturation": dict(_BASE, time_to_draw=90, desat=20),
    "Hypovolemia": dict(_BASE, hrmean=115, sao2=97, pi=1.0, pvi=25, reflect=0.3),
}


# ======================================================================
# Generation and export functions, usable without a graphical interface
# (called by the matplotlib interface below)
# ======================================================================

# Default parameters of a simulation
DEFAULT_PARAMS = {
    "time_to_draw": 10,
    "sfppg": 125,
    "hrmean": 75,
    "hrstd": 1.0,
    "sao2": 98,
    "pi": 3.0,
    "pvi": 5,
    "rr_resp": 12,
    "reflect": 0.5,
    "cohb": 0,
    "motion": 0.0,
    "anoise": 0.0,
    "desat": 0,
    "desat_t": 40,
    "desat_dur": 40,
    "seed": 0,
}

# Adjustable parameters: label and bounds (used for the matplotlib sliders). The first 7 = left column.
PARAM_SPECS = {
    "time_to_draw": {"label": "Window (s)", "min": 3, "max": 120},
    "hrmean": {"label": "Heart rate (BPM)", "min": 30, "max": 180},
    "hrstd": {"label": "HR std (BPM)", "min": 0, "max": 10},
    "sao2": {"label": "True SaO2 (%)", "min": 50, "max": 100},
    "pi": {"label": "Perfusion index (%)", "min": 0.1, "max": 10},
    "pvi": {"label": "Resp. variation PVI (%)", "min": 0, "max": 40},
    "rr_resp": {"label": "Resp. rate (/min)", "min": 6, "max": 40},
    "reflect": {"label": "Diastolic wave ratio", "min": 0, "max": 1},
    "cohb": {"label": "COHb (%)", "min": 0, "max": 40},
    "motion": {"label": "Motion artifact (%DC)", "min": 0, "max": 3},
    "anoise": {"label": "Noise (%DC)", "min": 0, "max": 0.1},
    "desat": {"label": "Desaturation depth (%)", "min": 0, "max": 40},
    "desat_t": {"label": "Desaturation center (s)", "min": 0, "max": 120},
    "desat_dur": {"label": "Desaturation length (s)", "min": 10, "max": 120},
}

INT_PARAMS = {"sfppg", "seed"}


def check_params(params=None):
    '''
    Completes the given parameters with the default values and checks them.
    Raises ValueError if a parameter is unknown or out of bounds.
    '''
    p = dict(DEFAULT_PARAMS)
    for name, value in (params or {}).items():
        if name not in DEFAULT_PARAMS:
            raise ValueError(f"Paramètre inconnu : {name}")
        value = int(value) if name in INT_PARAMS else float(value)
        spec = PARAM_SPECS.get(name)
        if spec and not spec["min"] <= value <= spec["max"]:
            raise ValueError(f"{name} doit être entre {spec['min']} et {spec['max']}")
        p[name] = value
    if p["sfppg"] <= 0:
        raise ValueError("sfppg doit être > 0")
    return p


def generate_spo2(params=None, duration=None, T=None, delay=0.0):
    '''
    Main function: parameters -> pulse oximetry data.

    params : dictionary (partial or complete) of parameters, see DEFAULT_PARAMS.
    duration : length generated (s); time_to_draw by default (used by the stream export).
    T : beat durations (s) shared with the other curves; None = drawn here.
    delay : delay (s) of the pulse at the finger after the R peak of the ECG; 0 = no delay.
    Returns a dictionary that can be saved directly as JSON:
        signal      : "spo2"
        params      : complete parameters used
        readings    : values read like on a monitor (spo2, pr, pi, sao2, alarm)
        t           : time (s)
        pleth       : plethysmogram (% of DC)
        marks       : marker of each sample (-1, 0, 1, 2, 3)
        mark_labels : names of the markers 0..3
        spo2        : SpO2 shown by the oximeter (%), None before the first beat
        sao2        : true saturation at the finger (%)
        red, ir     : raw light intensities received (red, infrared)
    '''
    prm = check_params(params)
    # If a desaturation is asked, enough beats are generated to cover it
    window = prm["time_to_draw"] if duration is None else duration
    span = window
    if prm["desat"] > 0:
        span = max(span, prm["desat_t"] + prm["desat_dur"] / 2)
    # Pulse delay: beats added before t = 0, then the start is cut (shift seconds)
    shift = 0.0
    if delay > 0:
        if T is None:
            np.random.seed(prm["seed"])
            T = beat_durations(calc_N(prm["hrmean"], span), prm["hrmean"], prm["hrstd"], 0.6)
        T, shift = delay_beats(T, delay)
    pleth, marks, red, ir, spo2, sao2 = spo2syn(
        sfppg=prm["sfppg"],
        N=calc_N(prm["hrmean"], span),
        anoise=prm["anoise"],
        hrmean=prm["hrmean"],
        hrstd=prm["hrstd"],
        sao2=prm["sao2"],
        pi=prm["pi"],
        reflect=prm["reflect"],
        pvi=prm["pvi"],
        fresp=prm["rr_resp"] / 60,
        cohb=prm["cohb"],
        motion=prm["motion"],
        desat=prm["desat"],
        desat_t=prm["desat_t"] + shift,
        desat_dur=prm["desat_dur"],
        seed=prm["seed"],
        T=T,
    )
    cut = int(round(shift * prm["sfppg"]))     # 0 without delay
    pleth, marks, red, ir, spo2, sao2 = (x[cut:] for x in (pleth, marks, red, ir, spo2, sao2))
    t = np.arange(len(pleth)) / prm["sfppg"]

    # Keep only the requested window
    keep = t <= window
    t, pleth, marks = t[keep], pleth[keep], marks[keep]
    red, ir, spo2, sao2 = red[keep], ir[keep], spo2[keep], sao2[keep]

    return {
        "signal": "spo2",
        "params": prm,
        "readings": monitor_readings(t, pleth, marks, spo2, sao2),
        "t": to_list(t, 4),
        "pleth": to_list(pleth, 4),
        "marks": marks.tolist(),
        "mark_labels": MARK_LABELS,
        "spo2": to_list(spo2, 1),
        "sao2": to_list(sao2, 2),
        "red": to_list(red, 5),
        "ir": to_list(ir, 5),
    }


# Alarm limits (usual default values of a monitor, adult)
SPO2_LOW = 90                    # %
PR_LOW, PR_HIGH = 50, 120        # /min
PI_LOW = 0.3                     # %: below, the perfusion is too low for a reliable measure


def spo2_alarm(r):
    '''Alarm reasons separated by "; ", None if no alarm'''
    alarms = []
    if r.get("spo2") is not None and r["spo2"] < SPO2_LOW:
        alarms.append(f"SpO2 low (<{SPO2_LOW})")
    if r.get("pr") is not None and r["pr"] < PR_LOW:
        alarms.append(f"PR low (<{PR_LOW})")
    if r.get("pr") is not None and r["pr"] > PR_HIGH:
        alarms.append(f"PR high (>{PR_HIGH})")
    if r.get("pi") is not None and r["pi"] < PI_LOW:
        alarms.append(f"Low perfusion (PI<{PI_LOW})")
    return "; ".join(alarms) or None


def stream_readings(t, pleth, marks, spo2, sao2):
    '''Exported readings: PR, PI, PVI + alarm'''
    r = measured_only(monitor_readings(t, pleth, marks, spo2, sao2))
    if "pr" not in r:
        return {}                                 # not enough beats yet
    r["alarm"] = spo2_alarm(r)
    return r


def stream_chunk(params, duration, k):
    '''
    Piece of curve for the stream export (see stream_export.py):
    `duration` seconds generated with the seed seed + k.
    Columns: value = plethysmogram (% of DC); spo2 (%) = SpO2 shown by
    the oximeter; monitor readings updated at each wave foot, measured on
    the last 15 seconds: pr (/min), pi (%), pvi (%), alarm (text or None);
    sao2 (%) = true saturation (reference of the simulator); red, ir = raw intensities.
    '''
    p = dict(params)
    p["seed"] = int(p.get("seed", 0)) + k
    data = generate_spo2(p, duration=duration)
    t, pleth, marks = np.asarray(data["t"]), np.asarray(data["pleth"]), np.asarray(data["marks"])
    spo2 = np.array(data["spo2"], dtype=float)   # None -> nan
    sao2 = np.array(data["sao2"], dtype=float)
    readings = causal_readings(
        t, np.where(marks == 0)[0],
        lambda a, b: stream_readings(t[a:b], pleth[a:b], marks[a:b], spo2[a:b], sao2[a:b]),
        window=15, decimals={"pr": 1, "pi": 2, "pvi": 1, "alarm": None})
    columns = {"value": data["pleth"], "spo2": data["spo2"], **readings,
               "sao2": data["sao2"], "red": data["red"], "ir": data["ir"]}
    return make_chunk(t, columns, marks, data["mark_labels"], hold=["spo2"])


# ======================================================================
# Interactive matplotlib interface
# ======================================================================

def interactive_spo2(fig=None):
    '''
    Full interactive interface.
    fig : matplotlib figure where the interface is drawn (used by monitor.py);
          None = opens its own window (plt.show()).
    '''

    from matplotlib.widgets import Slider, Button, RadioButtons

    # ----------------------------------
    # Initial parameters
    # ----------------------------------

    params = dict(DEFAULT_PARAMS)
    state = {"busy": False,   # pauses the refresh during a grouped change
             "data": None}    # last data generated (for the monitor display)

    def generate():
        data = generate_spo2(params)
        state["data"] = data
        return (np.asarray(data["t"]), np.asarray(data["pleth"]),
                np.asarray(data["marks"]),
                np.asarray(data["spo2"], dtype=float),   # None -> nan
                np.asarray(data["sao2"]))

    t, pleth, marks, spo2, sao2 = generate()

    # ----------------------------------
    # Figure: plethysmogram at the top, SpO2 trend below
    # ----------------------------------

    standalone = fig is None
    if standalone:
        fig = plt.figure(figsize=(15, 9))
    fig.suptitle("Interactive Pulse Oximetry (SpO2) Simulator",
                 fontsize=18, fontweight="bold")
    ax = fig.add_axes([0.07, 0.71, 0.70, 0.20])
    ax2 = fig.add_axes([0.07, 0.505, 0.70, 0.15], sharex=ax)

    line, = ax.plot(t, pleth, color="#0097A7", linewidth=1.5)
    ax.set_title("Plethysmogram (infrared, inverted)")
    ax.set_ylabel("Pleth (% of DC)")
    ax.grid(color="#DDDDDD", linewidth=0.5)
    ax.tick_params(labelbottom=False)

    markers = []
    for i in range(4):
        idx = np.where(marks == i)[0]
        markers.append(ax.scatter(t[idx], pleth[idx], color=MARK_COLORS[i],
                                  s=20, zorder=5, label=MARK_LABELS[i]))
    ax.legend(loc="upper right", ncol=4, fontsize=8)

    spo2_line, = ax2.step(t, spo2, where="post", color="#0097A7",
                          linewidth=1.8, label="SpO2 displayed")
    sao2_line, = ax2.plot(t, sao2, "--", color="#555555", linewidth=1.2,
                          label="True SaO2 (finger)")
    ax2.axhline(90, color="#D62728", linestyle=":", linewidth=1, label="Alarm 90 %")
    ax2.set_ylabel("Saturation (%)")
    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylim(50, 102)
    ax2.grid(color="#DDDDDD", linewidth=0.5)
    ax2.legend(loc="lower left", ncol=3, fontsize=8)

    # Monitor-like display (cyan = SpO2, red if alarm)
    monitor = fig.text(
        0.81, 0.76, "", fontsize=15, family="monospace",
        fontweight="bold",
        bbox=dict(facecolor="black", edgecolor="#555555",
                  boxstyle="round,pad=0.6"),
    )
    true_txt = fig.text(0.81, 0.715, "", fontsize=10, color="#555555")

    # ----------------------------------
    # Sliders
    # ----------------------------------

    sliders = {}

    def create_slider(name, label, position, minimum, maximum):
        slider_ax = fig.add_axes(position)
        sliders[name] = Slider(slider_ax, label, minimum, maximum,
                               valinit=params[name])

    names = list(PARAM_SPECS)
    left_col, right_col = names[:7], names[7:]

    for row, name in enumerate(left_col):
        spec = PARAM_SPECS[name]
        create_slider(name, spec["label"], [0.15, 0.41 - row * 0.05, 0.27, 0.026],
                      spec["min"], spec["max"])
    for row, name in enumerate(right_col):
        spec = PARAM_SPECS[name]
        create_slider(name, spec["label"], [0.65, 0.41 - row * 0.05, 0.27, 0.026],
                      spec["min"], spec["max"])

    # ----------------------------------
    # Update
    # ----------------------------------

    def redraw():
        exporter.invalidate()   # the stream export follows the new parameters
        try:
            t, pleth, marks, spo2, sao2 = generate()
            line.set_data(t, pleth)
            for i in range(4):
                idx = np.where(marks == i)[0]
                markers[i].set_offsets(
                    np.column_stack((t[idx], pleth[idx]))
                    if len(idx) > 0 else np.empty((0, 2))
                )
            spo2_line.set_data(t, spo2)
            sao2_line.set_data(t, sao2)

            w = params["time_to_draw"]
            ax.set_xlim(0, w)
            margin = 0.15 * (pleth.max() - pleth.min() + 1e-6)
            ax.set_ylim(pleth.min() - margin, pleth.max() + 2.5 * margin)

            readings = state["data"]["readings"]
            monitor.set_text(format_monitor(readings))
            monitor.set_color("#FF4C4C" if readings["alarm"] else "#00E5FF")
            true_txt.set_text(f"(true SaO2 at {w:.0f} s: {readings['sao2']:.0f} %)")
            fig.canvas.draw_idle()
        except Exception as e:
            print("SpO2 generation error:", e)

    def update(value):
        if state["busy"]:
            return
        for name in sliders:
            params[name] = sliders[name].val
        redraw()

    for slider in sliders.values():
        slider.on_changed(update)

    def set_many(values):
        state["busy"] = True
        for name, v in values.items():
            sliders[name].set_val(v)
        state["busy"] = False
        update(None)

    # ----------------------------------
    # Presets
    # ----------------------------------

    fig.text(0.81, 0.67, "Clinical presets", fontsize=14, fontweight="bold")
    radio_ax = fig.add_axes([0.81, 0.445, 0.185, 0.22])
    n_presets = len(PRESETS)
    radio = RadioButtons(radio_ax, list(PRESETS.keys()),
                         label_props={"fontsize": [13] * n_presets},
                         radio_props={"s": [160] * n_presets})
    radio.on_clicked(lambda label: set_many(PRESETS[label]))

    # ----------------------------------
    # Buttons
    # ----------------------------------

    reset_button = Button(fig.add_axes([0.81, 0.03, 0.07, 0.045]), "Reset")

    def reset(event):
        state["busy"] = True
        for s in sliders.values():
            s.reset()
        state["busy"] = False
        update(None)

    reset_button.on_clicked(reset)

    new_button = Button(fig.add_axes([0.89, 0.03, 0.09, 0.045]), "New beats")

    def new_beats(event):
        params["seed"] += 1
        redraw()

    new_button.on_clicked(new_beats)

    # Stream export: the .jsonl file grows in real time until "Stop export" is clicked
    exporter = StreamExporter("spo2", lambda duration, k: stream_chunk(params, duration, k))
    export_button = add_stream_button(fig, exporter, [0.69, 0.03, 0.11, 0.045], (0.07, 0.045))

    # ----------------------------------
    # Show / hide the control points of the curves
    # ----------------------------------

    points_button = Button(fig.add_axes([0.57, 0.03, 0.11, 0.045]), "Hide points")

    def toggle_points(event):
        visible = not markers[0].get_visible()
        for m in markers:
            m.set_visible(visible)
        ax.get_legend().set_visible(visible)   # the legend only describes the points
        points_button.label.set_text("Hide points" if visible else "Show points")
        fig.canvas.draw_idle()

    points_button.on_clicked(toggle_points)

    redraw()
    if standalone:
        plt.show()
    else:
        fig.widgets_refs = dict(locals())   # keeps the sliders and buttons alive (see monitor.py)


if __name__ == "__main__":
    interactive_spo2()
