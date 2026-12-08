import math

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

from ecg import rrprocess   # same RR process as the ECG (heart rate variability)
from stream_export import StreamExporter, add_stream_button, causal_readings, make_chunk, measured_only

r'''
abpsyn implementation —— synthetic invasive arterial pressure curve
(ABP, "arterial blood pressure", like the one of a radial arterial line in intensive care)
Written on the model of ecgsyn:

function [p, imarks] = abpsyn(sfabp, N, anoise, hrmean, hrstd, lfhfratio, sfint,
                              sys, dia, lvet, peakfrac, notch, tau, zc, regurg,
                              ppv, fresp, damping, fn, seed, T)

Outputs:
p:        arterial pressure (mmHg), one element per sample
imarks:   array of the same length as p, that marks the key points of each beat:
          0 = foot of the wave (diastolic pressure, start of the ejection)
          1 = systolic peak
          2 = dicrotic notch (closing of the aortic valve)
          3 = dicrotic wave (bounce after the notch)
          -1 = ordinary point

Inputs:
sfabp:    sampling frequency of the output (Hz)
N:        number of heart beats
anoise:   amplitude of the additive uniform noise (mmHg)
hrmean:   mean heart rate (beats/minute)
hrstd:    standard deviation of the heart rate
lfhfratio:LF/HF ratio of the heart rate variability (see rrprocess in ecg.py)
sfint:    internal sampling frequency, integer multiple of sfabp
sys:      target systolic pressure (mmHg), normal ~120
dia:      target diastolic pressure (mmHg), normal ~80
lvet:     ventricular ejection time at 60 bpm (s), ~0.33; it changes with sqrt(RR)
peakfrac: position of the flow peak in the ejection (0~1), ~0.3 normally;
          bigger = slow rise (aortic stenosis: "pulsus tardus")
notch:    depth of the dicrotic notch (0 = absent)
tau:      time constant of the diastolic decay = R*C (s), ~1.5;
          smaller = stiffer arteries or vasodilation
zc:       characteristic impedance of the aorta (relative to R), makes the rise steeper
regurg:   diastolic leak (0~1), simulates an aortic regurgitation
ppv:      respiratory variation of the pulse pressure (%), "Pulse Pressure Variation";
          > 13 % suggests hypovolemia (patient who responds to fluids)
fresp:    respiratory frequency (Hz), 0.2 Hz = 12 cycles/minute
damping:  damping coefficient of the sensor (ζ), best ~0.6~0.7;
          < 0.4 = underdamped line (systole overestimated), > 1 = overdamped line
fn:       natural frequency of the catheter + sensor system (Hz)
seed:     random seed; once fixed, the curve does not jump when the sliders move
T:        imposed beat durations (s), e.g. the rhythm shared with the ECG and the SpO2;
          None = drawn here by beat_durations (otherwise N = len(T))

Principle of the model (3-element Windkessel model):

   cardiac flow Q(t) ──> [ Zc ] ──┬──> pressure P
                                     │
                                  [R]  [C]     C dPc/dt = Q - Pc/R
                                     │         P = Pc + Zc*Q
                                    ─┴─

   - during the ejection (systole), the ventricle sends a flow Q > 0;
   - when the aortic valve closes, a short backflow makes the dicrotic notch;
   - during the diastole, Q = 0 and the pressure decreases exponentially (constant tau).

Shape of a beat:

  P |        1 systolic peak
    |       /\
    |      /  \  2 notch
    |     /    \/\ 3 dicrotic wave
    |    /        \___
    |   /             \____
    |__0 foot              \__0 (next beat)
    +------------------------------> t
       |<-systole->|<-- diastole -->|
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


def abpsyn(sfabp=250,
           N=10,
           anoise=0,
           hrmean=75,
           hrstd=1,
           lfhfratio=0.6,
           sfint=1000,
           sys=120,
           dia=80,
           lvet=0.33,
           peakfrac=0.3,
           notch=0.6,
           tau=1.5,
           zc=0.08,
           regurg=0.0,
           ppv=5,
           fresp=0.2,
           damping=0.65,
           fn=20,
           seed=None,
           T=None):

    # check that sfint is an integer multiple of sfabp (like in ecgsyn)
    q = int(round(sfint / sfabp))
    if q * sfabp != sfint:
        print('sfint must be integer multiple of sfabp')
        return

    if seed is not None:
        np.random.seed(seed)    # rrprocess uses np.random
    N = int(N)
    dia = min(dia, sys - 5)     # the diastolic must stay below the systolic

    # ---------- 1. Length of each beat ----------
    if T is None:
        T = beat_durations(N, hrmean, hrstd, lfhfratio)
    else:
        T = np.asarray(T, dtype=float)      # shared rhythm, given by the caller
        N = len(T)
    starts = np.concatenate(([0.0], np.cumsum(T)[:-1]))
    Ts = np.minimum(lvet * np.sqrt(T), 0.6 * T)       # length of the systole

    # ---------- 2. Flow ejected by the ventricle Q(t) ----------
    dt = 1 / sfint
    n = int(np.floor(np.sum(T) * sfint))
    t = np.arange(n) * dt
    Q = np.zeros(n)

    # exponent that puts the peak of sin(pi * x^a) at x = peakfrac
    a = np.log(0.5) / np.log(np.clip(peakfrac, 0.05, 0.95))

    for k in range(N):
        beat = (t >= starts[k]) & (t < starts[k] + T[k])
        tb = t[beat] - starts[k]
        # stroke volume modulated by breathing (origin of the PPV)
        sv = 1 + (ppv / 200) * np.sin(2 * np.pi * fresp * starts[k])

        qk = np.zeros(len(tb))
        ej = tb < Ts[k]
        qk[ej] = np.sin(np.pi * (tb[ej] / Ts[k]) ** a)                     # ejection
        qk -= notch * 0.5 * np.exp(-0.5 * ((tb - Ts[k] - 0.015) / 0.012) ** 2)  # short backflow -> notch
        di = tb >= Ts[k]
        qk[di] -= regurg * 0.4 * np.exp(-(tb[di] - Ts[k]) / 0.25)          # aortic leak
        Q[beat] = sv * qk

    # ---------- 3. 3-element Windkessel ----------
    # C dPc/dt = Q - Pc/R, solved exactly step by step by a 1st order filter:
    # Pc[i] = alpha * Pc[i-1] + R * (1 - alpha) * Q[i]
    R = 1.0
    alpha = np.exp(-dt / tau)
    b_wk, a_wk = [R * (1 - alpha)], [1, -alpha]
    # Steady-state initial value: we look for Pc0 such that the first beat,
    # if it were repeated, ends at the same value as at the start (no drift at the start).
    # Linear system: Pc_end = alpha^L * Pc0 + Pc_end(start at 0)  =>  Pc0 = Pc_end(0) / (1 - alpha^L)
    L = int(T[0] * sfint)
    forced = signal.lfilter(b_wk, a_wk, Q[:L])[-1]
    Pc0 = forced / (1 - alpha ** L)
    Pc, _ = signal.lfilter(b_wk, a_wk, Q, zi=[alpha * Pc0])
    P = Pc + zc * Q

    # ---------- 4. Scaling to sys / dia (like ecgsyn does in mV) ----------
    bidx = (starts * sfint).astype(int)
    bend = np.append(bidx[1:], n)
    pmax = np.median([P[i:j].max() for i, j in zip(bidx, bend)])
    pmin = np.median([P[i:j].min() for i, j in zip(bidx, bend)])
    P = dia + (P - pmin) * (sys - dia) / (pmax - pmin)

    # ---------- 5. Sensor response (2nd order mass-spring system) ----------
    # H(s) = wn^2 / (s^2 + 2*zeta*wn*s + wn^2)
    wn = 2 * np.pi * fn
    bz, az = signal.bilinear([wn ** 2], [1, 2 * damping * wn, wn ** 2], fs=sfint)
    Pm, _ = signal.lfilter(bz, az, P, zi=signal.lfilter_zi(bz, az) * P[0])

    # ---------- 6. Downsampling to sfabp ----------
    p = Pm[::q]
    m = len(p)

    # ---------- 7. Finding the key points ----------
    imarks = -np.ones(m, dtype=int)
    for k in range(N):
        s = int(starts[k] * sfabp)
        e = min(int((starts[k] + T[k]) * sfabp), m)
        ts = int(Ts[k] * sfabp)
        if e - s < 4:
            continue

        # 0: foot = minimum around the start of the beat
        i0 = max(s - int(0.05 * sfabp), 0)
        i1 = min(s + int(0.10 * sfabp), m)
        foot = i0 + int(np.argmin(p[i0:i1]))
        imarks[foot] = 0

        # 1: systolic peak = maximum during the ejection
        i1 = min(s + ts + int(0.03 * sfabp), m)
        peak = s + int(np.argmax(p[s:i1]))
        imarks[peak] = 1

        # 2 and 3: notch (local minimum) then dicrotic wave (maximum that follows)
        if notch > 0:
            nt = local_min(p, s + ts - int(0.03 * sfabp), s + ts + int(0.08 * sfabp))
            if nt is not None:
                imarks[nt] = 2
                j1 = min(nt + int(0.12 * sfabp), m)
                if j1 > nt + 1:
                    imarks[nt + int(np.argmax(p[nt:j1]))] = 3

    # ---------- 8. Uniform measurement noise (like in ecgsyn) ----------
    eta = 2 * np.random.rand(m) - 1
    p = p + anoise * eta

    return (p, imarks)


MARK_COLORS = ["#2878B5", "#D62728", "#2CA02C", "#9467BD"]
MARK_LABELS = ["Diastolic (foot)", "Systolic peak", "Dicrotic notch", "Dicrotic wave"]


def monitor_readings(t, p, imarks):
    '''
    Like a monitor: SYS/DIA (MAP), heart rate and PPV.
    Returns a dictionary of numbers (None if the value can not be measured).
    '''
    t, p, imarks = np.asarray(t), np.asarray(p), np.asarray(imarks)
    feet = np.where(imarks == 0)[0]
    peaks = np.where(imarks == 1)[0]
    readings = {"sys": None, "dia": None, "map": None, "hr": None, "ppv": None}
    if len(feet) < 2 or len(peaks) < 1:
        return readings

    readings["sys"] = float(np.mean(p[peaks]))
    readings["dia"] = float(np.mean(p[feet]))
    # MAP = mean of the pressure over complete beats
    readings["map"] = float(np.mean(p[feet[0]:feet[-1]]))
    readings["hr"] = float(60 / np.mean(np.diff(t[feet])))

    # pulse pressure of each beat: peak - foot before it
    pp = []
    for pk in peaks:
        before = feet[feet < pk]
        if len(before) > 0:
            pp.append(p[pk] - p[before[-1]])
    if len(pp) >= 2:
        pp = np.array(pp)
        readings["ppv"] = float(100 * (pp.max() - pp.min()) / ((pp.max() + pp.min()) / 2))
    return readings


def format_monitor(readings):
    '''Text shown in the black monitor-like box'''
    r = readings
    if r["sys"] is None:
        return "ART   ---/---\n      (---)\nHR     -- /min\nPPV    -- %"
    ppv_txt = f"{r['ppv']:4.0f}" if r["ppv"] is not None else "  --"
    return (f"ART  {r['sys']:3.0f}/{r['dia']:<3.0f}\n"
            f"      ({r['map']:3.0f})\n"
            f"HR   {r['hr']:4.0f} /min\n"
            f"PPV  {ppv_txt} %")


def main():
    sfabp = 250
    p, marks = abpsyn(sfabp=sfabp, N=6, seed=0)
    t = np.arange(len(p)) / sfabp

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(t, p, color="#C0392B", linewidth=1.6, label="ABP")
    for i in range(4):
        idx = np.where(marks == i)[0]
        ax.scatter(t[idx], p[idx], color=MARK_COLORS[i], s=25,
                   zorder=5, label=MARK_LABELS[i])

    ax.set_title("Synthetic Arterial Blood Pressure", fontsize=17,
                 fontweight="bold", pad=15)
    ax.set_xlabel("Time (seconds)", fontsize=12)
    ax.set_ylabel("Pressure (mmHg)", fontsize=12)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(40, 160)
    ax.grid(color="#DDDDDD", linewidth=0.5)
    ax.legend(loc="upper right", ncol=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig("synthetic_ABP.png", dpi=300, bbox_inches="tight")


def calc_N(hrmean, time_to_draw):
    # a few more beats to fill the window even if the heart slows down
    return max(int(np.ceil(hrmean / 60 * time_to_draw * 1.3)) + 2, 3)


# Preset parameters for common clinical situations
PRESETS = {
    "Normal": dict(hrmean=75, sys=120, dia=80, peakfrac=0.3, notch=0.6,
                   tau=1.5, regurg=0.0, ppv=5, damping=0.65, fn=20),
    "Hypertension": dict(hrmean=80, sys=170, dia=100, peakfrac=0.3, notch=0.5,
                         tau=1.8, regurg=0.0, ppv=5, damping=0.65, fn=20),
    "Hypovolemic shock": dict(hrmean=120, sys=85, dia=55, peakfrac=0.3, notch=0.3,
                              tau=1.0, regurg=0.0, ppv=22, damping=0.65, fn=20),
    "Aortic stenosis": dict(hrmean=70, sys=105, dia=80, peakfrac=0.6, notch=0.15,
                            tau=1.5, regurg=0.0, ppv=5, damping=0.65, fn=20),
    "Aortic regurgitation": dict(hrmean=80, sys=160, dia=45, peakfrac=0.25, notch=0.1,
                                 tau=1.2, regurg=0.6, ppv=5, damping=0.65, fn=20),
    "Underdamped line": dict(hrmean=75, sys=120, dia=80, peakfrac=0.3, notch=0.6,
                             tau=1.5, regurg=0.0, ppv=5, damping=0.12, fn=8),
    "Overdamped line": dict(hrmean=75, sys=120, dia=80, peakfrac=0.3, notch=0.6,
                            tau=1.5, regurg=0.0, ppv=5, damping=1.5, fn=8),
}


# ======================================================================
# Generation and export functions, usable without a graphical interface
# (called by the matplotlib interface below)
# ======================================================================

# Default parameters of a simulation
DEFAULT_PARAMS = {
    "time_to_draw": 8,
    "sfabp": 250,
    "hrmean": 75,
    "hrstd": 1.0,
    "sys": 120,
    "dia": 80,
    "ppv": 5,
    "peakfrac": 0.3,
    "notch": 0.6,
    "tau": 1.5,
    "regurg": 0.0,
    "damping": 0.65,
    "fn": 20,
    "rr_resp": 12,
    "anoise": 0.0,
    "seed": 0,
}

# Adjustable parameters: label and bounds (used for the matplotlib sliders). The first 7 = left column.
PARAM_SPECS = {
    "time_to_draw": {"label": "Window (s)", "min": 2, "max": 30},
    "hrmean": {"label": "Heart rate (BPM)", "min": 30, "max": 180},
    "hrstd": {"label": "HR std (BPM)", "min": 0, "max": 10},
    "sys": {"label": "Systolic (mmHg)", "min": 60, "max": 220},
    "dia": {"label": "Diastolic (mmHg)", "min": 20, "max": 130},
    "ppv": {"label": "Resp. PPV (%)", "min": 0, "max": 40},
    "rr_resp": {"label": "Resp. rate (/min)", "min": 6, "max": 40},
    "peakfrac": {"label": "Upstroke delay", "min": 0.1, "max": 0.8},
    "notch": {"label": "Dicrotic notch depth", "min": 0, "max": 1.5},
    "tau": {"label": "Diastolic decay RC (s)", "min": 0.3, "max": 4},
    "regurg": {"label": "Aortic regurgitation", "min": 0, "max": 1},
    "damping": {"label": "Line damping ζ", "min": 0.05, "max": 2},
    "fn": {"label": "Line natural freq (Hz)", "min": 4, "max": 40},
    "anoise": {"label": "Noise (mmHg)", "min": 0, "max": 5},
}

INT_PARAMS = {"sfabp", "seed"}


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
    if p["sfabp"] <= 0:
        raise ValueError("sfabp doit être > 0")
    if p["sys"] <= p["dia"]:
        raise ValueError("sys doit être supérieure à dia")
    return p


def generate_abp(params=None, duration=None, T=None, delay=0.0):
    '''
    Main function: parameters -> arterial pressure data.

    params : dictionary (partial or complete) of parameters, see DEFAULT_PARAMS.
    duration : length generated (s); time_to_draw by default (used by the stream export).
    T : beat durations (s) shared with the other curves; None = drawn here.
    delay : delay (s) of the radial pulse after the R peak of the ECG; 0 = no delay.
    Returns a dictionary that can be saved directly as JSON:
        signal      : "abp"
        params      : complete parameters used
        readings    : values read like on a monitor (sys, dia, map, hr, ppv)
        t           : time (s)
        p           : pressure (mmHg)
        marks       : marker of each sample (-1, 0, 1, 2, 3)
        mark_labels : names of the markers 0..3
    '''
    prm = check_params(params)
    span = prm["time_to_draw"] if duration is None else duration
    # Pulse delay: beats added before t = 0, then the start is cut (shift seconds)
    shift = 0.0
    if delay > 0:
        if T is None:
            np.random.seed(prm["seed"])
            T = beat_durations(calc_N(prm["hrmean"], span), prm["hrmean"], prm["hrstd"], 0.6)
        T, shift = delay_beats(T, delay)
    p, marks = abpsyn(
        sfabp=prm["sfabp"],
        N=calc_N(prm["hrmean"], span),
        anoise=prm["anoise"],
        hrmean=prm["hrmean"],
        hrstd=prm["hrstd"],
        sys=prm["sys"],
        dia=prm["dia"],
        peakfrac=prm["peakfrac"],
        notch=prm["notch"],
        tau=prm["tau"],
        regurg=prm["regurg"],
        ppv=prm["ppv"],
        damping=prm["damping"],
        fn=prm["fn"],
        fresp=prm["rr_resp"] / 60,
        seed=prm["seed"],
        T=T,
    )
    cut = int(round(shift * prm["sfabp"]))     # 0 without delay
    p, marks = p[cut:], marks[cut:]
    t = np.arange(len(p)) / prm["sfabp"]

    # Keep only the requested window
    keep = t <= span
    t, p, marks = t[keep], p[keep], marks[keep]

    return {
        "signal": "abp",
        "params": prm,
        "readings": monitor_readings(t, p, marks),
        "t": np.round(t, 4).tolist(),
        "p": np.round(p, 3).tolist(),
        "marks": marks.tolist(),
        "mark_labels": MARK_LABELS,
    }


# Alarm limits (usual default values of a monitor, adult)
SYS_LOW, SYS_HIGH = 90, 160      # mmHg
MAP_LOW = 65                     # mmHg (minimal target for organ perfusion)
HR_LOW, HR_HIGH = 50, 120        # /min


def abp_alarm(r):
    '''Alarm reasons separated by "; ", None if no alarm'''
    alarms = []
    if r.get("sys") is not None and r["sys"] < SYS_LOW:
        alarms.append(f"SYS low (<{SYS_LOW})")
    if r.get("sys") is not None and r["sys"] > SYS_HIGH:
        alarms.append(f"SYS high (>{SYS_HIGH})")
    if r.get("map") is not None and r["map"] < MAP_LOW:
        alarms.append(f"MAP low (<{MAP_LOW})")
    if r.get("hr") is not None and r["hr"] < HR_LOW:
        alarms.append(f"HR low (<{HR_LOW})")
    if r.get("hr") is not None and r["hr"] > HR_HIGH:
        alarms.append(f"HR high (>{HR_HIGH})")
    return "; ".join(alarms) or None


def stream_readings(t, p, marks):
    '''Exported readings: the monitor ones + pulse pressure + alarm'''
    r = measured_only(monitor_readings(t, p, marks))
    if "sys" not in r:
        return {}                                 # not enough beats yet
    r["pp"] = r["sys"] - r["dia"]
    r["alarm"] = abp_alarm(r)
    return r


def stream_chunk(params, duration, k):
    '''
    Piece of curve for the stream export (see stream_export.py):
    `duration` seconds generated with the seed seed + k.
    Columns: value = pressure (mmHg); monitor readings, updated at each
    beat foot, measured on the last 10 seconds:
        sys, dia, map (mmHg), pp = pulse pressure sys - dia (mmHg), hr (/min),
        ppv = respiratory variation of the pulse pressure (%), alarm (text or None)
    '''
    p = dict(params)
    p["seed"] = int(p.get("seed", 0)) + k
    data = generate_abp(p, duration=duration)
    t, pr, marks = np.asarray(data["t"]), np.asarray(data["p"]), np.asarray(data["marks"])
    readings = causal_readings(
        t, np.where(marks == 0)[0],
        lambda a, b: stream_readings(t[a:b], pr[a:b], marks[a:b]),
        window=10, decimals={"sys": 1, "dia": 1, "map": 1, "pp": 1, "hr": 1, "ppv": 1,
                             "alarm": None})
    return make_chunk(t, {"value": data["p"], **readings}, marks, data["mark_labels"])


# ======================================================================
# Interactive matplotlib interface
# ======================================================================

def interactive_abp(fig=None):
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
        data = generate_abp(params)
        state["data"] = data
        return (np.asarray(data["t"]), np.asarray(data["p"]),
                np.asarray(data["marks"]))

    t, p, marks = generate()

    # ----------------------------------
    # Figure
    # ----------------------------------

    standalone = fig is None
    if standalone:
        fig = plt.figure(figsize=(15, 8.5))
    ax = fig.add_subplot()
    fig.subplots_adjust(left=0.08, bottom=0.50, right=0.78, top=0.90)
    fig.suptitle("Interactive Arterial Blood Pressure Simulator",
                 fontsize=18, fontweight="bold")

    line, = ax.plot(t, p, color="#C0392B", linewidth=1.6)
    ax.set_title("Synthetic invasive arterial pressure (ABP)")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Pressure (mmHg)")
    ax.grid(color="#DDDDDD", linewidth=0.5)

    markers = []
    for i in range(4):
        idx = np.where(marks == i)[0]
        markers.append(ax.scatter(t[idx], p[idx], color=MARK_COLORS[i],
                                  s=25, zorder=5, label=MARK_LABELS[i]))
    ax.legend(loc="upper right", ncol=4, fontsize=9)

    # Monitor-like display (red = arterial pressure, like in intensive care)
    monitor = fig.text(
        0.81, 0.73, "", fontsize=15, family="monospace",
        color="#FF4C4C", fontweight="bold",
        bbox=dict(facecolor="black", edgecolor="#555555",
                  boxstyle="round,pad=0.6"),
    )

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
        create_slider(name, spec["label"], [0.14, 0.41 - row * 0.05, 0.28, 0.026],
                      spec["min"], spec["max"])
    for row, name in enumerate(right_col):
        spec = PARAM_SPECS[name]
        create_slider(name, spec["label"], [0.64, 0.41 - row * 0.05, 0.28, 0.026],
                      spec["min"], spec["max"])

    # ----------------------------------
    # Update
    # ----------------------------------

    def redraw():
        exporter.invalidate()   # the stream export follows the new parameters
        try:
            t, p, marks = generate()
            line.set_data(t, p)
            for i in range(4):
                idx = np.where(marks == i)[0]
                markers[i].set_offsets(
                    np.column_stack((t[idx], p[idx]))
                    if len(idx) > 0 else np.empty((0, 2))
                )
            ax.set_xlim(0, params["time_to_draw"])
            ax.set_ylim(max(0, p.min() - 15), p.max() + 25)
            monitor.set_text(format_monitor(state["data"]["readings"]))
            fig.canvas.draw_idle()
        except Exception as e:
            print("ABP generation error:", e)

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

    fig.text(0.81, 0.665, "Clinical presets", fontsize=14, fontweight="bold")
    radio_ax = fig.add_axes([0.81, 0.445, 0.185, 0.215])
    n_presets = len(PRESETS)
    radio = RadioButtons(radio_ax, list(PRESETS.keys()),
                         label_props={"fontsize": [13] * n_presets},
                         radio_props={"s": [160] * n_presets})
    radio.on_clicked(lambda label: set_many(PRESETS[label]))

    # ----------------------------------
    # Buttons
    # ----------------------------------

    reset_button = Button(fig.add_axes([0.81, 0.04, 0.07, 0.05]), "Reset")

    def reset(event):
        state["busy"] = True
        for s in sliders.values():
            s.reset()
        state["busy"] = False
        update(None)

    reset_button.on_clicked(reset)

    new_button = Button(fig.add_axes([0.89, 0.04, 0.09, 0.05]), "New beats")

    def new_beats(event):
        params["seed"] += 1
        redraw()

    new_button.on_clicked(new_beats)

    # Stream export: the .jsonl file grows in real time until "Stop export" is clicked
    exporter = StreamExporter("pression_arterielle", lambda duration, k: stream_chunk(params, duration, k))
    export_button = add_stream_button(fig, exporter, [0.69, 0.04, 0.11, 0.05], (0.08, 0.055))

    # ----------------------------------
    # Show / hide the control points of the curves
    # ----------------------------------

    points_button = Button(fig.add_axes([0.57, 0.04, 0.11, 0.05]), "Hide points")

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
    interactive_abp()
