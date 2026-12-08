import math

import numpy as np
import matplotlib.pyplot as plt

from stream_export import StreamExporter, add_stream_button, causal_readings, make_chunk, measured_only

'''
capnosyn implementation —— synthetic capnogram (curve of the CO2 breathed out)
Written on the model of ecgsyn:

function [co2, iphases] = capnosyn(sfco2, N, anoise, rr_resp, rrstd, ieratio,
                                   etco2, etco2std, fico2, risetime, slope,
                                   falltime, deadspace, seed)

Outputs:
co2:      partial pressure of CO2 (mmHg), one element per sample
iphases:  array of the same length as co2, that marks the key points:
          0 = start of phase II (start of the rise when breathing out)
          1 = start of phase III (start of the alveolar plateau)
          2 = EtCO2 point (end of breath out, highest point of the plateau)
          3 = back to the baseline (end of the fall when breathing in)
          -1 = ordinary point

Inputs:
sfco2:    sampling frequency (Hz)
N:        number of breathing cycles to generate
anoise:   amplitude of the additive uniform noise (mmHg)
rr_resp:  mean respiratory rate (cycles/minute)
rrstd:    standard deviation of the respiratory rate (cycles/minute)
ieratio:  breath out length / breath in length, about 2 normally (I:E = 1:2)
etco2:    partial pressure of CO2 at the end of the breath out (mmHg), normal 35~45
etco2std: variation of the EtCO2 from one cycle to the next (mmHg)
fico2:    CO2 breathed in / baseline (mmHg), 0 normally, > 0 when rebreathing
risetime: length of the phase II rise (s), about 0.1~0.2 normally,
          longer in bronchospasm ("shark fin" shape)
slope:    slope of the phase III plateau (mmHg/s), small normally,
          steeper in obstructive disease
falltime: time constant of the phase 0 fall when breathing in (s)
deadspace:fraction of the breath out during which there is no CO2 yet
          (the gas of the anatomical dead space is breathed out first)
seed:     random seed; once fixed, the curve does not jump when the sliders move

Shape of a breathing cycle (breath in first, then breath out):

  CO2 |              Phase III      EtCO2
      |            ____________-----*
      |           /                  |
      |  Phase II/                   | Phase 0 (start of the next breath in, fast fall)
      | ________/                    |_________
      |  Phase I (breath in + dead space gas)
      +----------------------------------------> t
         |<- breath in Ti ->|<---- breath out Te ---->|
'''


def breathprocess(rr_resp, rrstd, N, rng, phi=0.7):
    '''
    Generates the respiratory rate (cycles/minute) of each cycle.
    Same idea as rrprocess in ecg, but with a simpler AR(1) process:
    rr[k] = rr_resp + phi*(rr[k-1]-rr_resp) + noise
    The closer phi is to 1, the more the successive cycles look alike
    (slower variation).
    The noise coefficient sqrt(1-phi^2) makes the overall standard deviation equal to rrstd.
    '''
    rr = np.empty(N)
    rr[0] = rr_resp + rrstd * rng.standard_normal()
    for k in range(1, N):
        rr[k] = (rr_resp + phi * (rr[k - 1] - rr_resp)
                 + math.sqrt(1 - phi ** 2) * rrstd * rng.standard_normal())
    return np.clip(rr, 2, 60)


def capnosyn(sfco2=100,
             N=10,
             anoise=0,
             rr_resp=15,
             rrstd=1,
             ieratio=2.0,
             etco2=38,
             etco2std=0.5,
             fico2=0,
             risetime=0.15,
             slope=1.0,
             falltime=0.1,
             deadspace=0.1,
             seed=None):

    rng = np.random.default_rng(seed)
    N = int(N)

    # Length of each cycle, split into breath in and breath out with the I:E ratio
    rr = breathprocess(rr_resp, rrstd, N, rng)
    T = 60.0 / rr
    Ti = T / (1 + ieratio)
    Te = T - Ti

    # The EtCO2 changes a little from one cycle to the next
    etk = etco2 + etco2std * rng.standard_normal(N)
    etk = np.maximum(etk, fico2 + 1)

    n = int(np.floor(np.sum(T) * sfco2))
    t = np.arange(n) / sfco2
    co2 = np.full(n, float(fico2))
    iphases = -np.ones(n, dtype=int)

    def mark(time, label):
        idx = int(round(time * sfco2))
        if 0 <= idx < n:
            iphases[idx] = label

    t0 = 0.0
    prev_end = float(fico2)   # CO2 at the end of the previous breath out, used for the fall
    for k in range(N):
        # ---------- Breath in: fall (phase 0) + baseline (phase I) ----------
        ins = (t >= t0) & (t < t0 + Ti[k])
        tau = t[ins] - t0
        co2[ins] = fico2 + (prev_end - fico2) * np.exp(-tau / falltime)
        if k > 0:
            mark(t0 + 3 * falltime, 3)

        # ---------- Breath out: dead space → rise (phase II) → plateau (phase III) ----------
        te0 = t0 + Ti[k]
        ex = (t >= te0) & (t < te0 + Te[k])
        u = t[ex] - te0

        rise = min(risetime, 0.7 * Te[k])          # the rise can not last longer than the breath out
        mid = deadspace * Te[k] + rise / 2         # middle of phase II
        # Smooth rise from 0 to 1, done roughly in [mid - rise/2, mid + rise/2]
        S = 0.5 * (1 + np.tanh((u - mid) / (rise / 4)))
        # Alveolar plateau: linear rise that reaches exactly the EtCO2 at the end of the breath out
        A = np.maximum(etk[k] - slope * (Te[k] - u), fico2)
        co2[ex] = fico2 + (A - fico2) * S

        mark(te0 + mid - rise / 2, 0)
        mark(te0 + mid + rise / 2, 1)
        mark(te0 + Te[k] - 1 / sfco2, 2)

        S_end = 0.5 * (1 + np.tanh((Te[k] - mid) / (rise / 4)))
        prev_end = fico2 + (etk[k] - fico2) * S_end
        t0 += T[k]

    # Adds a uniformly distributed measurement noise
    eta = 2 * rng.random(n) - 1
    co2 = np.maximum(co2 + anoise * eta, 0)

    return (co2, iphases)


PHASE_COLORS = ["#2878B5", "#2CA02C", "#D62728", "#9467BD"]
PHASE_LABELS = ["Phase II start", "Phase III start", "EtCO2", "Baseline"]


def monitor_readings(t, co2, iphases):
    '''
    Like a monitor, reads the EtCO2 and the respiratory rate from the curve.
    Returns a dictionary of numbers (None if the value can not be measured).
    '''
    t, co2, iphases = np.asarray(t), np.asarray(co2), np.asarray(iphases)
    idx = np.where(iphases == 2)[0]
    etco2 = float(np.mean(co2[idx])) if len(idx) >= 1 else None
    rr = float(60 / np.mean(np.diff(t[idx]))) if len(idx) >= 2 else None
    return {"etco2": etco2, "rr": rr}


def format_monitor(readings):
    '''Text shown in the black monitor-like box'''
    et = f"{readings['etco2']:5.0f}" if readings["etco2"] is not None else "   --"
    rr = f"{readings['rr']:5.0f}" if readings["rr"] is not None else "   --"
    return f"EtCO2 {et} mmHg\nRR    {rr} /min"


def main():
    sfco2 = 100
    co2, phases = capnosyn(sfco2=sfco2, N=5, seed=0)
    t = np.arange(len(co2)) / sfco2

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(t, co2, color="#E0A800", linewidth=1.6, label="CO2")
    for i in range(4):
        idx = np.where(phases == i)[0]
        ax.scatter(t[idx], co2[idx], color=PHASE_COLORS[i], s=25,
                   zorder=5, label=PHASE_LABELS[i])

    ax.set_title("Synthetic Capnogram", fontsize=17, fontweight="bold", pad=15)
    ax.set_xlabel("Time (seconds)", fontsize=12)
    ax.set_ylabel("CO2 (mmHg)", fontsize=12)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, 60)
    ax.grid(color="#DDDDDD", linewidth=0.5)
    ax.legend(loc="upper right", ncol=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig("synthetic_capnogram.png", dpi=300, bbox_inches="tight")


def calc_N(rr_resp, time_to_draw):
    # Generate a few more cycles, so that the curve fills the window
    # even if the breathing slows down
    return max(int(np.ceil(rr_resp / 60 * time_to_draw * 1.3)) + 2, 3)


# Preset parameters for common clinical situations
PRESETS = {
    "Normal": dict(rr_resp=15, etco2=38, risetime=0.15, slope=1.0,
                   fico2=0, ieratio=2.0),
    "Hyperventilation": dict(rr_resp=28, etco2=25, risetime=0.15, slope=1.0,
                             fico2=0, ieratio=1.5),
    "Hypoventilation": dict(rr_resp=7, etco2=60, risetime=0.15, slope=0.5,
                            fico2=0, ieratio=2.0),
    "Bronchospasm": dict(rr_resp=18, etco2=45, risetime=1.0, slope=6.0,
                         fico2=0, ieratio=3.0),
    "Rebreathing": dict(rr_resp=15, etco2=45, risetime=0.15, slope=1.0,
                        fico2=8, ieratio=2.0),
}


# ======================================================================
# Generation and export functions, usable without a graphical interface
# (called by the matplotlib interface below)
# ======================================================================

# Default parameters of a simulation
DEFAULT_PARAMS = {
    "time_to_draw": 20,
    "sfco2": 100,
    "rr_resp": 15,
    "rrstd": 1.0,
    "ieratio": 2.0,
    "etco2": 38,
    "etco2std": 0.5,
    "fico2": 0,
    "risetime": 0.15,
    "slope": 1.0,
    "anoise": 0.0,
    "seed": 0,
}

# Adjustable parameters: label and bounds (used for the matplotlib sliders)
PARAM_SPECS = {
    "time_to_draw": {"label": "Window (s)", "min": 5, "max": 60},
    "rr_resp": {"label": "Resp. rate (/min)", "min": 4, "max": 40},
    "rrstd": {"label": "RR std (/min)", "min": 0, "max": 5},
    "ieratio": {"label": "I:E ratio (1:x)", "min": 0.5, "max": 4},
    "etco2": {"label": "EtCO2 (mmHg)", "min": 10, "max": 80},
    "etco2std": {"label": "EtCO2 std (mmHg)", "min": 0, "max": 5},
    "risetime": {"label": "Phase II rise (s)", "min": 0.05, "max": 1.5},
    "slope": {"label": "Phase III slope (mmHg/s)", "min": 0, "max": 10},
    "fico2": {"label": "Baseline FiCO2 (mmHg)", "min": 0, "max": 15},
    "anoise": {"label": "Noise (mmHg)", "min": 0, "max": 3},
}

INT_PARAMS = {"sfco2", "seed"}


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
    if p["sfco2"] <= 0:
        raise ValueError("sfco2 doit être > 0")
    return p


def generate_capno(params=None, duration=None):
    '''
    Main function: parameters -> capnogram data.

    params : dictionary (partial or complete) of parameters, see DEFAULT_PARAMS.
    duration : length generated (s); time_to_draw by default (used by the stream export).
    Returns a dictionary that can be saved directly as JSON:
        signal     : "capnography"
        params     : complete parameters used
        readings   : values read like on a monitor (etco2, rr)
        t          : time (s)
        co2        : CO2 (mmHg)
        phases     : marker of each sample (-1, 0, 1, 2, 3)
        phase_labels : names of the markers 0..3
    '''
    p = check_params(params)
    span = p["time_to_draw"] if duration is None else duration
    co2, phases = capnosyn(
        sfco2=p["sfco2"],
        N=calc_N(p["rr_resp"], span),
        anoise=p["anoise"],
        rr_resp=p["rr_resp"],
        rrstd=p["rrstd"],
        ieratio=p["ieratio"],
        etco2=p["etco2"],
        etco2std=p["etco2std"],
        fico2=p["fico2"],
        risetime=p["risetime"],
        slope=p["slope"],
        seed=p["seed"],
    )
    t = np.arange(len(co2)) / p["sfco2"]

    # Keep only the requested window
    keep = t <= span
    t, co2, phases = t[keep], co2[keep], phases[keep]

    return {
        "signal": "capnography",
        "params": p,
        "readings": monitor_readings(t, co2, phases),
        "t": np.round(t, 4).tolist(),
        "co2": np.round(co2, 3).tolist(),
        "phases": phases.tolist(),
        "phase_labels": PHASE_LABELS,
    }


def stream_chunk(params, duration, k):
    '''
    Piece of curve for the stream export (see stream_export.py):
    `duration` seconds generated with the seed seed + k.
    Columns: value = CO2 (mmHg); etco2 (mmHg) and rr (/min) = monitor readings,
    updated at each end of breath out (EtCO2 point), measured on the last 20 s.
    '''
    p = dict(params)
    p["seed"] = int(p.get("seed", 0)) + k
    data = generate_capno(p, duration=duration)
    t, co2, phases = np.asarray(data["t"]), np.asarray(data["co2"]), np.asarray(data["phases"])
    readings = causal_readings(
        t, np.where(phases == 2)[0],
        lambda a, b: measured_only(monitor_readings(t[a:b], co2[a:b], phases[a:b])),
        window=20, decimals={"etco2": 1, "rr": 1})
    return make_chunk(t, {"value": data["co2"], **readings}, phases, data["phase_labels"])


# ======================================================================
# Interactive matplotlib interface
# ======================================================================

def interactive_capno(fig=None):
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
        data = generate_capno(params)
        state["data"] = data
        return (np.asarray(data["t"]), np.asarray(data["co2"]),
                np.asarray(data["phases"]))

    t, co2, phases = generate()

    # ----------------------------------
    # Figure
    # ----------------------------------

    standalone = fig is None
    if standalone:
        fig = plt.figure(figsize=(15, 8))
    ax = fig.add_subplot()
    fig.subplots_adjust(left=0.08, bottom=0.50, right=0.78, top=0.90)
    fig.suptitle("Interactive Capnography Simulator",
                 fontsize=18, fontweight="bold")

    line, = ax.plot(t, co2, color="#E0A800", linewidth=1.6)
    ax.set_title("Synthetic Capnogram (exhaled CO2)")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("CO2 (mmHg)")
    ax.grid(color="#DDDDDD", linewidth=0.5)

    markers = []
    for i in range(4):
        idx = np.where(phases == i)[0]
        markers.append(ax.scatter(t[idx], co2[idx], color=PHASE_COLORS[i],
                                  s=25, zorder=5, label=PHASE_LABELS[i]))
    ax.legend(loc="upper right", ncol=4, fontsize=9)

    # Monitor-like display
    monitor = fig.text(
        0.81, 0.78, "", fontsize=15, family="monospace",
        color="#E0A800", fontweight="bold",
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
    left_col, right_col = names[:5], names[5:]

    for row, name in enumerate(left_col):
        spec = PARAM_SPECS[name]
        create_slider(name, spec["label"], [0.14, 0.38 - row * 0.065, 0.28, 0.03],
                      spec["min"], spec["max"])
    for row, name in enumerate(right_col):
        spec = PARAM_SPECS[name]
        create_slider(name, spec["label"], [0.64, 0.38 - row * 0.065, 0.28, 0.03],
                      spec["min"], spec["max"])

    # ----------------------------------
    # Update
    # ----------------------------------

    def redraw():
        exporter.invalidate()   # the stream export follows the new parameters
        try:
            t, co2, phases = generate()
            line.set_data(t, co2)
            for i in range(4):
                idx = np.where(phases == i)[0]
                markers[i].set_offsets(
                    np.column_stack((t[idx], co2[idx]))
                    if len(idx) > 0 else np.empty((0, 2))
                )
            ax.set_xlim(0, params["time_to_draw"])
            ax.set_ylim(0, max(50, np.max(co2) + 8))
            monitor.set_text(format_monitor(state["data"]["readings"]))
            fig.canvas.draw_idle()
        except Exception as e:
            print("Capnogram generation error:", e)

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

    fig.text(0.81, 0.70, "Clinical presets", fontsize=14, fontweight="bold")
    radio_ax = fig.add_axes([0.81, 0.44, 0.18, 0.25])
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

    new_button = Button(fig.add_axes([0.89, 0.04, 0.09, 0.05]), "New breaths")

    def new_breaths(event):
        params["seed"] += 1
        redraw()

    new_button.on_clicked(new_breaths)

    # Stream export: the .jsonl file grows in real time until "Stop export" is clicked
    exporter = StreamExporter("capnography", lambda duration, k: stream_chunk(params, duration, k))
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
    interactive_capno()
