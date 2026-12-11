#This file shows the four curves of the same patient in one window, like a bedside monitor.
#Run it with: .venv/bin/python moniteur.py

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons, TextBox

import patient
import ecg
import pression_arterielle
import spo2
import capnography
import scenarios


# Colors of the curves (close to the colors used in each module, dark enough on white)
ECG_COLOR = "#C62828"
ABP_COLOR = "#D84315"
PLETH_COLOR = "#0097A7"
CO2_COLOR = "#B8860B"
BACKGROUND = "white"        # white like the other windows of monitor.py
TEXT_COLOR = "black"
GRID_COLOR = "#CCCCCC"

# The value boxes on the right stay black, like the screen of a real monitor,
# so their texts use brighter colors
PANEL_BACKGROUND = "black"
PANEL_COLORS = ["#FF5252", "#FF8A65", "#00E5FF", "#FFD000"]      # ECG, ABP, SpO2, CO2

# Color of each category title in the scenario list (the color of the curve it changes the most)
CATEGORY_COLORS = {
    "Heart (ECG)": ECG_COLOR,
    "Arterial pressure": ABP_COLOR,
    "Oxygenation (SpO2)": PLETH_COLOR,
    "Breathing (capnography)": CO2_COLOR,
    "Measurement artifacts": "#666666",
}

# Sliders: patient key -> (label, min, max). The bounds are accepted by the four modules.
SLIDERS = {
    "time_to_draw": ("Window (s)", 5, 10),
    "hrmean": ("Heart rate (BPM)", 40, 180),
    "hrstd": ("HR variability (BPM)", 0, 10),
    "rr_resp": ("Resp. rate (/min)", 6, 40),
}


# Generates the four curves for one patient dictionnary.
# The three cardiac curves share the same beat durations T (same heart),
# the pressure and the pleth come a little after the R wave (pulse transit time).
def generate_all(values):
    T = patient.get_beat_durations(values)
    #print("is okay")
    data = {
        "ecg": ecg.generate_ecg(patient.get_parameters_for(ecg, values), T=T),
        "abp": pression_arterielle.generate_abp(patient.get_parameters_for(pression_arterielle, values),
                                                T=T),
        "spo2": spo2.generate_spo2(patient.get_parameters_for(spo2, values),
                                   T=T),
        "capno": capnography.generate_capno(patient.get_parameters_for(capnography, values)),
    }
    # Random waves added in the ECG and ABP windows (Occasional / Regular / Frequent buttons)
    if values.get("ecg_random_waves"):
        ecg_params = data["ecg"]["params"]
        data["ecg"]["ecg"] = ecg.add_random_waves(data["ecg"]["t"], data["ecg"]["ecg"], values["ecg_random_waves"], rng=np.random.default_rng(ecg_params["sfecg"] + int(ecg_params["time_to_draw"] * 1000)))
    if values.get("abp_random_waves"):
        t = np.asarray(data["abp"]["t"])
        p, centers = pression_arterielle.add_random_pressure_waves(t, np.asarray(data["abp"]["p"]), values["abp_random_waves"], height_offset=values["abp_wave_height"], seed=values["abp_wave_seed"])
        data["abp"]["p"] = p
        data["abp"]["readings"] = pression_arterielle.monitor_readings(t, p, np.asarray(data["abp"]["marks"]))
    # Ventricular fibrillation: the heart does not pump any more -> no pressure wave and no pulse
    if values["kind"] == "vf":
        flatten(data["abp"], "p", 15)       # the pressure falls to ~15 mmHg
        flatten(data["spo2"], "pleth", 0)
    data["ecg"]["readings"].update(ecg_analysis(data["ecg"]))
    return data


# Replaces a curve by a flat line (no pulse) and its readings by None ("--" on the monitor)
def flatten(data, key, level):
    n = len(data["t"])
    data[key] = [level] * n
    data["marks"] = [-1] * n
    for name in data["readings"]:
        data["readings"][name] = None


# Rhythm and alarms read on the ECG, like a monitor ("SINUS RHYTHM", "ST ELEVATION"...)
# The measures are the ones of the ECG window (ecg.ecg_readings).
def ecg_analysis(ecg_data):
    t = np.asarray(ecg_data["t"])
    kind = "vf" if ecg_data["params"]["kind"] == "vf" else "sinus"
    measures = ecg.ecg_readings(t, np.asarray(ecg_data["ecg"]), np.asarray(ecg_data["peaks"]),
                                t[-1], ecg_data["peak_labels"], kind)
    return {"rhythm": measures["rhythm"], "alarm": ", ".join(measures["alarms"]) or None}


# Formats a number for the values panel ("--" when the value can not be measured)
def show(value, digits=0):
    if value is None:
        return "--"
    return f"{value:.{digits}f}"


# Text of the values panel, one entry per curve: (text, color)
def panel_texts(data):
    r_ecg = data["ecg"]["readings"]
    r_abp = data["abp"]["readings"]
    r_spo2 = data["spo2"]["readings"]
    r_co2 = data["capno"]["readings"]
    return [
        (f"HR      {show(r_ecg['hr'])} /min\n{r_ecg['rhythm']}" + (f"\n{r_ecg['alarm']}" if r_ecg["alarm"] else ""),
         ECG_COLOR),
        (f"ART {show(r_abp['sys'])}/{show(r_abp['dia'])}\n    ({show(r_abp['map'])}) mmHg", ABP_COLOR),
        (f"SpO2    {show(r_spo2['spo2'])} %\nPR      {show(r_spo2['pr'])}", PLETH_COLOR),
        (f"EtCO2   {show(r_co2['etco2'])}\nRR      {show(r_co2['rr'])} /min", CO2_COLOR),
    ]


# fig : matplotlib figure where the monitor is drawn (used by monitor.py);
#       None = opens its own window (plt.show()).
def interactive_monitor(fig=None, values=patient.Patient_history.patient):

    values = patient.Patient_history.patient
    # a value set in another window can be outside the bounds of the Scope sliders (ex. a 60 s SpO2 window)
    for key, (label, vmin, vmax) in SLIDERS.items():
        values[key] = min(max(values[key], vmin), vmax)
    state = {"dirty": False}            # True when a slider moved but the curves are not updated yet

    # ----------------------------------
    # Figure: four curves on the left, values on the right, sliders at the bottom
    # ----------------------------------

    standalone = fig is None
    if standalone:
        fig = plt.figure(figsize=(15, 9))
    fig.set_facecolor(BACKGROUND)
    fig.suptitle("Patient monitor: ECG, arterial pressure, SpO2, capnography",
                 fontsize=16, fontweight="bold", color=TEXT_COLOR)

    names = ["ecg", "abp", "spo2", "capno"]
    colors = [ECG_COLOR, ABP_COLOR, PLETH_COLOR, CO2_COLOR]
    ylabels = ["ECG (mV)", "ABP (mmHg)", "Pleth (%)", "CO2 (mmHg)"]

    axes = []
    for i in range(4):
        ax = fig.add_axes([0.07, 0.75 - i * 0.165, 0.68, 0.15],
                          sharex=axes[0] if axes else None, facecolor=BACKGROUND)
        ax.set_ylabel(ylabels[i], color=colors[i])
        ax.tick_params(colors="#444444", labelbottom=(i == 3))
        ax.grid(color=GRID_COLOR, linewidth=0.5)
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)
        axes.append(ax)
    axes[3].set_xlabel("Time (seconds)", color="#444444")

    lines = [axes[i].plot([], [], color=colors[i], linewidth=1.4)[0] for i in range(4)]
    r_lines = []    # thin vertical lines at each R wave, on all curves

    panel = []
    for i in range(4):
        panel.append(fig.text(0.78, 0.80 - i * 0.165, "", fontsize=15, family="monospace",
                              fontweight="bold", color=PANEL_COLORS[i],
                              bbox=dict(facecolor=PANEL_BACKGROUND, edgecolor="#555555",
                                        boxstyle="round,pad=0.5")))

    # ----------------------------------
    # Update: new curves from the current values
    # ----------------------------------

    def redraw():
        state["dirty"] = False
        data = generate_all(values)

        curves = [
            (data["ecg"]["t"], data["ecg"]["ecg"]),
            (data["abp"]["t"], data["abp"]["p"]),
            (data["spo2"]["t"], data["spo2"]["pleth"]),
            (data["capno"]["t"], data["capno"]["co2"]),
        ]
        for i in range(4):
            t, y = curves[i]
            lines[i].set_data(t, y)
            margin = 0.1 * (max(y) - min(y)) or 1.0     # flat curve (no pulse): 1 unit around it
            axes[i].set_ylim(min(y) - margin, max(y) + margin)
        axes[0].set_xlim(0, values["time_to_draw"])

        # R waves of the ECG, drawn on all curves to see the delay of the pulse
        for line in r_lines:
            line.remove()
        r_lines.clear()
        t_ecg = np.array(data["ecg"]["t"])
        r_times = t_ecg[np.array(data["ecg"]["peaks"]) == 2]
        for ax in axes[:3]:
            for r in r_times:
                r_lines.append(ax.axvline(r, color="#777777", linewidth=0.6, linestyle=":"))

        for i, (text, color) in enumerate(panel_texts(data)):
            panel[i].set_text(text)
        fig.canvas.draw_idle()

    # ----------------------------------
    # Sliders: the ECG is slow, so the curves are updated when the mouse button is released
    # ----------------------------------

    sliders = {}
    for row, (key, (label, vmin, vmax)) in enumerate(SLIDERS.items()):
        slider_ax = fig.add_axes([0.17, 0.17 - row * 0.04, 0.45, 0.025], facecolor="#DDDDDD")
        slider = Slider(slider_ax, label, vmin, vmax, valinit=values[key], color="#4A90D9")
        slider.label.set_color(TEXT_COLOR)
        slider.valtext.set_color(TEXT_COLOR)
        sliders[key] = slider

    def on_slider_changed(value):
        for key, slider in sliders.items():
            values[key] = slider.val
        state["dirty"] = True

    def on_release(event):
        if state["dirty"]:
            patient.update_parameters_history(values)
            
            redraw()

    for slider in sliders.values():
        slider.on_changed(on_slider_changed)
    fig.canvas.mpl_connect("button_release_event", on_release)

    # ----------------------------------
    # Buttons
    # ----------------------------------

    reset_button = Button(fig.add_axes([0.70, 0.02, 0.08, 0.05]), "Reset")

    def reset(event):
        for slider in sliders.values():
            slider.eventson = False     # no update for each slider, only one at the end
            slider.reset()
            slider.eventson = True
        values.clear()
        values.update(patient.PATIENT)
        patient.update_parameters_history(values, "Reset") #update history
        
        check_only(normal)              # the scenario list goes back to "Normal"
        redraw()

    reset_button.on_clicked(reset)

    new_button = Button(fig.add_axes([0.80, 0.02, 0.10, 0.05]), "New beats")

    def new_beats(event):
        values["seed"] += 1
        patient.update_parameters_history(values, "New_breats ie new seed")
        
        redraw()

    new_button.on_clicked(new_beats)

    # ----------------------------------
    # Clinical scenarios: the "Scenarios" button opens a list sorted by category,
    # where only one box can be checked
    # ----------------------------------

    normal = list(patient.SCENARIOS)[0]     # "Normal", the first scenario

    scenario_text = fig.text(0.80, 0.16, f"Scenario: {normal}", fontsize=10, color=TEXT_COLOR)
    scenario_button = Button(fig.add_axes([0.80, 0.09, 0.18, 0.05]), "Scenarios")

    # The list is drawn over the values panel (zorder 10) and hidden until the button is clicked.
    # Each category has a colored title and its own CheckButtons (one box per scenario).
    list_ax = fig.add_axes([0.78, 0.20, 0.21, 0.75], facecolor="#F2F2F2")
    list_ax.set_xticks([])
    list_ax.set_yticks([])
    list_ax.set_zorder(10)

    groups = []                         # (CheckButtons, scenario names) of each category
    titles = []                         # category titles, removed when the list is drawn again
    state["scenario"] = normal          # scenario checked in the list

    # Draws the list from patient.CATEGORIES (again after a scenario is saved)
    def build_list():
        for group, names in groups:
            group.ax.remove()
        for title in titles:
            title.remove()
        groups.clear()
        titles.clear()
        n_rows = sum(len(names) + 1 for names in patient.CATEGORIES.values()) + 1
        row = 0.75 / n_rows                 # height of one line of the list (figure coordinates)
        top = 0.95 - row                    # height of the next category title
        for category, names in patient.CATEGORIES.items():
            n = len(names)
            titles.append(list_ax.text(0.79, top, category, transform=fig.transFigure, va="center",
                                       fontsize=10, fontweight="bold",
                                       color=CATEGORY_COLORS.get(category, TEXT_COLOR)))
            # CheckButtons spreads its boxes evenly: with n + 1 rows, the first box is one row under the title
            group_ax = fig.add_axes([0.79, top - (n + 1) * row, 0.19, (n + 1) * row])
            group_ax.set_zorder(11)
            group_ax.patch.set_visible(False)
            for spine in group_ax.spines.values():
                spine.set_visible(False)
            group = CheckButtons(group_ax, names, actives=[name == state["scenario"] for name in names],
                                 label_props={"color": [TEXT_COLOR] * n, "fontsize": [10] * n},
                                 frame_props={"edgecolor": [TEXT_COLOR] * n},
                                 check_props={"facecolor": ["#4A90D9"] * n})
            group.on_clicked(choose_scenario)
            groups.append((group, names))
            top -= (n + 1) * row

    def show_list(visible):
        list_ax.set_visible(visible)
        for group, names in groups:
            group.ax.set_visible(visible)
            group.active = visible      # a hidden list must not react to clicks
        fig.canvas.draw_idle()

    scenario_button.on_clicked(lambda event: show_list(not list_ax.get_visible()))

    # Checks the box of `name` and unchecks all the others, in every category
    def check_only(name):
        for group, names in groups:
            group.eventson = False      # changing the boxes here must not call choose_scenario
            for i, label in enumerate(names):
                group.set_active(i, label == name)
            group.eventson = True
        state["scenario"] = name
        scenario_text.set_text(f"Scenario: {name}")

    def choose_scenario(name):
        # clicking the box that is already checked unchecks it: back to "Normal"
        for group, names in groups:
            if name in names and not group.get_status()[names.index(name)]:
                name = normal
        check_only(name)
        show_list(False)
        window = values["time_to_draw"]          # keep the window chosen by the user
        values.clear()
        values.update(patient.get_scenario(name))

        values["time_to_draw"] = window
        for key, slider in sliders.items():
            slider.eventson = False               # move the sliders without updating each time
            slider.set_val(values[key])
            slider.eventson = True
        redraw()

    build_list()
    show_list(False)

    name_box = TextBox(fig.add_axes([0.66, 0.09, 0.08, 0.05]), "", initial="")
    save_button = Button(fig.add_axes([0.745, 0.09, 0.05, 0.05]), "Save")

    def save_current_scenario(event):
        name = name_box.text.strip()
        if name in patient.SCENARIOS:
            scenario_text.set_text(f"'{name}' already exists")
        else:
            try:
                changes = scenarios.save_scenario(name, values, patient.PATIENT)
            except ValueError as error:
                scenario_text.set_text(str(error))
            else:
                patient.add_saved_scenario(name, changes)
                build_list()
                check_only(name)
                show_list(False)
                name_box.set_val("")
        fig.canvas.draw_idle()

    save_button.on_clicked(save_current_scenario)

    redraw()
    if standalone:
        plt.show()
    else:
        fig.widgets_refs = dict(locals())   # keeps the sliders and buttons alive (see monitor.py)

    # returned so that a test script can move the sliders (the window is closed here)
    return fig, sliders, reset, new_beats


if __name__ == "__main__":
    interactive_monitor()
