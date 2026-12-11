#This file contains the common parameters between all four graphs. 

import numpy as np
from spo2 import beat_durations

import scenarios
import history_management

"""


# default parameters of ABP simulation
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
    #"rr_resp": 12,
    "anoise": 0.0,
    "ABP_DELAY" = 0.18 
    #"seed": 0,
}

# default parameters of SPO2 simulation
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
    "SPO2_DELAY" :0.25
    "seed": 0,
}
"""

HEALTHY_WAVES = [
    ("P", -70, 1.2, 0.25),
    ("Q", -15, -5.0, 0.10),
    ("R", 0, 30.0, 0.10),
    ("S", 15, -7.5, 0.10),
    ("T", 100, 0.75, 0.40),
]
"""
# Paramètres par défaut d'une simulation
# (wave_P ... wave_T = amplitudes ai des ondes P, Q, R, S, T ; wave_ST, wave_U = ondes en plus,
#  0 = absentes ; fwave = ondes f de la fibrillation auriculaire (mV) ;
#  vf = amplitude (mV) de la fibrillation ventriculaire, 0 = pas de fibrillation ventriculaire)
DEFAULT_PARAMS = {
    "time_to_draw": 2,
    "anoise": 0.0,
    "hrmean": 100,
    "hrstd": 1.0,
    "lfhfratio": 0.6,
    "sfecg": 256,
    "sfint": 512,

    "fwave": 0.0,
    "vf": 0.0,
    "seed": 0,
}"""

#The values of this dictionnary are the base value of a patient, they will automatically set when reset.
PATIENT = {
    # General simulation settings
    "time_to_draw": 10,
    "seed": 0,

    # Cardiovascular parameters
    "hrmean": 75,
    "hrstd": 1,
    "sys": 120,
    "dia": 80,
    "ppv": 5,

    # Respiratory parameters
    "rr_resp": 13,
    "rrstd": 1.0,
    "ieratio": 2,
    "etco2": 38,
    "etco2std": 0.5,
    "fico2": 0,

    # Oxygenation parameters
    "sao2": 98,
    "cohb": 0,
    "SPO2_DELAY": 0.25, # Pulse transit time: delay (s) between the R wave of the ECG and the start of the pulse wave.

    # Peripheral perfusion parameters
    "pi": 3.0,
    "pvi": 5,

    # ECG morphology
    "ti": [w[1] for w in HEALTHY_WAVES],
    "ai": [w[2] for w in HEALTHY_WAVES],
    "bi": [w[3] for w in HEALTHY_WAVES],
    "sfecg": 256,
    "sfint": 512,
    "fwave": 0.0,
    "rrjitter": 0.0,
    "kind": "classic",
    "lfhfratio": 0.6,
    "anoise": 0.0,

    # Arterial pressure morphology
    "peakfrac": 0.3,
    "notch": 0.6,
    "tau": 1.5,
    "regurg": 0.0,
    "damping": 0.65,
    "fn": 20,
    "ABP_DELAY": 0.18,        #radial artery (wrist)  # The pulse needs time to travel from the heart to the sensor.
    

    # Capnography morphology
    "risetime": 0.15,
    "slope": 1.0,

    # Pulse oximetry parameters
    "reflect": 0.5,
    "motion": 0.0,

    # Desaturation
    "desat": 0,
    "desat_t": 40,
    "desat_dur": 40,

    # Random waves added by hand in the ECG and ABP windows
    "ecg_random_waves": [],
    "abp_random_waves": [],
    "abp_wave_height": 0.0,
    "abp_wave_seed": 0,
}

Patient_history = history_management.PatientHistory(PATIENT) #initial patient 


SCENARIOS = {
    "Normal": {},
    "Hypovolemic shock": {"hrmean": 120, "rr_resp": 24, "sys": 85, "dia": 55, "ppv": 22,
                          "tau": 1.0, "notch": 0.3, "pi": 1.0, "pvi": 25, "reflect": 0.3,
                          "etco2": 30},
    "Hypoxemia": {"hrmean": 105, "rr_resp": 28, "sao2": 85, "pi": 2.0, "etco2": 32, "ieratio": 1.5},
    "Hypertension": {"hrmean": 80, "sys": 170, "dia": 100, "tau": 1.8, "notch": 0.5},
    "Bronchospasm": {"hrmean": 110, "rr_resp": 18, "sao2": 92, "etco2": 45, "risetime": 1.0,
                     "slope": 6.0, "ieratio": 3.0},
    "Aortic stenosis": {"hrmean": 70, "sys": 105, "dia": 80, "peakfrac": 0.6, "notch": 0.15},
    "Aortic regurgitation": {"hrmean": 80, "sys": 160, "dia": 45, "peakfrac": 0.25, "notch": 0.1,
                             "tau": 1.2, "regurg": 0.6},
    "Low perfusion": {"hrmean": 95, "sao2": 96, "pi": 0.3, "reflect": 0.2, "anoise": 0.03},
    "CO poisoning": {"hrmean": 100, "rr_resp": 20, "sao2": 75, "cohb": 22},
    #the monitor window is 10 s at most, so the desaturation happens at the end of the window
    "Desaturation": {"hrmean": 95, "rr_resp": 6, "etco2": 50, "desat": 20, "desat_t": 9, "desat_dur": 10},
    "Hyperventilation": {"hrmean": 90, "rr_resp": 28, "etco2": 25, "ieratio": 1.5},
    "Hypoventilation": {"hrmean": 65, "rr_resp": 7, "etco2": 60, "slope": 0.5},
    "Rebreathing": {"etco2": 45, "fico2": 8},
    #measurement problems, not diseases: the patient is normal but a sensor is disturbed
    "Motion artifact": {"motion": 1.5},
    "Underdamped line": {"damping": 0.12, "fn": 8},
    "Overdamped line": {"damping": 1.5, "fn": 8},
    #heart: wave_P ... wave_T are the amplitudes of the ECG waves (normal: P 1.2, Q -5, R 30, S -7.5, T 0.75)
    #AF, VF, STEMI and stroke come from castille's presets (ecgsyn_4.py)
    "Sinus bradycardia": {"hrmean": 45},
    "Sinus tachycardia": {"hrmean": 140, "rr_resp": 18},
    #no P wave, f waves on the baseline, every beat has a random length (on all the curves)
    "Atrial fibrillation": {"hrmean": 110, "hrstd": 2, "rrjitter": 0.22, "fwave": 0.06, "wave_P": 0},
    #cardiac arrest: no beats, so no pulse; the team ventilates the patient, EtCO2 is very low
    "Ventricular fibrillation": {"rr_resp": 12, "etco2": 10, "kind":"vf", "rrjitter":0.30, "fwave":0.6, "waves":[]},
    #deep Q wave, smaller R, ST segment raised like a dome (wave_ST)
    "Myocardial infarction (STEMI)": {"hrmean": 85, "hrstd": 1.5, "wave_Q": -8, "wave_R": 26,
                                      "wave_S": -3, "wave_T": 0.9, "wave_ST": 0.7},
    "Myocardial ischemia": {"hrmean": 90, "wave_T": -1.5},
    #"cerebral" T waves (inverted), U wave, slow heart with a high variability
    "Stroke": {"hrmean": 58, "hrstd": 2.5, "lfhfratio": 0.8, "wave_T": -0.9, "wave_U": 0.6},
    "Hyperkalemia": {"hrmean": 70, "wave_P": 0.3, "wave_T": 1.8},
}


#Scenarios grouped by the curve they change the most (used by the scenario list of moniteur.py).
#Every scenario of SCENARIOS must be in one category.
CATEGORIES = {
    "Base patient": ["Normal"],
    "Heart (ECG)": ["Sinus bradycardia", "Sinus tachycardia", "Atrial fibrillation",
                    "Ventricular fibrillation", "Myocardial infarction (STEMI)",
                    "Myocardial ischemia", "Stroke", "Hyperkalemia"],
    "Arterial pressure": ["Hypovolemic shock", "Hypertension", "Aortic stenosis", "Aortic regurgitation"],
    "Oxygenation (SpO2)": ["Hypoxemia", "Low perfusion", "CO poisoning", "Desaturation"],
    "Breathing (capnography)": ["Bronchospasm", "Hyperventilation", "Hypoventilation", "Rebreathing"],
    "Measurement artifacts": ["Motion artifact", "Underdamped line", "Overdamped line"],
}


def add_saved_scenario(name, changes):
    SCENARIOS[name] = changes
    CATEGORIES.setdefault("Saved scenarios", []).append(name)


for saved_name, saved_changes in scenarios.load_scenarios().items():
    add_saved_scenario(saved_name, saved_changes)


def get_scenario(sickness):
    """
    Updates automatically and returns all patient values
    """
    values = dict(PATIENT)
    values.update(SCENARIOS[sickness])
    Patient_history.update(values, "Update to a " + sickness + " senario")
    return Patient_history.patient


#   Returns a dictionnary with only the parameters required by the module. 
#   values : another patient dictionnary (for example a modified copy of PATIENT), PATIENT by default.
#   A value outside the bounds of the module (set in another window, ex. a 60 s SpO2 window for the ECG)
#   is brought back to the nearest bound, so that every window can still open.
def get_parameters_for(module, values=None):
    if values is None:
        values = Patient_history.patient
    parameters = {}
    for key,value in values.items():
        if key in module.DEFAULT_PARAMS :
            spec = module.PARAM_SPECS.get(key)
            if spec:
                value = min(max(value, spec["min"]), spec["max"])
            parameters[key]=value
    return parameters

def update_parameters_history(values, description=None) :
    Patient_history.update(values, description)
    
# Returns the durations (in seconds) of heart beats for our patient 
# values : another patient dictionnary, PATIENT by default.
def get_beat_durations(values=None):
    if values is None:
        values = Patient_history.patient
    np.random.seed(values["seed"])
    n_beats = int(np.ceil(values["hrmean"]/60*values["time_to_draw"]*1.3))+2
    durations = beat_durations(n_beats,values["hrmean"],values["hrstd"],0.6)
    #Atrial fibrillation: every beat gets a random length ("irregularly irregular" rhythm).
    #It is done here, so the ECG, the pressure and the pulse have the same irregular beats.
    if values.get("rrjitter", 0) > 0:
        durations = durations * (1 + values["rrjitter"] * np.random.randn(len(durations)))
        durations = np.maximum(durations, 0.25)
    return durations

