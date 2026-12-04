#This file contains the common parameters between all four graphs. 

import numpy as np
from spo2 import beat_durations




#The values of this dictionnary are the base value of a patient, they will automatically set when reset.
PATIENT = {
    "hrmean" : 75,          #Cardiac frequence (bpm)
    "hrstd" : 1,            #CF variability (bpm)
    "rr_resp" : 13,         #respiratory rate
    "ieratio" : 2,          #BreathIn/BreathOut ratio
    "time_to_draw" : 10,    #Displayed window of time (s)
    "seed" : 0,             #Random seed.
}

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
    #heart: wave_P ... wave_T are the amplitudes of the ECG waves (normal: P 1.2, T 0.75)
    "Sinus bradycardia": {"hrmean": 45},
    "Sinus tachycardia": {"hrmean": 140, "rr_resp": 18},
    #approximation: no P wave and a very irregular rhythm (the same irregular beats on all curves)
    "Atrial fibrillation": {"hrmean": 110, "hrstd": 10, "wave_P": 0},
    "Hyperkalemia": {"hrmean": 70, "wave_P": 0.3, "wave_T": 1.8},
    "Myocardial ischemia": {"hrmean": 90, "wave_T": -1.5},
}


#Scenarios grouped by the curve they change the most (used by the scenario list of moniteur.py).
#Every scenario of SCENARIOS must be in one category.
CATEGORIES = {
    "Base patient": ["Normal"],
    "Heart (ECG)": ["Sinus bradycardia", "Sinus tachycardia", "Atrial fibrillation",
                    "Hyperkalemia", "Myocardial ischemia"],
    "Arterial pressure": ["Hypovolemic shock", "Hypertension", "Aortic stenosis", "Aortic regurgitation"],
    "Oxygenation (SpO2)": ["Hypoxemia", "Low perfusion", "CO poisoning", "Desaturation"],
    "Breathing (capnography)": ["Bronchospasm", "Hyperventilation", "Hypoventilation", "Rebreathing"],
    "Measurement artifacts": ["Motion artifact", "Underdamped line", "Overdamped line"],
}

def get_scenario(sickness):
    values = dict(PATIENT)
    values.update(SCENARIOS[sickness])
    return values


# Pulse transit time: delay (s) between the R wave of the ECG and the start of the pulse wave.
# The pulse needs time to travel from the heart to the sensor.
ABP_DELAY = 0.18        #radial artery (wrist)
SPO2_DELAY = 0.25       #finger


#   Returns a dictionnary with only the parameters required by the module. 
#   values : another patient dictionnary (for example a modified copy of PATIENT), PATIENT by default.
def get_parameters_for(module, values=None):
    if values is None:
        values = PATIENT
    parameters = {}
    for key,value in values.items():
        if key in module.DEFAULT_PARAMS : 
            parameters[key]=value
    return parameters


# Returns the durations (in seconds) of heart beats for our patient 
# values : another patient dictionnary, PATIENT by default.
def get_beat_durations(values=None):
    if values is None:
        values = PATIENT
    np.random.seed(values["seed"])
    n_beats = int(np.ceil(values["hrmean"]/60*values["time_to_draw"]*1.3))+2
    return beat_durations(n_beats,values["hrmean"],values["hrstd"],0.6)

