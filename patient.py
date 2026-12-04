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

