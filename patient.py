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


# Pulse transit time: delay (s) between the R wave of the ECG and the start of the pulse wave.
# The pulse needs time to travel from the heart to the sensor.
ABP_DELAY = 0.18        #radial artery (wrist)
SPO2_DELAY = 0.25       #finger


#   Returns a dictionnary with only the parameters required by the module. 
def get_parameters_for(module):
    parameters = {}
    for key,value in PATIENT.items():
        if key in module.DEFAULT_PARAMS : 
            parameters[key]=value
    return parameters


# Returns the durations (in seconds) of heart beats for our patient 
def get_beat_durations():
    np.random.seed(PATIENT["seed"])
    n_beats = int(np.ceil(PATIENT["hrmean"]/60*PATIENT["time_to_draw"]*1.3))+2
    return beat_durations(n_beats,PATIENT["hrmean"],PATIENT["hrstd"],0.6)

