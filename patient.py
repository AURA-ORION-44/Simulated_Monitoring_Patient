#This file contains the common parameters between all four graphs. 


#The values of this dictionnary are the base value of a patient, they will automatically set when reset.

PATIENT = {
    "hrmean" : 75,          #Cardiac frequence (bpm)
    "hrstd" : 1,            #CF variability (bpm)
    "rr_resp" : 13,         #respiratory rate
    "ieratio" : 2,          #BreathIn/BreathOut ratio
    "time_to_draw" : 10,    #Displayed window of time (s)
    "seed" : 0,             #Random seed.
}



def get_parameters_for(module):
    '''Returns a dictionnary with only the parameters required by the module. '''
    parameters = {}
    for key,value in PATIENT.items():
        if key in module.DEFAULT_PARAMS : 
            parameters[key]=value
    return parameters






