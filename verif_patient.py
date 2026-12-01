import patient
import capnography
import spo2
import ecg
import pression_arterielle

ecg_data = ecg.generate_ecg(patient.get_parameters_for(ecg))
etCO2_data = capnography.generate_capno(patient.get_parameters_for(capnography))
spO2_data = spo2.generate_spo2(patient.get_parameters_for(spo2))
abp_data = pression_arterielle.generate_abp(patient.get_parameters_for(pression_arterielle))

print(ecg_data["readings"])
print(etCO2_data["readings"])
print(spO2_data["readings"])
print(abp_data["readings"])