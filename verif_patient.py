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

# ------------------------------------------------------------
# Same heart for the 3 cardiac curves: one list of beat durations T
# ------------------------------------------------------------
import numpy as np

T = patient.get_beat_durations()
starts = np.concatenate(([0.0], np.cumsum(T)[:-1]))   # start time of each beat

ecg_data = ecg.generate_ecg(patient.get_parameters_for(ecg), T=T)
# The pulse reaches the wrist (ABP) and the finger (SpO2) a little after the R wave
abp_data = pression_arterielle.generate_abp(patient.get_parameters_for(pression_arterielle),
                                            T=T, delay=patient.ABP_DELAY)
spO2_data = spo2.generate_spo2(patient.get_parameters_for(spo2), T=T, delay=patient.SPO2_DELAY)


# Times (s) of the samples that carry a given mark
def mark_times(data, marks_key, mark):
    t = np.array(data["t"])
    marks = np.array(data[marks_key])
    return t[marks == mark]


r_peaks = mark_times(ecg_data, "peaks", 2)      # 2 = R in the ECG
abp_feet = mark_times(abp_data, "marks", 0)     # 0 = foot of the pressure wave
spo2_feet = mark_times(spO2_data, "marks", 0)   # 0 = foot of the pleth wave

print()
print(f"Shared rhythm: first beats (s), ABP delay {patient.ABP_DELAY} s, SpO2 delay {patient.SPO2_DELAY} s")
print(f"{'beat':>4} {'start':>7} {'R ECG':>7} {'ABP foot':>9} {'SpO2 foot':>10} {'ABP-R':>7} {'SpO2-R':>7}")
for k in range(6):
    print(f"{k:>4} {starts[k]:7.3f} {r_peaks[k]:7.3f} {abp_feet[k]:9.3f} {spo2_feet[k]:10.3f}"
          f" {abp_feet[k] - r_peaks[k]:7.3f} {spo2_feet[k] - r_peaks[k]:7.3f}")

print()
print(f"HR ECG  : {ecg_data['readings']['hr']:.1f} /min")
print(f"HR ABP  : {abp_data['readings']['hr']:.1f} /min")
print(f"PR SpO2 : {spO2_data['readings']['pr']:.1f} /min")
