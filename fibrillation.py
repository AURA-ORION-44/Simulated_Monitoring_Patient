'''Fibrillation signals: f waves of atrial fibrillation and curve of ventricular fibrillation.'''

import numpy as np
from scipy import signal

# Frequency of the ventricular fibrillation oscillations (Hz)
VF_FREQUENCY = 5.0
# Irregularity of the oscillations (fraction of VF_FREQUENCY, no unit)
VF_IRREGULARITY = 0.3
# Length of the transition from the normal rhythm to the fibrillation (s)
VF_ONSET_DURATION = 0.3


def _lowpass_noise(n, fs, fc, rng, burn_s=4.0):
    '''Low-pass gaussian noise (cutoff fc, Hz), standard deviation 1 (filter transient thrown away)'''
    nb = int(burn_s * fs)
    sos = signal.butter(2, fc, btype="low", fs=fs, output="sos")
    x = signal.sosfilt(sos, rng.standard_normal(n + nb))[nb:]
    return x / (np.std(x) + 1e-12)


def fibrillation_signal(n, fs, freq=6.0, irregularity=0.25, rng=None):
    '''
    Chaotic oscillation normalized in [-1, 1]:
    instantaneous frequency drifting around 'freq' (Hz), non-sinusoidal shape
    (harmonics 2 and 3) and irregular amplitude envelope.
    '''
    if rng is None:
        rng = np.random.default_rng()
    f = freq * (1 + irregularity * _lowpass_noise(n, fs, 0.8, rng))
    f = np.clip(f, 0.3 * freq, 2.0 * freq)
    phase = 2 * np.pi * np.cumsum(f) / fs + 2 * np.pi * rng.random()
    x = np.sin(phase) + 0.4 * np.sin(2 * phase + 1.3) + 0.2 * np.sin(3 * phase + 0.4)
    env = np.clip(1 + 0.5 * _lowpass_noise(n, fs, 0.5, rng), 0.25, None)
    x = env * x
    return x / np.max(np.abs(x))


def vfsyn(sfecg=256, duration=6, amp=0.6, freq=VF_FREQUENCY, irregularity=VF_IRREGULARITY, anoise=0):
    '''
    Ventricular fibrillation: no QRS complex, disorganized oscillations
    from 3 to 7 Hz. amp = amplitude (mV): ~0.6 coarse VF, ~0.15 fine VF.
    '''
    n = int(duration * sfecg)
    s = amp * fibrillation_signal(n, sfecg, freq, irregularity)
    return s + anoise * (2 * np.random.rand(n) - 1)


def add_ventricular_fibrillation(ecg_signal, peaks, sfecg, *, amplitude, start, rng):
    '''
    Returns new copies of ecg_signal and peaks where the ventricular fibrillation
    replaces the normal rhythm from `start` (s), after a short transition.
    '''
    t = np.arange(len(ecg_signal)) / sfecg
    fibrillation = amplitude * fibrillation_signal(len(ecg_signal), sfecg, VF_FREQUENCY, VF_IRREGULARITY, rng=rng)
    weight = np.clip((t - start) / VF_ONSET_DURATION, 0, 1)

    new_signal = (1 - weight) * ecg_signal + weight * fibrillation
    new_peaks = np.where(t >= start, -1, peaks)

    return new_signal, new_peaks
