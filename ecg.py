import math
import numpy as np
from scipy.fft import ifft
from scipy import signal
import scipy.integrate as integrate
import sys

from stream_export import StreamExporter, add_stream_button, causal_readings, make_chunk
import patient

J = 1j

# ======================================================================
# PRESETS CLINIQUES
# ======================================================================
# Chaque onde = (nom, ti [degrés], ai, bi), comme les listes ti/ai/bi d'ecgsyn.
# Repère : l'amplitude réelle d'une onde dans le modèle est ~ ai * bi^2
# (R = 30 * 0.1^2 = 0.30 ; T = 0.75 * 0.4^2 = 0.12 ; Q = -5 * 0.1^2 = -0.05).
#
# kind = "sinus" : rythme organisé, généré par ecgsyn (modèle dynamique PQRST)
# kind = "vf"    : fibrillation ventriculaire, pas de QRS -> généré par vfsyn
#
# Paramètres propres aux troubles du rythme :
#   rrjitter : irrégularité battement par battement des intervalles RR (fraction de RR)
#   fwave    : amplitude (mV) des ondes fibrillatoires. En FA : ondes f sur la ligne de base.
#              En FV : amplitude de toute la courbe (grosses mailles ~0.6 mV, fines ~0.15 mV).

HEALTHY_WAVES = [
    ("P", -70, 1.2, 0.25),
    ("Q", -15, -5.0, 0.10),
    ("R", 0, 30.0, 0.10),
    ("S", 15, -7.5, 0.10),
    ("T", 100, 0.75, 0.40),
]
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
    "rrjitter": 0.0,
    "ti": [w[1] for w in HEALTHY_WAVES],
    "ai": [w[2] for w in HEALTHY_WAVES],
    "bi": [w[3] for w in HEALTHY_WAVES],
    "fwave": 0.0,
    "kind": "classic",
    "seed": 0,
}

# Valeurs par défaut d'un preset (= cœur sain) ; chaque preset ne liste que ses écarts
PRESET_BASE = dict(kind="sinus", hrmean=70, hrstd=1.0, lfhfratio=0.6,
                   rrjitter=0.0, fwave=0.0, anoise=0.0, waves=HEALTHY_WAVES)

PRESETS = {
    "Healthy heart": dict(),

    # Pas d'onde P (activité auriculaire désorganisée), RR "irrégulièrement irrégulier",
    # ondes f (4-8 Hz) sur la ligne de base, fréquence ventriculaire souvent rapide.
    "Atrial fibrillation": dict(
        hrmean=110, hrstd=2.0, rrjitter=0.22, fwave=0.06,
        waves=[("P", -70, 0.0, 0.25)] + HEALTHY_WAVES[1:]),

    # Plus aucun QRS ni onde T : oscillations chaotiques 3-7 Hz d'amplitude variable.
    "Ventricular fibrillation": dict(
        kind="vf", rrjitter=0.30, fwave=0.6, waves=[]),

    # Tachycardie sinusale : rythme rapide et très régulier, repos P-T raccourci
    # (le modèle comprime déjà les ondes avec la fréquence).
    "Tachycardia": dict(
        hrmean=150, hrstd=0.5, lfhfratio=0.3),

    # Infarctus avec sus-décalage du segment ST (STEMI) : onde Q pathologique profonde
    # et large, R diminuée, segment ST surélevé en dôme englobant l'onde T.
    "Myocardial infarction (STEMI)": dict(
        hrmean=85, hrstd=1.5,
        waves=[("P", -70, 1.2, 0.25),
               ("Q", -15, -8.0, 0.12),
               ("R", 0, 26.0, 0.10),
               ("S", 15, -3.0, 0.10),
               ("T", 100, 0.9, 0.40),
               ("ST", 45, 0.7, 0.30)]),

    # AVC : ondes T « cérébrales » (larges, inversées, tardives), QT allongé,
    # onde U, bradycardie sinusale avec variabilité élevée.
    "Stroke (AVC)": dict(
        hrmean=58, hrstd=2.5, lfhfratio=0.8,
        waves=[("P", -70, 1.2, 0.25),
               ("Q", -15, -5.0, 0.10),
               ("R", 0, 30.0, 0.10),
               ("S", 15, -7.5, 0.10),
               ("T", 125, -0.9, 0.40),
               ("U", 172, 0.6, 0.25)]),
}

DEFAULT_PRESET = "Healthy heart"
DEFAULT_WAVE_NAMES = ["P", "Q", "R", "S", "T", "U", "V", "W"]


def preset_params(name):
    '''Paramètres complets d'un preset : PRESET_BASE (cœur sain) + écarts du preset'''
    if name not in PRESETS:
        raise ValueError(f"preset inconnu : {name!r}. Choix : {list(PRESETS)}")
    return {**PRESET_BASE, **PRESETS[name]}


def ecg_from_preset(name, sfecg=256, duration=10, sfint=512, **overrides):
    '''
    Génère l'ECG d'un preset. Les arguments explicites (hrmean=..., fwave=...) l'emportent.
    ex. s, peaks = ecg_from_preset("Atrial fibrillation", duration=8)
    '''
    p = preset_params(name)
    p.update(overrides)
    if p["kind"] == "vf":
        s = vfsyn(sfecg, duration + 1, p["fwave"], irregularity=p["rrjitter"],
                  anoise=p["anoise"])
        return s, -np.ones(len(s))
    ti = [w[1] for w in p["waves"]]
    ai = [w[2] for w in p["waves"]]
    bi = [w[3] for w in p["waves"]]
    return ecgsyn(sfecg, calc_N(p["hrmean"], duration), p["anoise"], p["hrmean"],
                  p["hrstd"], p["lfhfratio"], sfint, ti, ai, bi,
                  rrjitter=p["rrjitter"], fwave=p["fwave"])


# ======================================================================
# FIBRILLATION (ondes f de la FA, courbe de la FV)
# ======================================================================

def _lowpass_noise(n, fs, fc, rng, burn_s=4.0):
    '''Bruit gaussien passe-bas (coupure fc, Hz), d'écart-type 1 (transitoire du filtre jeté)'''
    nb = int(burn_s * fs)
    sos = signal.butter(2, fc, btype="low", fs=fs, output="sos")
    x = signal.sosfilt(sos, rng.standard_normal(n + nb))[nb:]
    return x / (np.std(x) + 1e-12)


def fibrillation_signal(n, fs, freq=6.0, irregularity=0.25, rng=None):
    '''
    Oscillation chaotique normalisée dans [-1, 1] :
    fréquence instantanée qui dérive autour de 'freq' (Hz), forme non sinusoïdale
    (harmoniques 2 et 3) et enveloppe d'amplitude irrégulière.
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


def vfsyn(sfecg=256, duration=6, amp=0.6, freq=5.0, irregularity=0.3, anoise=0):
    '''
    Fibrillation ventriculaire : aucun complexe QRS, oscillations désorganisées
    de 3 à 7 Hz. amp = amplitude (mV) : ~0.6 grosses mailles, ~0.15 fines mailles.
    '''
    n = int(duration * sfecg)
    s = amp * fibrillation_signal(n, sfecg, freq, irregularity)
    return s + anoise * (2 * np.random.rand(n) - 1)

# ======================================================================
# VAGUES PONCTUELLES ALÉATOIRES (artefacts / irrégularités ajoutés à la demande)
# ======================================================================

RANDOM_WAVE_JITTER = 0.5   # irrégularité des intervalles (0 = parfaitement périodique)


def random_wave_times(duration, rate_per_min, jitter=RANDOM_WAVE_JITTER, rng=None):
    '''Instants (s) d'apparition : en moyenne rate_per_min par minute, intervalles irréguliers'''
    if rng is None:
        rng = np.random.default_rng()
    if rate_per_min <= 0:
        return np.array([])
    mean = 60.0 / rate_per_min
    times = []
    t0 = rng.uniform(0, mean)          # première vague à un instant aléatoire
    while t0 < duration:
        times.append(t0)
        t0 += max(mean * (1 + jitter * rng.standard_normal()), 0.1 * mean)
    return np.array(times)


def add_random_waves(t, s, waves, rng=None, return_times=False):
    """Ajoute des bosses gaussiennes et peut renvoyer leurs instants centraux."""
    if rng is None:
        rng = np.random.default_rng()
    t = np.asarray(t, dtype=float)
    s = np.array(s, dtype=float, copy=True)
    centers = []
    if len(t) == 0:
        return (s, centers) if return_times else s
    for w in waves:
        times = random_wave_times(
            t[-1], w["rate"], w.get("jitter", RANDOM_WAVE_JITTER), rng
        )
        for t0 in times:
            centers.append(float(t0))
            amp = w["amp"] * (1 + 0.3 * rng.standard_normal())
            sd = max(w["width"] * (1 + 0.2 * rng.standard_normal()), 0.005)
            i0, i1 = np.searchsorted(t, [t0 - 4 * sd, t0 + 4 * sd])
            s[i0:i1] += amp * np.exp(-0.5 * ((t[i0:i1] - t0) / sd) ** 2)
    return (s, centers) if return_times else s

'''
ecgsyn implementation
function [s, ipeaks] = ecgsyn(sfecg,N,Anoise,hrmean,hrstd,lfhfratio,sfint,ti,ai,bi)
sfecg: sampling freq ecg
N: heart beat number
anoise: additive noise
hrmean
hrstd
lfhfratio: LF/HF ratio
sfint: internal sampling frequency
ti: angles of extremea [-70 -15 0 15 100] degrees
ai = z-position of extrema [1.2 -5 30 -7.5 0.75]
bi = Gaussian width of peaks [0.25 0.1 0.1 0.1 0.4]
rrjitter: (ajout) irrégularité RR battement par battement, fraction de RR (FA : ~0.2)
fwave: (ajout) amplitude (mV) des ondes fibrillatoires ajoutées à la ligne de base
fwave_freq: (ajout) fréquence centrale des ondes f (Hz)

====================================================================
Original copyrights:

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program; if not, write to the Free Software
Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA

ecgsyn.m and its dependents are freely availble from Physionet -
http://www.physionet.org/ - please report any bugs to the authors above.
====================================================================
'''
def ecgsyn(sfecg=256,
           N=256,
           anoise=0,
           hrmean=60,
           hrstd=1,
           lfhfratio=0.6,
           sfint=512,
           ti=[-70, -15, 0, 15, 100],
           ai=[1.2, -5, 30, -7.5, 0.75], # PQRST
           bi=[0.25, 0.1, 0.1, 0.1, 0.4], # PQRST
           rrjitter=0.0,
           fwave=0.0,
           fwave_freq=6.0,
           T=None
           ):

    # rr: rr process
    # sfint: Internal sampling frequency[Hertz]
    # Order of extrema: [P Q R S T]
    # ti = angles of extrema[radians]
    # ai = z - position of extrema
    # bi = Gaussian width of peaks
    # T = beat durations (s) shared with the other curves; None = random rr process

    # adjust extrema parameters for mean heart rate
    hrfact = math.sqrt(hrmean / 60)
    hrfact2 = math.sqrt(hrfact)
    bi = [b*hrfact for b in bi]

    ti = [tii*np.pi/180 for tii in ti]
    # Convert angular positions to radians

    # Preserve original ECGSYN scaling for PQRST,
    # while supporting additional waves.
    if len(ti) >= 5:

        ti = ti.copy()

        ti[0] *= hrfact2
        ti[1] *= hrfact
        ti[3] *= hrfact
        ti[4] *= hrfact2

    # check that sfint is an integer multiple of sfecg
    q = np.round(sfint/sfecg)
    qd = sfint//sfecg
    if not q == qd:
        print('sfint must be integer multiple of sfecg')
        return

    # define frequency parameters for rr process
    # flo and fhi correspond to the Mayer waves and ressp.PIratory rate respectively
    flo = 0.1
    fhi = 0.25
    flostd = 0.01
    fhistd = 0.01

    dt = 1 / sfint
    if T is None:
        # calculate time scales for rr and total output
        sampfreqrr = 1
        trr = 1 / sampfreqrr
        tstep = 1 / sfecg
        rrmean = (60 / hrmean)
        Nrr = 2 ** (math.ceil(np.log2(N * rrmean / trr)))

        # compute rr process
        rr0 = rrprocess(flo, fhi, flostd, fhistd, lfhfratio, hrmean, hrstd, sampfreqrr, Nrr)

        # upsample rr time series from 1 Hz to sfint Hz
        idx = np.arange(0.0, len(rr0), 1.0)
        idx_interp = np.arange(0.0, len(rr0), 1/sfint)
        rr = np.interp(idx_interp, idx, rr0)

        # make the rr n time series
        rrn = np.zeros(len(rr))
        tecg = 0

        i = 0
        while i < len(rr):
            rr_beat = rr[i]
            if rrjitter > 0:
                # intervalle RR irrégulier battement par battement (ex. fibrillation atriale)
                rr_beat = max(rr_beat * (1 + rrjitter * np.random.randn()), 0.2)
            tecg += rr_beat
            ip = int(np.round(tecg / dt))-1
            for ii in np.arange(i, ip):
                if ii >= len(rr):
                    break
                rrn[ii] = rr_beat
            i = ip
    else:
        # shared rhythm: no random rr process, the beats last exactly T[k]
        # (an irregular rhythm, like atrial fibrillation, is already in T)
        rrn = rr_from_durations(T, sfint)
        rr = rrn
    Nt = len(rr)-1

    x0 = [1, 0, 0.04]
    Tspan = np.arange(0, (Nt)*dt, dt)

    '''ode with dop853'''
    # solver = integrate.ode(desrivecgsyn)
    # solver.set_integrator('dop853')
    # solver.set_f_params([], rrn, sfint, ti, ai, bi)
    # t0 = 0.0
    # solver.set_initial_value(x0, t0)
    # X0 = np.empty((len(Tspan), 3))
    # X0[0] = x0
    # k = 1
    # while solver.successful() and solver.t < (Nt-1)*dt:
    #     solver.integrate(Tspan[k])
    #     X0[k] = solver.y
    #     k += 1

    X0 = integrate.odeint(desrivecgsyn, x0, Tspan, args=([], rrn, sfint, ti, ai, bi))

    # downsample to required sfecg
    X = X0[::int(q)]

    # extract R - peaks times

    ipeaks = detectpeaks(X, ti, sfecg, ai)

    # Scale signal to line between - 0.4 and 1.2 mV
    z = [xx[2] for xx in X]
    zmin = np.min(z)
    zmax = np.max(z)
    zrange = zmax - zmin
    z = (z - zmin) * (1.6) / zrange - 0.4

    # ondes fibrillatoires (FA) : ajoutées après la mise à l'échelle, donc en mV réels
    if fwave > 0:
        z = z + fwave * fibrillation_signal(len(z), sfecg, fwave_freq, 0.3)

    # include additive uniformly distributed measurement noise
    eta = 2 * np.random.rand(len(z)) - 1
    s = z + anoise * eta

    return (s, ipeaks)

def rr_from_durations(T, sfint):
    # One value per internal sample: the duration of the beat in progress.
    # Beat k covers the samples from round(start_k * sfint) to round(end_k * sfint).
    T = np.asarray(T, dtype=float)
    bounds = np.round(np.concatenate(([0.0], np.cumsum(T))) * sfint).astype(int)
    return np.repeat(T, np.diff(bounds))

def rrprocess(flo, fhi, flostd, fhistd, lfhfratio, hrmean, hrstd, sfrr, n):
    w1 = 2*np.pi*flo
    w2 = 2*np.pi*fhi
    c1 = 2*np.pi*flostd
    c2 = 2*np.pi*fhistd
    sig2 = 1
    sig1 = lfhfratio
    rrmean = 60/hrmean
    rrstd = 60*hrstd/(hrmean*hrmean)

    df = sfrr/n
    w = np.arange(0, n)*2*np.pi*df
    dw1 = w-w1
    dw2 = w-w2

    Hw1 = sig1*np.exp(-0.5*(dw1/c1)**2)/np.sqrt(2*np.pi*c1**2)
    Hw2 = sig2*np.exp(-0.5*(dw2/c2)**2)/np.sqrt(2*np.pi*c2**2)
    Hw = Hw1 + Hw2
    Hw0 = []
    for h in Hw[0:n//2]:
        Hw0.append(h)
    for h in Hw[n//2-1::-1]:
        Hw0.append(h)
    Sw = [sfrr/2*np.sqrt(h) for h in Hw0]

    ph0 = 2*np.pi*np.random.rand(n//2-1)
    ph = []
    ph.append(0)
    for v in ph0:
        ph.append(v)
    ph.append(0)
    for v in ph0[::-1]:
        ph.append(-v)
    SwC = [Sw[m]*np.exp(J*ph[m]) for m in range(len(Sw))]
    x = (1/n)*np.real(ifft(SwC))

    xstd = np.std(x)

    ratio = rrstd/xstd

    rr = rrmean + x*ratio

    return rr

def detectpeaks(X, thetap, sfecg, ai):
    N = len(X)
    n_peaks = len(thetap)

    detected = -1 * np.ones(N)

    theta = np.array([
        np.arctan2(X[m][1], X[m][0])
        for m in range(N)
    ])

    ind0 = -1 * np.ones(N)

    # Associate angular positions with waveform peaks
    for i in range(N - 1):
        for j in range(n_peaks):

            target = thetap[j]

            if theta[i] <= target <= theta[i + 1]:
                if abs(target - theta[i]) < abs(theta[i + 1] - target):
                    ind0[i] = j
                else:
                    ind0[i + 1] = j

    d = max(2, int(np.ceil(sfecg / 64)))

    z = np.array([xx[2] for xx in X])

    # Find the local extremum corresponding to each wave
    for i in range(n_peaks):

        # onde absente (ex. onde P en fibrillation atriale) : rien à marquer
        if abs(ai[i]) < 0.05:
            continue

        indices = np.where(ind0 == i)[0]

        for idx in indices:

            start = max(0, idx - d)
            end = min(N, idx + d + 1)

            segment = z[start:end]

            # Positive amplitude -> maximum
            # Negative amplitude -> minimum
            if ai[i] >= 0:
                peak_idx = start + np.argmax(segment)
            else:
                peak_idx = start + np.argmin(segment)

            detected[peak_idx] = i

    return detected

def desrivecgsyn(y0, t, flag, rr, sfint, ti, ai, bi):
# def desrivecgsyn(t, y0, flag, rr, sfint, ti, ai, bi):
    # function dxdt = derivsecgsyn(t, x, flag, rr, sfint, ti, ai, bi)
    # dxdt = derivsecgsyn(t, x, flag, rr, sampfreq, ti, ai, bi)
    # ODE file for generating the synthetic ECG
    # This file provides dxdt = F(t, x) taking input paramters:
    # rr: rr process
    # sfint: Internal sampling frequency[Hertz]
    # Order of extrema: [P Q R S T]
    # ti = angles of extrema[radians]
    # ai = z - position of extrema
    # bi = Gaussian width of peaks

    # Copyright(c) 2003 by Patrick McSharry & Gari Clifford, All Rights Reserved
    # See IEEE Transactions On Biomedical Engineering, 50(3), 289 - 294, March 2003.
    # Contact P.McSharry(patrick AT mcsharry DOT net) or % G.D.Clifford(gari AT mit DOT edu)

    xi = np.cos(ti)
    yi = np.sin(ti)
    ta = np.arctan2(y0[1], y0[0])
    r0 = 1
    a0 = 1.0 - np.sqrt(y0[0] ** 2 + y0[1]**2 ) / r0
    ip = int(np.floor(t * sfint))
    ip = np.clip(ip, 0, len(rr)-1)
    w0 = 2 * np.pi / rr[ip]

    w0 = 2 * np.pi / rr[ip]

    fresp = 0.25
    zbase = 0.005 * np.sin(2 * np.pi * fresp * t)

    dx1dt = a0 * y0[0] - w0 * y0[1]
    dx2dt = a0 * y0[1] + w0 * y0[0]

    # dti = np.remainder(ta - ti, 2 * np.pi)
    #dti = [ta-tii for tii in ti]
    dti = np.arctan2(
    np.sin(ta - np.asarray(ti)),
    np.cos(ta - np.asarray(ti)))
    for m in range(len(dti)):
        if dti[m] >= 0:
            dti[m] = np.remainder(dti[m], 2*np.pi)
        else:
            dti[m] = -np.remainder(-dti[m],2*np.pi)

    dx3dt = -np.sum([ai[m]*dti[m]*np.exp(-0.5*(dti[m]/bi[m])**2) for m in range(len(ai))]) - 1.0*(y0[2]-zbase)

    return [dx1dt, dx2dt, dx3dt]


def calc_N(hrmean,time_to_draw):
    return max(np.ceil(hrmean/60*time_to_draw),3)


# ======================================================================
# MONITEUR : mesures « vitales » tirées du tracé ECG, comme sur un moniteur de chevet
# ======================================================================

STATUS_COLORS = {"ok": "#3CFF6B", "warning": "#FFC933", "critical": "#FF4C4C"}
_LEVEL_RANK = {"ok": 0, "warning": 1, "critical": 2}


def ecg_readings(t, s, peaks, window, names, kind="sinus"):
    '''
    Mesures du moniteur, calculées uniquement sur la partie visible (t <= window) :
        hr      fréquence cardiaque (battements/min) = 60 / RR moyen entre les pics R
        rr_ms   intervalle RR moyen (ms)
        rr_cv   irrégularité : écart-type / moyenne des RR
        st      niveau du segment ST (mV), mesuré 40 ms après l'onde S (J+40),
                par rapport à la ligne de base du segment PR ; médiane des battements
        qt      intervalle QT (ms) : début de Q -> fin de T (méthode de la tangente)
        qtc     QT corrigé (formule de Bazett : QT / racine(RR en s))
        rhythm  libellé du rythme ; level : "ok" | "warning" | "critical" ; alarms : liste

    names : noms des ondes dans l'ordre des indices de 'peaks' (["P","Q","R","S","T",...]).
    Les ondes absentes du preset (ex. pas d'onde P) sont tout simplement non mesurées.
    '''
    out = dict(hr=None, rr_ms=None, rr_cv=None, st=None, qt=None, qtc=None,
               rhythm="ANALYSING...", level="ok", alarms=[])

    if kind == "vf":
        out.update(rhythm="VENTRICULAR FIBRILLATION", level="critical",
                   alarms=["NO ORGANIZED RHYTHM"])
        return out

    fs = 1.0 / (t[1] - t[0])
    visible = t <= window

    def marks(name):
        if name not in names:
            return np.array([], dtype=int)
        return np.where((peaks == names.index(name)) & visible)[0]

    R, Q, S, T, P = marks("R"), marks("Q"), marks("S"), marks("T"), marks("P")
    if len(R) < 2:
        return out

    # ---------- fréquence cardiaque ----------
    rr = np.diff(t[R])
    rr_mean = float(np.mean(rr))
    out["hr"] = 60.0 / rr_mean
    out["rr_ms"] = rr_mean * 1000
    out["rr_cv"] = float(np.std(rr) / rr_mean)

    # ---------- ST et QT, battement par battement ----------
    st_list, qt_list = [], []
    for k, r in enumerate(R):
        end = R[k + 1] if k + 1 < len(R) else len(s)

        # ligne de base = segment PR, juste avant l'onde Q
        q = Q[(Q < r) & (Q > r - round(0.15 * fs))]
        base_i = q[-1] - round(0.02 * fs) if len(q) else r - round(0.06 * fs)
        if base_i < 0:
            continue
        base = s[base_i]

        # ST : 40 ms après l'onde S (sinon 80 ms après R)
        sj = S[(S > r) & (S < r + round(0.15 * fs))]
        st_i = sj[0] + round(0.04 * fs) if len(sj) else r + round(0.08 * fs)
        if st_i < len(s):
            st_list.append(s[st_i] - base)

        # QT : méthode de la tangente sur la pente la plus raide qui suit le sommet de T
        tp = T[(T > r) & (T < end)]
        if len(tp):
            a = tp[0]
            b = min(a + round(0.12 * fs), end - 1)
            if b - a >= 3:
                d = np.gradient(s[a:b + 1]) * fs                   # mV/s
                m = int(np.argmin(d) if s[a] >= base else np.argmax(d))
                if abs(d[m]) > 1e-3:
                    t_end = t[a + m] + (base - s[a + m]) / d[m]
                    q_on = q[-1] - round(0.02 * fs) if len(q) else r - round(0.04 * fs)
                    qt = t_end - t[max(q_on, 0)]
                    if 0.2 < qt < 0.7:
                        qt_list.append(qt)

    if st_list:
        out["st"] = float(np.median(st_list))
    if qt_list:
        qt = float(np.median(qt_list))
        out["qt"] = qt * 1000
        out["qtc"] = qt / np.sqrt(rr_mean) * 1000

    # ---------- rythme et alarmes ----------
    hr, cv = out["hr"], out["rr_cv"]
    p_defined = "P" in names
    p_present = (len(P) > 0) if p_defined else True

    level = "ok"
    alarms = []

    def raise_level(new):
        nonlocal level
        if _LEVEL_RANK[new] > _LEVEL_RANK[level]:
            level = new

    if cv >= 0.10 and not p_present:
        rhythm = "ATRIAL FIBRILLATION"
        raise_level("warning")
    elif hr > 100:
        rhythm = "SINUS TACHYCARDIA" if p_present else "TACHYCARDIA"
        raise_level("warning")
    elif hr < 60:
        rhythm = "SINUS BRADYCARDIA" if p_present else "BRADYCARDIA"
        raise_level("warning")
    elif cv >= 0.10:
        rhythm = "IRREGULAR RHYTHM"
        raise_level("warning")
    else:
        rhythm = "SINUS RHYTHM"

    if out["st"] is not None:
        # seuils volontairement prudents : mesure sur une seule dérivation simulée,
        # et les ondes f de la FA font varier le niveau de ST de quelques centièmes de mV
        if out["st"] >= 0.20:
            alarms.append("ST ELEVATION")
            raise_level("critical")
        elif out["st"] <= -0.15:
            alarms.append("ST DEPRESSION")
            raise_level("warning")
    if out["qtc"] is not None and out["qtc"] > 480:     # QTc > 480 ms : allongé ; > 500 : à risque
        alarms.append("LONG QT")
        raise_level("critical" if out["qtc"] > 500 else "warning")

    out.update(rhythm=rhythm, level=level, alarms=alarms)
    return out


def format_readings(r):
    '''Texte à valeurs fixes du moniteur (police monospace)'''
    def f(v, fmt, dash):
        return dash if v is None else fmt.format(v)
    return (f"HR   {f(r['hr'], '{:4.0f}', '  --')} /min\n"
            f"RR   {f(r['rr_ms'], '{:4.0f}', '  --')} ms\n"
            f"ST  {f(r['st'], '{:+5.2f}', '   --')} mV\n"
            f"QT   {f(r['qt'], '{:4.0f}', '  --')} ms\n"
            f"QTc  {f(r['qtc'], '{:4.0f}', '  --')} ms")


def format_status(r):
    '''Libellé du rythme + alarmes'''
    return "\n".join([r["rhythm"]] + r["alarms"])


# ======================================================================
# Génération sans interface graphique : paramètres -> données de l'ECG
# (utilisée par patient.py, verif_patient.py et moniteur.py, avec le rythme partagé T)
# ======================================================================

PEAK_LABELS = ["P", "Q", "R", "S", "T"]

# Ondes en plus, ajoutées seulement si leur amplitude wave_ST / wave_U n'est pas 0 :
# nom -> (angle en degrés, largeur), comme ti et bi dans ecgsyn (valeurs des presets STEMI et AVC)


# Paramètres réglables : libellé et bornes
PARAM_SPECS = {
    "time_to_draw": {"label": "Window of time (s)", "min": 0.1, "max": 10},
    "hrmean": {"label": "Heart rate (BPM)", "min": 40, "max": 180},
    "hrstd": {"label": "HR standard deviation", "min": 0, "max": 10},
    "lfhfratio": {"label": "LF/HF ratio", "min": 0.1, "max": 3},
    "anoise": {"label": "Noise amplitude", "min": 0, "max": 0.5},
    "wave_P": {"label": "P amplitude", "min": -20, "max": 30},
    "wave_Q": {"label": "Q amplitude", "min": -20, "max": 30},
    "wave_R": {"label": "R amplitude", "min": -20, "max": 50},
    "wave_S": {"label": "S amplitude", "min": -20, "max": 30},
    "wave_T": {"label": "T amplitude", "min": -20, "max": 30},
    "wave_ST": {"label": "ST amplitude", "min": -20, "max": 30},
    "wave_U": {"label": "U amplitude", "min": -20, "max": 30},
    "fwave": {"label": "AF f waves (mV)", "min": 0, "max": 0.3},
    "vf": {"label": "VF amplitude (mV)", "min": 0, "max": 1},
}

INT_PARAMS = {"sfecg", "sfint", "seed"}


def check_params(params=None):
    '''
    Complète les paramètres donnés avec les valeurs par défaut et les vérifie.
    Lève ValueError si un paramètre est inconnu ou hors bornes.
    '''
    p = dict(DEFAULT_PARAMS)
    for name, value in (params or {}).items():
        if name not in DEFAULT_PARAMS:
            raise ValueError(f"Paramètre inconnu : {name}")
        #print (name, ":", value)
        #value = int(value) if name in INT_PARAMS else float(value)
        spec = PARAM_SPECS.get(name)
        #if spec and not spec["min"] <= value <= spec["max"]:
        #    raise ValueError(f"{name} doit être entre {spec['min']} et {spec['max']}")
        p[name] = value
    if p["sfecg"] <= 0 or p["sfint"] <= 0 or p["sfint"] % p["sfecg"] != 0:
        raise ValueError("sfint doit être un multiple entier de sfecg")
    return p


def generate_ecg(params=None, duration=None, T=None):
    '''
    Fonction principale : paramètres -> données de l'ECG.

    params : dictionnaire (partiel ou complet) de paramètres, voir DEFAULT_PARAMS.
    duration : durée générée (s) ; par défaut time_to_draw.
    T : durées des battements (s) partagées avec les autres courbes ; None = tirées ici.
    Renvoie un dictionnaire directement sérialisable en JSON :
        signal      : "ecg"
        params      : paramètres complets utilisés
        readings    : valeurs lues comme sur un moniteur (hr)
        t           : temps (s)
        ecg         : amplitude de l'ECG (mV)
        peaks       : marqueur de chaque échantillon (-1, 0..4 = P, Q, R, S, T, puis ST, U si présentes)
        peak_labels : nom des marqueurs
    '''
    p = check_params(params)
    span = p["time_to_draw"] if duration is None else duration
    # graine fixe : mêmes paramètres -> même courbe
    np.random.seed(p["seed"])

    # Ondes P, Q, R, S, T (comme les valeurs par défaut d'ecgsyn) + ondes en plus si demandées
    labels = list(PEAK_LABELS)
    ti = p["ti"]
    ai = p["ai"]
    bi = p["bi"]

    if p["kind"] == "vf":
        # Fibrillation ventriculaire : plus de battements, donc ni T ni ondes repérées
        n = int(span * p["sfecg"]) + 1
        rng = np.random.default_rng(p["seed"])
        s =  0.6 * fibrillation_signal(n, p["sfecg"], freq=5.0, irregularity=0.3, rng=rng)
        peaks = -np.ones(n)
    else:
        s, peaks = ecgsyn(
            sfecg=p["sfecg"],
            N=calc_N(p["hrmean"], span),
            anoise=p["anoise"],
            hrmean=p["hrmean"],
            hrstd=p["hrstd"],
            lfhfratio=p["lfhfratio"],
            sfint=p["sfint"],
            ti=ti,
            ai=ai,
            bi=bi,
            fwave=p["fwave"],
            T=T,
        )
    s = np.asarray(s)
    peaks = np.asarray(peaks).astype(int)
    #if p["wave_P"] == 0:
    #    peaks[peaks == 0] = -1      # pas d'onde P (ex. fibrillation auriculaire) : pas de point P
    t = np.arange(len(s)) / p["sfecg"]

    # On ne garde que la fenêtre demandée
    keep = t <= span
    t, s, peaks = t[keep], s[keep], peaks[keep]

    return {
        "signal": "ecg",
        "params": p,
        "readings": {"hr": heart_rate(t, peaks)},
        "t": np.round(t, 4).tolist(),
        "ecg": np.round(s, 4).tolist(),
        "peaks": peaks.tolist(),
        "peak_labels": labels,
    }


def heart_rate(t, peaks, r_index=2):
    '''Fréquence cardiaque (/min) à partir des pics R, None s'il y en a moins de 2'''
    r = np.where(np.asarray(peaks) == r_index)[0]
    return float(60 / np.mean(np.diff(np.asarray(t)[r]))) if len(r) >= 2 else None


# ======================================================================
# EXPORT EN FLUX (bouton « Start export », voir stream_export.py)
# ======================================================================

# Lectures du moniteur exportées : nom -> nombre de décimales (None = texte / liste)
ECG_STREAM_READINGS = {"hr": 1, "rr_ms": 0, "rr_cv": 3, "st": 3, "qt": 0, "qtc": 0,
                       "rhythm": None, "level": None, "alarms": None}

# Unités des colonnes exportées (écrites dans la ligne « parameters »)
ECG_STREAM_UNITS = {"value": "mV", "hr": "/min", "rr_ms": "ms", "rr_cv": "SD/mean of RR",
                    "st": "mV", "qt": "ms", "qtc": "ms (Bazett)",
                    "ti": "degrees", "ai": "z amplitude", "bi": "Gaussian width", "random_waves": "rate /min, amp mV, width s"}


def ecg_stream_chunk(params, waves, duration,random_waves=()):
    '''
    Morceau de `duration` secondes pour l'export en flux, généré avec les paramètres
    actuels de l'interface :
        params : hrmean, hrstd, lfhfratio, rrjitter, fwave, anoise, kind, sfecg, sfint
        waves  : liste de (nom, ti, ai, bi) des ondes actives
    Colonnes : value = ECG (mV) + lectures du moniteur (ECG_STREAM_READINGS), mises à jour
    à chaque pic R (toutes les secondes s'il n'y a pas d'onde R, ex. fibrillation
    ventriculaire), mesurées sur les 10 dernières secondes de courbe.
    mark = nom de l'onde (P, Q, R, S, T, ST, U...) au sommet de chaque onde.
    '''
    p = params
    names = [w[0] for w in waves]
    sfecg = int(p["sfecg"])
    if p["kind"] == "vf":
        sig = vfsyn(sfecg=sfecg, duration=duration + 1, amp=p["fwave"],
                    irregularity=p["rrjitter"], anoise=p["anoise"])
        peaks = -np.ones(len(sig))
    else:
        sig, peaks = ecgsyn(
            sfecg=sfecg, N=calc_N(p["hrmean"], duration) + 2, anoise=p["anoise"],
            hrmean=p["hrmean"], hrstd=p["hrstd"], lfhfratio=p["lfhfratio"],
            sfint=int(p["sfint"]),
            ti=[w[1] for w in waves], ai=[w[2] for w in waves], bi=[w[3] for w in waves],
            rrjitter=p["rrjitter"], fwave=p["fwave"])
    sig = np.asarray(sig, dtype=float)
    peaks = np.asarray(peaks).astype(int)
    t = np.arange(len(sig)) / sfecg
    
    if random_waves:
        sig = add_random_waves(t, sig, random_waves)

    keep = t < duration
    t, sig, peaks = t[keep], sig[keep], peaks[keep]

    if p["kind"] != "vf" and "R" in names:
        update_idx = np.where(peaks == names.index("R"))[0]
    else:
        update_idx = np.arange(0, len(t), sfecg)

    def measure(a, b):
        if b - a < 2:
            return {}
        return ecg_readings(t[a:b], sig[a:b], peaks[a:b], t[b - 1], names, p["kind"])

    readings = causal_readings(t, update_idx, measure, window=10, decimals=ECG_STREAM_READINGS)
    return make_chunk(t, {"value": np.round(sig, 4).tolist(), **readings}, peaks, names)


def interactive_ecg(fig=None):
    '''
    Interface interactive complète.
    fig : figure matplotlib où dessiner l'interface (utilisé par monitor.py) ;
          None = ouvre sa propre fenêtre (plt.show()).
    '''

    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, Button, RadioButtons
    import numpy as np

    # ==========================================
    # CONFIGURATION
    # ==========================================

    MAX_PEAKS = 8
    
    params = patient.get_parameters_for(sys.modules[__name__])
    #print("paramters from history charged")
    on_start = True
    ti = params["ti"]
    bi = params["bi"]
    ai = params["ai"]

    random_waves = patient.Patient_history.patient["ecg_random_waves"]   # saved with the patient (history, scenarios)

    # Each wave is independently configurable (rempli par le preset au démarrage)

    wave_names = list(DEFAULT_WAVE_NAMES)

    peak_colors = [
        "#2878B5",
        "#E69F00",
        "#D62728",
        "#2CA02C",
        "#9467BD",
        "#17BECF",
        "#8C564B",
        "#E377C2"
    ]

    # ==========================================
    # ECG GENERATION
    # ==========================================

    def generate():

        if params["kind"] == "vf":

            # fibrillation ventriculaire : pas de QRS, sliders PQRST et rythme inutilisés
            s = vfsyn(
                sfecg=params["sfecg"],
                duration=params["time_to_draw"] + 1,
                amp=params["fwave"],
                irregularity=params["rrjitter"],
                anoise=params["anoise"]
            )
            peaks = -np.ones(len(s))

        else:

            N = calc_N(
                params["hrmean"],
                params["time_to_draw"]
            )

            s, peaks = ecgsyn(
                sfecg=params["sfecg"],
                N=N,
                anoise=params["anoise"],
                hrmean=params["hrmean"],
                hrstd=params["hrstd"],
                lfhfratio=params["lfhfratio"],
                sfint=params["sfint"],
                ti=params["ti"],
                ai=params["ai"],
                bi=params["bi"],
                rrjitter=params["rrjitter"],
                fwave=params["fwave"]
            )

        t = np.arange(len(s)) / params["sfecg"]

        random_centers = []
        if random_waves:
            s, random_centers = add_random_waves(
                t, s, random_waves,
                rng=np.random.default_rng(
                    params["sfecg"] + int(params["time_to_draw"] * 1000)
                ),
                return_times=True,
            )
        return t, s, peaks, random_centers

    t, s, peaks, random_centers = generate()

    # ==========================================
    # FIGURE
    # ==========================================

    standalone = fig is None
    if standalone:
        fig = plt.figure(figsize=(16, 11))

    fig.suptitle(
        "Interactive ECGSYN Waveform Editor",
        fontsize=19,
        fontweight="bold",
        y=0.98
    )

    # ==========================================
    # ECG PLOT
    # ==========================================

    ax = fig.add_axes([0.07, 0.60, 0.67, 0.31])

    line, = ax.plot(
        t,
        s,
        color="#B22222",
        linewidth=1.3,
        label="ECG"
    )

    markers = []

    for i in range(MAX_PEAKS):

        marker = ax.scatter(
            [],
            [],
            color=peak_colors[i],
            s=35,
            label=wave_names[i],
            zorder=5
        )

        markers.append(marker)

    random_marker = ax.scatter(
        [], [], color="#F0A500", edgecolors="black", linewidths=0.5,
        s=48, marker="D", label="Random wave", zorder=7
    )

    ax.set_title("Synthetic ECG", fontsize=14)

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude (mV)")

    ax.set_xlim(0, params["time_to_draw"])

    ax.set_ylim(
        min(-1, np.min(s) - 0.2),
        max(2, np.max(s) + 0.2)
    )

    # ECG paper grid
    ax.set_xticks(np.arange(0, params["time_to_draw"], 0.2))
    ax.set_xticks(np.arange(0, params["time_to_draw"], 0.04), minor=True)

    ax.set_yticks(np.arange(-2, 3, 0.2))
    ax.set_yticks(np.arange(-2, 3, 0.04), minor=True)

    ax.grid(which="major", color="#E6A0A0", linewidth=0.5)
    ax.grid(which="minor", color="#F5DADA", linewidth=0.2)

    points = {"visible": True}   # points des ondes affichés ? (bouton « Hide points »)

    def refresh_legend():
        # seulement les ondes actives, avec le nom du preset (P, Q, R, S, T, ST, U...)
        n = len(ti)
        if n == 0:
            leg = ax.get_legend()
            if leg is not None:
                leg.remove()
            return
        for i in range(MAX_PEAKS):
            markers[i].set_label(wave_names[i])
        handles = markers[:n]
        if random_waves:
            handles = handles + [random_marker]
        leg = ax.legend(handles=handles, loc="upper right", ncol=4, fontsize=8)
        leg.set_visible(points["visible"])

    refresh_legend()

    # Affichage façon moniteur (vert = ECG / FC, comme sur un moniteur de chevet)
    monitor = fig.text(
        0.765, 0.905, "", fontsize=14, family="monospace",
        color=STATUS_COLORS["ok"], fontweight="bold", va="top", ha="left",
        bbox=dict(facecolor="black", edgecolor="#555555",
                  boxstyle="round,pad=0.6"),
    )

    # Rythme + alarmes : vert = normal, orange = à surveiller, rouge = critique
    status = fig.text(
        0.765, 0.735, "", fontsize=10.5, family="monospace",
        color=STATUS_COLORS["ok"], fontweight="bold", va="top", ha="left",
        bbox=dict(facecolor="black", edgecolor="#555555",
                  boxstyle="round,pad=0.6"),
    )

    # ==========================================
    # GLOBAL PARAMETERS
    # ==========================================

    global_sliders = {}

    global_config = [
        ("time_to_draw", "Duration (s)", 0.1, 10),
        ("hrmean", "Heart rate (BPM)", 40, 180),
        ("hrstd", "HR variability", 0, 10),
        ("lfhfratio", "LF/HF ratio", 0.1, 3),
        ("rrjitter", "RR irregularity", 0, 0.4),
        ("fwave", "Fibrillation amp. (mV)", 0, 1.0),
        ("anoise", "Noise amplitude", 0, 0.5)
    ]

    for i, (name, label, vmin, vmax) in enumerate(global_config):

        slider_ax = fig.add_axes([
            0.17,
            0.52 - i * 0.03,
            0.50,
            0.018
        ])

        slider = Slider(
            slider_ax,
            label,
            vmin,
            vmax,
            valinit=params[name]
        )

        global_sliders[name] = slider

    # ==========================================
    # PEAK EDITOR
    # ==========================================

    fig.text(
        0.09,
        0.31,
        "WAVEFORM EDITOR",
        fontsize=13,
        fontweight="bold"
    )

    fig.text(0.16, 0.285, "Position (ti)", fontsize=10)
    fig.text(0.46, 0.285, "Amplitude (ai)", fontsize=10)
    fig.text(0.76, 0.285, "Width (bi)", fontsize=10)


    def release_mouse_if_needed(fig):
        canvas = fig.canvas

        if canvas.mouse_grabber is not None:
            canvas.release_mouse(canvas.mouse_grabber)


    peak_sliders = []

    def create_peak_slider(i):

        y = 0.255 - i * 0.0205

        # Position
        ax_ti = fig.add_axes([0.12, y, 0.23, 0.018])

        slider_ti = Slider(
            ax_ti,
            wave_names[i],
            -180,
            180,
            valinit=ti[i] if i < len(ti) else 0
        )

        # Amplitude
        ax_ai = fig.add_axes([0.42, y, 0.23, 0.018])

        slider_ai = Slider(
            ax_ai,
            "",
            -30,
            35,
            valinit=ai[i] if i < len(ai) else 1
        )

        # Width
        ax_bi = fig.add_axes([0.72, y, 0.23, 0.018])

        slider_bi = Slider(
            ax_bi,
            "",
            0.02,
            0.5,
            valinit=bi[i] if i < len(bi) else 0.2
        )

        peak_sliders.append({
            "ti": slider_ti,
            "ai": slider_ai,
            "bi": slider_bi
        })

        return [ax_ti, ax_ai, ax_bi]

    peak_axes = []

    for i in range(MAX_PEAKS):

        axes = create_peak_slider(i)

        # Hide unused waves
        if i >= len(ti):
            for a in axes:
                a.set_visible(False)

        peak_axes.append(axes)

    # ==========================================
    # EXPORT EN FLUX
    # ==========================================

    def active_waves():
        return [(wave_names[i], ti[i], ai[i], bi[i]) for i in range(len(ti))]

    def export_info():
        # tous les paramètres utilisés pour générer la courbe exportée
        info = {"preset": current["preset"], "kind": params["kind"],
                "sfecg": params["sfecg"], "sfint": params["sfint"]}
        for key in ("hrmean", "hrstd", "lfhfratio", "rrjitter", "fwave", "anoise"):
            info[key] = round(float(params[key]), 4)
        info["waves"] = [{"name": n, "ti": round(float(a), 3), "ai": round(float(b), 4),
                          "bi": round(float(c), 4)} for n, a, b, c in active_waves()]
        info["units"] = ECG_STREAM_UNITS
        info["random_waves"] = [dict(w) for w in random_waves]
        return info

    exporter = StreamExporter(
        "ecg",
        lambda duration, k: ecg_stream_chunk(dict(params), active_waves(), duration,
                                             [dict(w) for w in random_waves]),
    )

    # ==========================================
    # UPDATE FUNCTION
    # ==========================================

    updating = False

    def update(event=None):

        nonlocal updating
        nonlocal on_start

        if updating:
            return

        updating = True


        # Global parameters
        for name, slider in global_sliders.items():
            params[name] = slider.val

        # Wave parameters
        for i in range(len(ti)):

            ti[i] = peak_sliders[i]["ti"].val
            ai[i] = peak_sliders[i]["ai"].val
            bi[i] = peak_sliders[i]["bi"].val

        # update history, once the global and the wave parameters are read (not while a slider is dragged)
        all_sliders = list(global_sliders.values()) + [s for group in peak_sliders for s in group.values()]
        if not any(s.drag_active for s in all_sliders) and not on_start:
            save_in_history()

        exporter.invalidate()   # l'export en flux suit les nouveaux paramètres

        # Generate new ECG
        t_new, s_new, peaks_new, random_centers_new = generate()

        line.set_data(t_new, s_new)
        if random_centers_new:
            random_indices = np.clip(
                np.searchsorted(t_new, random_centers_new), 0, len(t_new) - 1
            )
            random_marker.set_offsets(np.column_stack((
                t_new[random_indices], s_new[random_indices]
            )))
        else:
            random_marker.set_offsets(np.empty((0, 2)))
        random_marker.set_visible(points["visible"])
        refresh_legend()

        # Update peak markers
        for i in range(MAX_PEAKS):

            if i < len(ti):

                indices = np.where(peaks_new == i)[0]

                offsets = np.column_stack((
                    t_new[indices],
                    s_new[indices]
                ))

                markers[i].set_offsets(offsets)

            else:

                markers[i].set_offsets(
                    np.empty((0, 2))
                )

        ax.set_xlim(
            0,
            params["time_to_draw"]
        )

        ax.set_ylim(
            min(-1, np.min(s_new) - 0.2),
            max(2, np.max(s_new) + 0.2)
        )

        # Moniteur en direct : recalculé à chaque changement de curseur ou de preset
        readings = ecg_readings(t_new, s_new, peaks_new, params["time_to_draw"],
                                wave_names[:len(ti)], params["kind"])
        color = STATUS_COLORS[readings["level"]]
        monitor.set_text(format_readings(readings))
        monitor.set_color(STATUS_COLORS["critical"] if params["kind"] == "vf" else
                            STATUS_COLORS["ok"])
        status.set_text(format_status(readings))
        status.set_color(color)
        status.get_bbox_patch().set_edgecolor(color)

        fig.canvas.draw_idle()

        updating = False
        on_start = False

    # ==========================================
    # CONNECT SLIDERS
    # ==========================================

    for slider in global_sliders.values():
        slider.on_changed(update)

    for group in peak_sliders:

        for slider in group.values():
            slider.on_changed(update)

    # Saves the ECG settings and the random waves in the patient history (Ctrl+Z, Scope, saved scenarios)
    def save_in_history(description=None):
        patient.update_parameters_history({**params, "ecg_random_waves": random_waves}, description)

    # A slider moved with the mouse is saved in the patient history when the mouse button is released
    def on_release(event):
        save_in_history()

    fig.canvas.mpl_connect("button_release_event", on_release)

    # ==========================================
    # PRESETS
    # ==========================================

    current = {"preset": DEFAULT_PRESET}

    def set_title():
        title = f"Synthetic ECG — {current['preset']}"
        if params["kind"] == "vf":
            title += "   (no organized rhythm: heart rate and PQRST sliders unused)"
        ax.set_title(title, fontsize=14)

    def set_slider(slider, value):
        # le repère rouge (valeur initiale) suit la valeur du preset
        slider.valinit = value
        slider.vline.set_xdata([value, value])
        slider.set_val(value)

    def apply_preset(name):
        nonlocal on_start
        if on_start:
            return
        release_mouse_if_needed(fig)

        p = preset_params(name)
        waves = p["waves"]
        current["preset"] = name
        params["kind"] = p["kind"]

        all_sliders = list(global_sliders.values())
        for group in peak_sliders:
            all_sliders += list(group.values())

        # pas de redessin pendant le réglage groupé des curseurs
        for slider in all_sliders:
            slider.eventson = False

        for key in ("hrmean", "hrstd", "lfhfratio", "rrjitter", "fwave", "anoise"):
            set_slider(global_sliders[key], p[key])
            params[key] = p[key]

        ti[:] = [w[1] for w in waves]
        ai[:] = [w[2] for w in waves]
        bi[:] = [w[3] for w in waves]

        for i, group in enumerate(peak_sliders):

            active = i < len(waves)
            wave_names[i] = waves[i][0] if active else DEFAULT_WAVE_NAMES[i]

            if active:
                set_slider(group["ti"], waves[i][1])
                set_slider(group["ai"], waves[i][2])
                set_slider(group["bi"], waves[i][3])

            group["ti"].label.set_text(wave_names[i])

            for slider in group.values():
                slider.ax.set_visible(active)
                slider.set_active(active)

        for slider in all_sliders:
            slider.eventson = True

        refresh_legend()
        patient.update_parameters_history(params, "Apply preset")
        set_title()
        update()

        fig.canvas.draw_idle()

    fig.text(0.76, 0.555, "CLINICAL PRESETS", fontsize=12, fontweight="bold")
    radio_ax = fig.add_axes([0.755, 0.40, 0.235, 0.15])
    radio = RadioButtons(radio_ax, list(PRESETS.keys()),
                         radio_props={"s": [90] * len(PRESETS)},
                         label_props={"fontsize": [11] * len(PRESETS)})
    radio.on_clicked(apply_preset)

    # ==========================================
    # RANDOM WAVES
    # ==========================================

    fig.text(0.76, 0.383, "RANDOM WAVES", fontsize=10, fontweight="bold")
    rw_sliders = {}
    rw_config = [
        ("rate", "Rate (/min)", 1, 120, 20),
        ("amp", "Amp. (mV)", -0.5, 0.5, 0.15),
        ("width", "Width (ms)", 10, 150, 40),
    ]
    for j, (key, label, vmin, vmax, v0) in enumerate(rw_config):
        sax = fig.add_axes([0.83, 0.36 - j * 0.02, 0.13, 0.015])
        rw_sliders[key] = Slider(sax, label, vmin, vmax, valinit=v0)

    rw_clear_button = Button(fig.add_axes([0.36, 0.010, 0.06, 0.04]), "Clear (0)")

    def refresh_rw_label():
        rw_clear_button.label.set_text(f"Clear ({len(random_waves)})")
        refresh_legend()

    def add_random_wave_at_rate(rate):
        release_mouse_if_needed(fig)
        random_waves.append(dict(
            rate=float(rate),
            amp=float(rw_sliders["amp"].val),
            width=float(rw_sliders["width"].val) / 1000,
            jitter=RANDOM_WAVE_JITTER,
        ))
        rw_sliders["rate"].eventson = False
        rw_sliders["rate"].set_val(rate)
        rw_sliders["rate"].eventson = True
        refresh_rw_label()
        update()

    def add_occasional(event):
        add_random_wave_at_rate(3)

    def add_regular(event):
        add_random_wave_at_rate(12)

    def add_frequent(event):
        add_random_wave_at_rate(30)

    occasional_button = Button(
        fig.add_axes([0.425, 0.010, 0.07, 0.04]), "Occasional",
        color="#D9EAD3", hovercolor="#B6D7A8"
    )
    regular_button = Button(
        fig.add_axes([0.50, 0.010, 0.07, 0.04]), "Regular",
        color="#FFF2CC", hovercolor="#FFE599"
    )
    frequent_button = Button(
        fig.add_axes([0.575, 0.010, 0.07, 0.04]), "Frequent",
        color="#F4CCCC", hovercolor="#EA9999"
    )

    def update_random_wave_sliders(value=None):
        # Les curseurs modifient la dernière vague ajoutée et actualisent le tracé.
        if not random_waves:
            return
        random_waves[-1]["rate"] = float(rw_sliders["rate"].val)
        random_waves[-1]["amp"] = float(rw_sliders["amp"].val)
        random_waves[-1]["width"] = float(rw_sliders["width"].val) / 1000
        random_waves[-1]["jitter"] = RANDOM_WAVE_JITTER
        refresh_rw_label()
        update()

    for slider in rw_sliders.values():
        slider.on_changed(update_random_wave_sliders)

    occasional_button.on_clicked(add_occasional)
    regular_button.on_clicked(add_regular)
    frequent_button.on_clicked(add_frequent)

    def clear_random_waves(event):
        release_mouse_if_needed(fig)
        random_waves.clear()
        random_marker.set_offsets(np.empty((0, 2)))
        refresh_rw_label()
        update()

    rw_clear_button.on_clicked(clear_random_waves)

    # ==========================================
    # ADD PEAK BUTTON
    # ==========================================

    add_ax = fig.add_axes([0.09, 0.010, 0.13, 0.04])

    add_button = Button(
        add_ax,
        "+ Add wave",
        color="#D9EAD3",
        hovercolor="#B6D7A8"
    )

    def add_peak(event):

        release_mouse_if_needed(fig)


        if len(ti) >= MAX_PEAKS:
            print("Maximum number of waves reached.")
            return

        i = len(ti)

        # Default parameters for a new wave
        new_ti = 140 if i == 5 else -120 if i == 6 else 60
        new_ai = 2.0
        new_bi = 0.2

        ti.append(new_ti)
        ai.append(new_ai)
        bi.append(new_bi)
        wave_names[i] = DEFAULT_WAVE_NAMES[i]

        group = peak_sliders[i]

        # les curseurs prennent les valeurs par défaut de la nouvelle onde
        # (sinon ils gardent celles d'une onde supprimée ou d'un autre preset)
        for slider in group.values():
            slider.eventson = False
        group["ti"].set_val(new_ti)
        group["ai"].set_val(new_ai)
        group["bi"].set_val(new_bi)
        for slider in group.values():
            slider.eventson = True

        group["ti"].label.set_text(wave_names[i])

        for slider in group.values():
            slider.ax.set_visible(True)
            slider.set_active(True)

        refresh_legend()
        patient.update_parameters_history(params, "added a peak")
        update()

        fig.canvas.draw_idle()

    add_button.on_clicked(add_peak)

    # ==========================================
    # REMOVE PEAK BUTTON
    # ==========================================

    remove_ax = fig.add_axes([0.24, 0.010, 0.13, 0.04])

    remove_button = Button(
        remove_ax,
        "- Remove wave",
        color="#F4CCCC",
        hovercolor="#EA9999"
    )

    def remove_peak(event):

        release_mouse_if_needed(fig)


        if len(ti) <= 1:
            print("At least one wave must remain.")
            return

        i = len(ti) - 1

        ti.pop()
        ai.pop()
        bi.pop()
        wave_names[i] = DEFAULT_WAVE_NAMES[i]

        group = peak_sliders[i]

        for slider in group.values():
            slider.set_active(False)
            slider.ax.set_visible(False)


        markers[i].set_offsets(
            np.empty((0, 2))
        )

        refresh_legend()
        patient.update_parameters_history(params, "Removed a peak")
        update()

        fig.canvas.draw_idle()

    remove_button.on_clicked(remove_peak)

    # ==========================================
    # RESET BUTTON
    # ==========================================

    reset_ax = fig.add_axes([0.91, 0.010, 0.08, 0.04])

    reset_button = Button(
        reset_ax,
        "Reset",
        color="#D9EAF7"
    )

    def reset(event):
        random_waves.clear()
        refresh_rw_label()

        # revient sur le preset « Healthy heart » (durée de la fenêtre incluse)
        params.update(patient.get_parameters_for(sys.modules[__name__], patient.PATIENT))
        save_in_history("Reset ECG")
        radio.set_active(0)

    reset_button.on_clicked(reset)

    # ==========================================
    # EXPORT BUTTON (flux temps réel)
    # ==========================================

    # Export en flux : le fichier .jsonl grandit en temps réel jusqu'au clic sur "Stop export"
    export_button = add_stream_button(fig, exporter, [0.76, 0.010, 0.14, 0.04], (0.09, 0.06))

    # ==========================================
    # HIDE / SHOW POINTS BUTTON
    # ==========================================

    # Afficher / cacher les points des ondes (P, Q, R, S, T...) et leur légende
    points_button = Button(fig.add_axes([0.66, 0.010, 0.085, 0.04]), "Hide points")

    def toggle_points(event):
        points["visible"] = not points["visible"]
        for m in markers:
            m.set_visible(points["visible"])
        random_marker.set_visible(points["visible"])
        leg = ax.get_legend()
        if leg is not None:
            leg.set_visible(points["visible"])
        points_button.label.set_text("Hide points" if points["visible"] else "Show points")
        fig.canvas.draw_idle()

    points_button.on_clicked(toggle_points)

    apply_preset(DEFAULT_PRESET)

    # références gardées pour les tests / scripts
    fig._ecg_controls = dict(radio=radio, apply_preset=apply_preset, params=params)

    # ==========================================
    # DISPLAY
    # ==========================================
    update()

    if standalone:
        plt.show()
    else:
        fig.widgets_refs = dict(locals())   # garde les curseurs et boutons en vie (voir monitor.py)


if __name__ == "__main__":
    interactive_ecg()