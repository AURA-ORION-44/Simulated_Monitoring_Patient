import math
import numpy as np
from scipy.fft import ifft
from scipy import signal
import scipy.integrate as integrate

from stream_export import causal_readings, make_chunk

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


def preset_params(name):
    '''Paramètres complets d'un preset : PRESET_BASE (cœur sain) + écarts du preset'''
    if name not in PRESETS:
        raise ValueError(f"preset inconnu : {name!r}. Choix : {list(PRESETS)}")
    return {**PRESET_BASE, **PRESETS[name]}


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


# ======================================================================
# Génération sans interface graphique : paramètres -> données de l'ECG
# (utilisée par patient.py, verif_patient.py et moniteur.py, avec le rythme partagé T)
# ======================================================================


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
    "wave_P": 1.2,
    "wave_Q": -5,
    "wave_R": 30,
    "wave_S": -7.5,
    "wave_T": 0.75,
    "wave_ST": 0.0,
    "wave_U": 0.0,
    "fwave": 0.0,
    "vf": 0.0,
    "seed": 0,
}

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
        value = int(value) if name in INT_PARAMS else float(value)
        spec = PARAM_SPECS.get(name)
        if spec and not spec["min"] <= value <= spec["max"]:
            raise ValueError(f"{name} doit être entre {spec['min']} et {spec['max']}")
        p[name] = value
    if p["sfecg"] <= 0 or p["sfint"] <= 0 or p["sfint"] % p["sfecg"] != 0:
        raise ValueError("sfint doit être un multiple entier de sfecg")
    return p


# ======================================================================
# FLUX EN TEMPS RÉEL (voir stream_export.py et human_stream.py)
# ======================================================================

# Lectures du moniteur exportées : nom -> nombre de décimales (None = texte / liste)
ECG_STREAM_READINGS = {"hr": 1, "rr_ms": 0, "rr_cv": 3, "st": 3, "qt": 0, "qtc": 0,
                       "rhythm": None, "level": None, "alarms": None}

# Colonnes exportées : colonne de ecg_stream_chunk -> nom de la constante du moniteur
ECG_EXPORT_COLUMNS = {"value": "ECG", "hr": "FC"}


def ecg_stream_chunk(params, waves, duration):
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
