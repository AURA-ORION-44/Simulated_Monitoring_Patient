import math

import numpy as np
from scipy.fft import ifft
from scipy import signal
import scipy.integrate as integrate

from stream_export import StreamExporter, add_stream_button, causal_readings, make_chunk

J = 1j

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
           T=None,
           fwave=0.0
           ):

    # rr: rr process
    # sfint: Internal sampling frequency[Hertz]
    # Order of extrema: [P Q R S T]
    # ti = angles of extrema[radians]
    # ai = z - position of extrema
    # bi = Gaussian width of peaks
    # T = beat durations (s) shared with the other curves; None = random rr process
    # fwave = amplitude (mV) of the "f waves" of atrial fibrillation; 0 = none
    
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
            tecg += rr[i]
            ip = int(np.round(tecg / dt))-1
            for ii in np.arange(i, ip):
                if ii >= len(rr):
                    break
                rrn[ii] = rr[i]
            i = ip
    else:
        # shared rhythm: no random rr process, the beats last exactly T[k]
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

    # atrial fibrillation: small chaotic "f waves" on the baseline (in mV, so after the scaling)
    if fwave > 0:
        rng = np.random.default_rng(np.random.randint(2**31))
        z = z + fwave * fibrillation_signal(len(z), sfecg, rng, freq=6.0, irregularity=0.3)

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

# ======================================================================
# Fibrillation (from castille's ecgsyn_4.py): f waves of atrial fibrillation,
# curve of ventricular fibrillation
# ======================================================================

def lowpass_noise(n, fs, fc, rng, burn_s=4.0):
    # Low-pass gaussian noise (cut-off fc, Hz) with a standard deviation of 1.
    # The first burn_s seconds (start of the filter) are thrown away.
    nb = int(burn_s * fs)
    sos = signal.butter(2, fc, btype="low", fs=fs, output="sos")
    x = signal.sosfilt(sos, rng.standard_normal(n + nb))[nb:]
    return x / (np.std(x) + 1e-12)

def fibrillation_signal(n, fs, rng, freq=6.0, irregularity=0.25):
    # Chaotic oscillation between -1 and 1: its frequency drifts around freq (Hz),
    # its shape is not a sine (harmonics 2 and 3) and its amplitude changes irregularly.
    f = freq * (1 + irregularity * lowpass_noise(n, fs, 0.8, rng))
    f = np.clip(f, 0.3 * freq, 2.0 * freq)
    phase = 2 * np.pi * np.cumsum(f) / fs + 2 * np.pi * rng.random()
    x = np.sin(phase) + 0.4 * np.sin(2 * phase + 1.3) + 0.2 * np.sin(3 * phase + 0.4)
    env = np.clip(1 + 0.5 * lowpass_noise(n, fs, 0.5, rng), 0.25, None)
    x = env * x
    return x / np.max(np.abs(x))

def vfsyn(sfecg, duration, amp, rng, freq=5.0, irregularity=0.3):
    # Ventricular fibrillation: no QRS any more, only disorganized 3-7 Hz oscillations.
    # amp (mV): ~0.6 = coarse VF, ~0.15 = fine VF.
    n = int(duration * sfecg)
    return amp * fibrillation_signal(n, sfecg, rng, freq, irregularity)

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


PEAK_COLORS = ["#2878B5", "#E69F00", "#D62728", "#2CA02C", "#9467BD"]
PEAK_LABELS = ["P", "Q", "R", "S", "T"]

# Extra waves (from ecgsyn_4.py), added only when their amplitude wave_ST / wave_U is not 0:
# name -> (angle in degrees, gaussian width), like ti and bi in ecgsyn
EXTRA_WAVES = {
    "ST": (45, 0.30),   # dome over the ST segment: ST elevation of a myocardial infarction
    "U": (172, 0.25),   # U wave after the T wave (stroke, low potassium)
}


# ======================================================================
# Fonctions de génération et d'export, utilisables sans interface graphique
# (appelées par l'interface matplotlib ci-dessous)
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

# Paramètres réglables : libellé et bornes (utilisés pour les curseurs matplotlib)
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


def generate_ecg(params=None, duration=None, T=None):
    '''
    Fonction principale : paramètres -> données de l'ECG.

    params : dictionnaire (partiel ou complet) de paramètres, voir DEFAULT_PARAMS.
    duration : durée générée (s) ; par défaut time_to_draw (utilisé par l'export en flux).
    T : durées des battements (s) partagées avec les autres courbes ; None = tirées ici.
    Renvoie un dictionnaire directement sérialisable en JSON :
        signal      : "ecg"
        params      : paramètres complets utilisés
        readings    : valeurs lues comme sur un moniteur (hr)
        t           : temps (s)
        ecg         : amplitude de l'ECG (normalisée)
        peaks       : marqueur de chaque échantillon (-1, 0..4 = P, Q, R, S, T, puis ST, U si présentes)
        peak_labels : nom des marqueurs
    '''
    p = check_params(params)
    span = p["time_to_draw"] if duration is None else duration
    # graine fixe : mêmes paramètres -> même courbe
    np.random.seed(p["seed"])

    # Ondes P, Q, R, S, T (comme les valeurs par défaut d'ecgsyn) + ondes en plus si demandées
    labels = list(PEAK_LABELS)
    ti = [-70, -15, 0, 15, 100]
    ai = [p[f"wave_{w}"] for w in PEAK_LABELS]
    bi = [0.25, 0.1, 0.1, 0.1, 0.4]
    for w, (angle, width) in EXTRA_WAVES.items():
        if p[f"wave_{w}"] != 0:
            labels.append(w)
            ti.append(angle)
            ai.append(p[f"wave_{w}"])
            bi.append(width)

    if p["vf"] > 0:
        # Fibrillation ventriculaire : plus de battements, donc ni T ni ondes repérées
        rng = np.random.default_rng(p["seed"])
        s = vfsyn(p["sfecg"], span + 1 / p["sfecg"], p["vf"], rng)
        peaks = -np.ones(len(s))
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
            T=T,
            fwave=p["fwave"],
        )
    s = np.asarray(s)
    peaks = np.asarray(peaks).astype(int)
    if p["wave_P"] == 0:
        peaks[peaks == 0] = -1      # pas d'onde P (ex. fibrillation auriculaire) : pas de point P
    t = np.arange(len(s)) / p["sfecg"]

    # On ne garde que la fenêtre demandée
    keep = t <= span
    t, s, peaks = t[keep], s[keep], peaks[keep]

    # Fréquence cardiaque mesurée à partir des pics R
    hr = heart_rate(t, peaks)

    return {
        "signal": "ecg",
        "params": p,
        "readings": {"hr": hr},
        "t": np.round(t, 4).tolist(),
        "ecg": np.round(s, 4).tolist(),
        "peaks": peaks.tolist(),
        "peak_labels": labels,
    }


def stream_chunk(params, duration, k):
    '''
    Morceau de courbe (ondes P, Q, R, S, T) pour l'export en flux (voir stream_export.py) :
    `duration` secondes générées avec la graine seed + k.
    Colonnes : value = ECG (mV) + lectures du moniteur (voir ecg_measurements).
    La fenêtre interactive utilise sa propre version, qui suit aussi les ondes ajoutées.
    '''
    p = dict(params)
    p["seed"] = int(p.get("seed", 0)) + k
    data = generate_ecg(p, duration=duration)
    return ecg_chunk(data["t"], data["ecg"], data["peaks"], data["peak_labels"])


# Lectures ECG exportées : nom -> nombre de décimales (None = texte)
ECG_READINGS = {"hr": 1, "rr": 0, "pr": 0, "qrs": 0, "qt": 0, "qtc": 0, "st": 2,
                "rhythm": None, "alarm": None}

# Limites d'alarme (valeurs par défaut usuelles d'un moniteur)
HR_LOW, HR_HIGH = 50, 120        # /min
QTC_HIGH = 500                   # ms
ST_LIMIT = 0.2                   # mV (= 2 mm sur le papier ECG, limite par défaut usuelle)


def ecg_chunk(t, ecg, peaks, labels):
    '''
    Ajoute les lectures du moniteur et met le morceau au format de l'export en flux.
    Les lectures sont mises à jour à chaque pic R, mesurées sur les 10 dernières secondes
    (battements complets uniquement).
    '''
    t, s = np.asarray(t, dtype=float), np.asarray(ecg, dtype=float)
    peaks = np.asarray(peaks).astype(int)
    r_index = labels.index("R") if "R" in labels else -2
    readings = causal_readings(
        t, np.where(peaks == r_index)[0],
        lambda a, b: ecg_measurements(t[a:b], s[a:b], peaks[a:b], labels),
        window=10, decimals=ECG_READINGS)
    return make_chunk(t, {"value": list(ecg), **readings}, peaks, labels)


def ecg_measurements(t, s, peaks, labels):
    '''
    Mesures d'un moniteur ECG sur un morceau de courbe (médiane sur les battements complets) :
        hr     : fréquence cardiaque (/min)
        rr     : intervalle RR (ms)
        pr     : début de P -> début du QRS (ms)
        qrs    : durée du QRS (ms)
        qt     : début du QRS -> fin de T (ms)
        qtc    : QT corrigé par la formule de Bazett, QT / sqrt(RR en s) (ms)
        st     : décalage du segment ST (mV), mesuré 60 ms après la fin du QRS (point J)
                 (40 ms si FC > 100),
                 par rapport au segment PR (ligne de base)
        rhythm : "Sinus rhythm", "Sinus bradycardia", "Sinus tachycardia", "No P wave"
                 ou "Atrial fibrillation" (pas d'onde P et RR irréguliers)
        alarm  : raisons d'alarme séparées par "; " (HR, QTc, ST), None si pas d'alarme
    Méthodes (sur la courbe lissée sur 20 ms) :
        - début / fin du QRS : là où la pente redevient faible (< 10 % de la pente
          maximale du QRS), en partant des pics Q et S ;
        - début de P et fin de T : méthode de la tangente (tangente au point le plus
          pentu de l'onde, prolongée jusqu'à la ligne de base), méthode standard du QT ;
        - ligne de base : niveau du segment PR, juste avant le QRS.
    Une mesure impossible (onde absente, trop petite ou supprimée) vaut None ;
    une lecture absente du dictionnaire renvoyé = pas encore assez de battements.
    '''
    out = dict.fromkeys(ECG_READINGS)
    t, s, peaks = np.asarray(t, dtype=float), np.asarray(s, dtype=float), np.asarray(peaks)
    idx = {w: (np.where(peaks == labels.index(w))[0] if w in labels else np.array([], int))
           for w in "PQRST"}
    R = idx["R"]
    if len(R) < 2:
        return {}                                       # pas encore assez de battements

    rr = np.diff(t[R])
    out["hr"] = float(60 / np.mean(rr))
    out["rr"] = float(1000 * np.mean(rr))

    dt = t[1] - t[0]
    n = len(s)
    nb = lambda sec: max(1, int(round(sec / dt)))      # secondes -> nombre d'échantillons
    sm = np.convolve(s, np.ones(nb(0.02)) / nb(0.02), mode="same")   # lissage 20 ms
    h = nb(0.01)
    slope = np.zeros(n)                                 # pente (mV/s) sur ±10 ms
    slope[h:n - h] = (sm[2 * h:] - sm[:n - 2 * h]) / (2 * h * dt)
    MIN_WAVE = 0.03                                     # mV : en dessous, onde jugée absente

    def qrs_edge(i, step, thr):
        '''Depuis le pic Q (step=-1) ou S (step=+1) : passe la partie pentue, puis
        s'arrête quand la pente redevient faible. None si on sort du morceau.'''
        limit = nb(0.08)
        for _ in range(limit):                          # quitter le sommet du pic (pente ~0)
            if not 0 < i < n - 1 or abs(slope[i]) >= thr:
                break
            i += step
        while 0 < i < n - 1 and abs(slope[i]) >= thr:
            i += step
        return i if 0 < i < n - 1 else None

    def tangent(lo, hi, base, sign):
        '''Instant (s) où la tangente au point le plus pentu de [lo, hi] coupe la base.
        sign = +1 : pente montante (début d'une onde positive) ; -1 : pente descendante.'''
        lo, hi = max(lo, h), min(hi, n - h)
        if hi - lo < 2:
            return None
        m = lo + int(np.argmax(sign * slope[lo:hi]))
        if sign * slope[m] < 0.05:                      # mV/s : pas de pente dans ce sens
            return None
        return t[m] + (base - sm[m]) / slope[m]

    def prominence(i, half):
        '''Hauteur du pic i par rapport à la moyenne de la courbe à ±half secondes'''
        a, b = max(0, i - nb(half)), min(n - 1, i + nb(half))
        return sm[i] - (sm[a] + sm[b]) / 2

    def nearest(wave, lo, hi, last):
        '''Pic de l'onde `wave` entre les indices lo et hi (le dernier ou le premier)'''
        c = idx[wave][(idx[wave] > lo) & (idx[wave] < hi)]
        return None if len(c) == 0 else int(c[-1] if last else c[0])

    pr, qrs, qt, st, has_p = [], [], [], [], []
    for k, r in enumerate(R[:-1]):                      # le dernier battement n'est pas complet
        nxt = R[k + 1]
        q = nearest("Q", r - nb(0.12), r, last=True)
        sw = nearest("S", r, r + nb(0.12), last=False)
        if q is None or sw is None:
            continue
        thr = 0.1 * np.max(np.abs(slope[q:sw + 1]))
        on, off = qrs_edge(q, -1, thr), qrs_edge(sw, +1, thr)
        if on is None or off is None:
            continue
        base = float(np.mean(sm[max(0, on - nb(0.02)):on + 1]))   # segment PR
        qrs.append(1000 * (t[off] - t[on]))

        # ST : par rapport au segment PR, 60 ms après le point J (fin du QRS),
        # 40 ms si FC > 100 (le segment ST raccourcit), moyenné sur 20 ms
        st_pt = off + nb(0.06 if out["hr"] <= 100 else 0.04)
        if st_pt + nb(0.01) < n:
            st.append(np.mean(sm[st_pt - nb(0.01):st_pt + nb(0.01) + 1]) - base)

        # P : présente si elle dépasse MIN_WAVE par rapport à la courbe autour d'elle
        p = nearest("P", on - nb(0.4), on, last=True)
        p_amp = prominence(p, 0.08) if p is not None else 0.0
        p_ok = abs(p_amp) >= MIN_WAVE
        has_p.append(p_ok)
        if p_ok:
            p_on = tangent(p - nb(0.15), p, base, np.sign(p_amp))
            if p_on is not None and 0.04 < t[on] - p_on < 0.4:
                pr.append(1000 * (t[on] - p_on))

        # T : fin par la tangente sur la descente (ou la remontée si T est négative),
        # sans dépasser la P suivante
        tw = nearest("T", off, nxt, last=False)
        if tw is not None and abs(sm[tw] - base) >= MIN_WAVE:
            next_p = nearest("P", tw, nxt, last=False)
            hi = min(tw + nb(0.25), next_p if next_p is not None else nxt, nxt)
            t_end = tangent(tw, hi, base, -np.sign(sm[tw] - base))
            if t_end is not None and t[tw] < t_end < t[nxt]:
                qt.append(1000 * (t_end - t[on]))

    if not qrs:
        # aucun battement complet dans le morceau : seules FC et RR sont mesurables,
        # les autres lectures gardent leur valeur précédente
        return {"hr": out["hr"], "rr": out["rr"]}

    med = lambda x: float(np.median(x)) if len(x) else None
    out.update(pr=med(pr), qrs=med(qrs), qt=med(qt), st=med(st))
    if out["qt"] is not None:
        out["qtc"] = out["qt"] / np.sqrt(np.mean(rr))

    hr = out["hr"]
    if has_p and np.mean(has_p) < 0.5:
        # pas d'onde P + RR très irréguliers (écart-type > 10 % de la moyenne) = fibrillation auriculaire
        out["rhythm"] = "Atrial fibrillation" if np.std(rr) / np.mean(rr) >= 0.10 else "No P wave"
    elif hr < 60:
        out["rhythm"] = "Sinus bradycardia"
    elif hr > 100:
        out["rhythm"] = "Sinus tachycardia"
    else:
        out["rhythm"] = "Sinus rhythm"

    alarms = []
    if hr < HR_LOW:
        alarms.append(f"HR low (<{HR_LOW})")
    if hr > HR_HIGH:
        alarms.append(f"HR high (>{HR_HIGH})")
    if out["qtc"] is not None and out["qtc"] > QTC_HIGH:
        alarms.append(f"QTc > {QTC_HIGH} ms")
    if out["st"] is not None and abs(out["st"]) > ST_LIMIT:
        alarms.append("ST elevation" if out["st"] > 0 else "ST depression")
    out["alarm"] = "; ".join(alarms) or None
    return out


def heart_rate(t, peaks, r_index=2):
    '''Fréquence cardiaque (/min) à partir des pics R, None s'il y en a moins de 2'''
    r = np.where(np.asarray(peaks) == r_index)[0]
    return float(60 / np.mean(np.diff(np.asarray(t)[r]))) if len(r) >= 2 else None


# ======================================================================
# Interface interactive matplotlib
# ======================================================================


def interactive_ecg():

    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, Button
    import numpy as np

    # ==========================================
    # CONFIGURATION
    # ==========================================

    MAX_PEAKS = 8

    params = {
        "time_to_draw": 5,
        "anoise": 0.0,
        "hrmean": 100,
        "hrstd": 1.0,
        "lfhfratio": 0.6,
        "sfecg": 256,
        "sfint": 512
    }

    # Each wave is independently configurable
    ti = [-70, -15, 0, 15, 100]
    ai = [1.2, -5, 30, -7.5, 0.75]
    bi = [0.25, 0.1, 0.1, 0.1, 0.4]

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
            ti=ti.copy(),
            ai=ai.copy(),
            bi=bi.copy()
        )

        t = np.arange(len(s)) / params["sfecg"]

        return t, s, peaks

    t, s, peaks = generate()

    def ui_stream_chunk(duration, k):
        '''Morceau de courbe avec les paramètres et les ondes actuels de la fenêtre'''
        s, peaks = ecgsyn(
            sfecg=params["sfecg"],
            N=calc_N(params["hrmean"], duration),
            anoise=params["anoise"],
            hrmean=params["hrmean"],
            hrstd=params["hrstd"],
            lfhfratio=params["lfhfratio"],
            sfint=params["sfint"],
            ti=ti.copy(),
            ai=ai.copy(),
            bi=bi.copy()
        )
        t = np.arange(len(s)) / params["sfecg"]
        keep = t <= duration
        return ecg_chunk(t[keep], np.round(s[keep], 4).tolist(),
                         np.asarray(peaks)[keep], names[:len(ti)])

    # Export en flux : le fichier .jsonl grandit en temps réel jusqu'au clic sur "Stop export"
    exporter = StreamExporter("ecg", ui_stream_chunk)

    # ==========================================
    # FIGURE
    # ==========================================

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

    ax = fig.add_axes([0.09, 0.57, 0.85, 0.34])

    names = ["P","Q","R","S","T","U","V","W","X","Y","Z"]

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
            label=names[i],
            zorder=5
        )

        markers.append(marker)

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

    ax.legend(loc="upper right", ncol=4, fontsize=8)

    # ==========================================
    # GLOBAL PARAMETERS
    # ==========================================

    global_sliders = {}

    global_config = [
        ("time_to_draw", "Duration (s)", 0.1, 10),
        ("hrmean", "Heart rate (BPM)", 40, 180),
        ("hrstd", "HR variability", 0, 10),
        ("lfhfratio", "LF/HF ratio", 0.1, 3),
        ("anoise", "Noise amplitude", 0, 0.5)
    ]

    for i, (name, label, vmin, vmax) in enumerate(global_config):

        slider_ax = fig.add_axes([
            0.17,
            0.49 - i * 0.035,
            0.68,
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
        0.305,
        "WAVEFORM EDITOR",
        fontsize=13,
        fontweight="bold"
    )

    fig.text(0.16, 0.275, "Position (ti)", fontsize=10)
    fig.text(0.46, 0.275, "Amplitude (ai)", fontsize=10)
    fig.text(0.76, 0.275, "Width (bi)", fontsize=10)


    def release_mouse_if_needed(fig):
        canvas = fig.canvas

        if canvas.mouse_grabber is not None:
            canvas.release_mouse(canvas.mouse_grabber)


    peak_sliders = []

    def create_peak_slider(i):

        y = 0.245 - i * 0.020

        # Position
        ax_ti = fig.add_axes([0.12, y, 0.23, 0.018])

        

        slider_ti = Slider(
            ax_ti,
            names[i],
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
    # UPDATE FUNCTION
    # ==========================================

    updating = False

    def update(event=None):

        nonlocal updating

        if updating:
            return

        updating = True
        exporter.invalidate()   # l'export en flux suit les nouveaux paramètres

        try:

            # Global parameters
            for name, slider in global_sliders.items():
                params[name] = slider.val

            # Wave parameters
            for i in range(len(ti)):

                ti[i] = peak_sliders[i]["ti"].val
                ai[i] = peak_sliders[i]["ai"].val
                bi[i] = peak_sliders[i]["bi"].val

            # Generate new ECG
            t_new, s_new, peaks_new = generate()

            line.set_data(t_new, s_new)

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

            fig.canvas.draw_idle()

        except Exception as e:

            print("ECG generation error:", e)

        finally:
            updating = False

    # ==========================================
    # CONNECT SLIDERS
    # ==========================================

    for slider in global_sliders.values():
        slider.on_changed(update)

    for group in peak_sliders:

        for slider in group.values():
            slider.on_changed(update)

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

        group = peak_sliders[i]

        for slider in group.values():
            slider.ax.set_visible(True)
            slider.set_active(True)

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

        group = peak_sliders[i]

        for slider in group.values():
            slider.set_active(False)
            slider.ax.set_visible(False)


        markers[i].set_offsets(
            np.empty((0, 2))
        )

        update()

        fig.canvas.draw_idle()

    remove_button.on_clicked(remove_peak)

    # ==========================================
    # RESET BUTTON
    # ==========================================

    reset_ax = fig.add_axes([0.84, 0.010, 0.11, 0.04])

    reset_button = Button(
        reset_ax,
        "Reset",
        color="#D9EAF7"
    )

    

    def reset(event):

        release_mouse_if_needed(fig)

        global_defaults = {
            "time_to_draw": 5,
            "hrmean": 100,
            "hrstd": 1,
            "lfhfratio": 0.6,
            "anoise": 0
        }

        defaults_ti = [-70, -15, 0, 15, 100]
        defaults_ai = [1.2, -5, 30, -7.5, 0.75]
        defaults_bi = [0.25, 0.1, 0.1, 0.1, 0.4]

        # Temporarily disable update callbacks
        for slider in global_sliders.values():
            slider.eventson = False

        for group in peak_sliders:
            for slider in group.values():
                slider.eventson = False

        # Restore global parameters
        for name, value in global_defaults.items():
            global_sliders[name].set_val(value)
            params[name] = value

        # Restore PQRST
        ti[:] = defaults_ti
        ai[:] = defaults_ai
        bi[:] = defaults_bi

        # Restore slider values and visibility
        for i, group in enumerate(peak_sliders):

            active = i < 5

            for slider in group.values():
                slider.ax.set_visible(active)

            if active:
                group["ti"].set_val(defaults_ti[i])
                group["ai"].set_val(defaults_ai[i])
                group["bi"].set_val(defaults_bi[i])

        # Re-enable callbacks
        for slider in global_sliders.values():
            slider.eventson = True

        for group in peak_sliders:
            for slider in group.values():
                slider.eventson = True

        update()

        fig.canvas.draw_idle()

    reset_button.on_clicked(reset)

    # ==========================================
    # EXPORT BUTTON (flux temps réel)
    # ==========================================

    export_button = add_stream_button(fig, exporter, [0.66, 0.010, 0.16, 0.04], (0.39, 0.025))

    reset(0)


    # ==========================================
    # DISPLAY
    # ==========================================

    plt.show()

if __name__ == "__main__":
    interactive_ecg()
