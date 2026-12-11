import math

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import sys

from ecg import rrprocess   # même processus RR que l'ECG (variabilité de la fréquence cardiaque)
from stream_export import StreamExporter, add_stream_button, causal_readings, make_chunk, measured_only
import patient
r'''
Implémentation de abpsyn —— courbe de pression artérielle invasive synthétique
(ABP, « arterial blood pressure », comme celle d'un cathéter artériel radial en réanimation)
Écrit sur le modèle de ecgsyn :

function [p, imarks] = abpsyn(sfabp, N, anoise, hrmean, hrstd, lfhfratio, sfint,
                              sys, dia, lvet, peakfrac, notch, tau, zc, regurg,
                              ppv, fresp, damping, fn, seed, T)

Sorties :
p:        pression artérielle (mmHg), un élément par échantillon
imarks:   tableau de même longueur que p, qui marque les points clés de chaque battement :
          0 = pied de l'onde (pression diastolique, début de l'éjection)
          1 = pic systolique
          2 = incisure dicrote (fermeture de la valve aortique)
          3 = onde dicrote (rebond après l'incisure)
          -1 = point ordinaire

Entrées :
sfabp:    fréquence d'échantillonnage de la sortie (Hz)
N:        nombre de battements cardiaques
anoise:   amplitude du bruit additif uniforme (mmHg)
hrmean:   fréquence cardiaque moyenne (battements/minute)
hrstd:    écart-type de la fréquence cardiaque
lfhfratio:rapport LF/HF de la variabilité cardiaque (voir rrprocess dans ecg.py)
sfint:    fréquence d'échantillonnage interne, multiple entier de sfabp
sys:      pression systolique visée (mmHg), normale ~120
dia:      pression diastolique visée (mmHg), normale ~80
lvet:     durée d'éjection ventriculaire à 60 bpm (s), ~0,33 ; elle varie avec sqrt(RR)
peakfrac: position du pic de débit dans l'éjection (0~1), ~0,3 en temps normal ;
          plus grande = montée lente (rétrécissement aortique : « pulsus tardus »)
notch:    profondeur de l'incisure dicrote (0 = absente)
tau:      constante de temps de la décroissance diastolique = R*C (s), ~1,5 ;
          plus petite = artères plus rigides ou vasodilatation
zc:       impédance caractéristique de l'aorte (rapportée à R), rend la montée plus raide
regurg:   fuite diastolique (0~1), simule une insuffisance aortique
ppv:      variation respiratoire de la pression pulsée (%), « Pulse Pressure Variation » ;
          > 13 % suggère une hypovolémie (patient répondeur au remplissage)
fresp:    fréquence respiratoire (Hz), 0,2 Hz = 12 cycles/minute
damping:  coefficient d'amortissement du capteur (ζ), optimal ~0,6~0,7 ;
          < 0,4 = ligne sous-amortie (systole surestimée), > 1 = ligne sur-amortie
fn:       fréquence propre du système cathéter + capteur (Hz)
seed:     graine aléatoire ; une fois fixée, la courbe ne saute pas quand on bouge les curseurs
T:        durées des battements (s) imposées, par ex. le rythme partagé avec l'ECG et le SpO2 ;
          None = tirées ici par beat_durations (et N = len(T) sinon)

Principe du modèle (modèle de Windkessel à 3 éléments) :

   débit cardiaque Q(t) ──> [ Zc ] ──┬──> pression P
                                     │
                                  [R]  [C]     C dPc/dt = Q - Pc/R
                                     │         P = Pc + Zc*Q
                                    ─┴─

   - pendant l'éjection (systole), le ventricule envoie un débit Q > 0 ;
   - à la fermeture de la valve aortique, un bref reflux crée l'incisure dicrote ;
   - pendant la diastole, Q = 0 et la pression décroît exponentiellement (constante tau).

Forme d'un battement :

  P |        1 pic systolique
    |       /\
    |      /  \  2 incisure
    |     /    \/\ 3 onde dicrote
    |    /        \___
    |   /             \____
    |__0 pied              \__0 (battement suivant)
    +------------------------------> t
       |<-systole->|<-- diastole -->|
'''


def beat_durations(N, hrmean, hrstd, lfhfratio):
    '''
    Durée (s) de chaque battement, à partir du processus RR de ecg.py.
    rrprocess donne une série RR échantillonnée à 1 Hz ; on lit la valeur
    au moment où commence chaque battement.
    '''
    rrmean = 60 / hrmean
    Nrr = 2 ** max(2, math.ceil(np.log2(N * rrmean * 1.5 + 2)))
    rr0 = rrprocess(0.1, 0.25, 0.01, 0.01, lfhfratio, hrmean, hrstd, 1, Nrr)
    T = np.empty(N)
    t = 0.0
    for k in range(N):
        T[k] = np.interp(t, np.arange(Nrr), rr0)
        t += T[k]
    return np.clip(T, 0.25, 3.0)


def delay_beats(T, delay):
    '''
    Retard du pouls (temps de transit depuis le cœur) : renvoie (T2, shift).
    T2 = T précédé d'assez de battements (de durée T[0]) pour couvrir `delay`.
    Si on coupe les `shift` premières secondes de la courbe générée avec T2,
    le battement k de T commence exactement à starts[k] + delay, et la courbe
    est remplie dès t = 0 (pas de trou au début).
    '''
    T = np.asarray(T, dtype=float)
    n_before = int(np.ceil(delay / T[0]))
    shift = n_before * T[0] - delay
    return np.concatenate((np.full(n_before, T[0]), T)), shift


def local_min(x, i0, i1):
    '''Premier minimum local de x dans [i0, i1), ou None s'il n'y en a pas'''
    i0 = max(i0, 1)
    i1 = min(i1, len(x) - 1)
    for i in range(i0, i1):
        if x[i] <= x[i - 1] and x[i] < x[i + 1]:
            return i
    return None


def abpsyn(sfabp=250,
           N=10,
           anoise=0,
           hrmean=75,
           hrstd=1,
           lfhfratio=0.6,
           sfint=1000,
           sys=120,
           dia=80,
           lvet=0.33,
           peakfrac=0.3,
           notch=0.6,
           tau=1.5,
           zc=0.08,
           regurg=0.0,
           ppv=5,
           fresp=0.2,
           damping=0.65,
           fn=20,
           seed=None,
           T=None):

    # vérifier que sfint est un multiple entier de sfabp (comme dans ecgsyn)
    q = int(round(sfint / sfabp))
    if q * sfabp != sfint:
        print('sfint must be integer multiple of sfabp')
        return

    if seed is not None:
        np.random.seed(seed)    # rrprocess utilise np.random
    N = int(N)
    dia = min(dia, sys - 5)     # la diastolique doit rester sous la systolique

    # ---------- 1. Durée de chaque battement ----------
    if T is None:
        T = beat_durations(N, hrmean, hrstd, lfhfratio)
    else:
        T = np.asarray(T, dtype=float)      # rythme partagé, fourni par l'appelant
        N = len(T)
    starts = np.concatenate(([0.0], np.cumsum(T)[:-1]))
    Ts = np.minimum(lvet * np.sqrt(T), 0.6 * T)       # durée de la systole

    # ---------- 2. Débit éjecté par le ventricule Q(t) ----------
    dt = 1 / sfint
    n = int(np.floor(np.sum(T) * sfint))
    t = np.arange(n) * dt
    Q = np.zeros(n)

    # exposant qui place le pic de sin(pi * x^a) en x = peakfrac
    a = np.log(0.5) / np.log(np.clip(peakfrac, 0.05, 0.95))

    for k in range(N):
        beat = (t >= starts[k]) & (t < starts[k] + T[k])
        tb = t[beat] - starts[k]
        # volume d'éjection modulé par la respiration (origine de la PPV)
        sv = 1 + (ppv / 200) * np.sin(2 * np.pi * fresp * starts[k])

        qk = np.zeros(len(tb))
        ej = tb < Ts[k]
        qk[ej] = np.sin(np.pi * (tb[ej] / Ts[k]) ** a)                     # éjection
        qk -= notch * 0.5 * np.exp(-0.5 * ((tb - Ts[k] - 0.015) / 0.012) ** 2)  # reflux bref -> incisure
        di = tb >= Ts[k]
        qk[di] -= regurg * 0.4 * np.exp(-(tb[di] - Ts[k]) / 0.25)          # fuite aortique
        Q[beat] = sv * qk

    # ---------- 3. Windkessel à 3 éléments ----------
    # C dPc/dt = Q - Pc/R, résolu exactement pas à pas par un filtre du 1er ordre :
    # Pc[i] = alpha * Pc[i-1] + R * (1 - alpha) * Q[i]
    R = 1.0
    alpha = np.exp(-dt / tau)
    b_wk, a_wk = [R * (1 - alpha)], [1, -alpha]
    # Valeur initiale en régime établi : on cherche Pc0 tel que le premier battement,
    # s'il se répétait, finisse à la même valeur qu'au départ (pas de dérive au début).
    # Système linéaire : Pc_fin = alpha^L * Pc0 + Pc_fin(départ à 0)  =>  Pc0 = Pc_fin(0) / (1 - alpha^L)
    L = int(T[0] * sfint)
    forced = signal.lfilter(b_wk, a_wk, Q[:L])[-1]
    Pc0 = forced / (1 - alpha ** L)
    Pc, _ = signal.lfilter(b_wk, a_wk, Q, zi=[alpha * Pc0])
    P = Pc + zc * Q

    # ---------- 4. Mise à l'échelle vers sys / dia (comme ecgsyn le fait en mV) ----------
    bidx = (starts * sfint).astype(int)
    bend = np.append(bidx[1:], n)
    pmax = np.median([P[i:j].max() for i, j in zip(bidx, bend)])
    pmin = np.median([P[i:j].min() for i, j in zip(bidx, bend)])
    P = dia + (P - pmin) * (sys - dia) / (pmax - pmin)

    # ---------- 5. Réponse du capteur (système masse-ressort du 2e ordre) ----------
    # H(s) = wn^2 / (s^2 + 2*zeta*wn*s + wn^2)
    wn = 2 * np.pi * fn
    bz, az = signal.bilinear([wn ** 2], [1, 2 * damping * wn, wn ** 2], fs=sfint)
    Pm, _ = signal.lfilter(bz, az, P, zi=signal.lfilter_zi(bz, az) * P[0])

    # ---------- 6. Sous-échantillonnage vers sfabp ----------
    p = Pm[::q]
    m = len(p)

    # ---------- 7. Repérage des points clés ----------
    imarks = -np.ones(m, dtype=int)
    for k in range(N):
        s = int(starts[k] * sfabp)
        e = min(int((starts[k] + T[k]) * sfabp), m)
        ts = int(Ts[k] * sfabp)
        if e - s < 4:
            continue

        # 0 : pied = minimum autour du début du battement
        i0 = max(s - int(0.05 * sfabp), 0)
        i1 = min(s + int(0.10 * sfabp), m)
        foot = i0 + int(np.argmin(p[i0:i1]))
        imarks[foot] = 0

        # 1 : pic systolique = maximum pendant l'éjection
        i1 = min(s + ts + int(0.03 * sfabp), m)
        peak = s + int(np.argmax(p[s:i1]))
        imarks[peak] = 1

        # 2 et 3 : incisure (minimum local) puis onde dicrote (maximum qui suit)
        if notch > 0:
            nt = local_min(p, s + ts - int(0.03 * sfabp), s + ts + int(0.08 * sfabp))
            if nt is not None:
                imarks[nt] = 2
                j1 = min(nt + int(0.12 * sfabp), m)
                if j1 > nt + 1:
                    imarks[nt + int(np.argmax(p[nt:j1]))] = 3

    # ---------- 8. Bruit de mesure uniforme (comme dans ecgsyn) ----------
    eta = 2 * np.random.rand(m) - 1
    p = p + anoise * eta

    return (p, imarks)


MARK_COLORS = ["#2878B5", "#D62728", "#2CA02C", "#9467BD"]
MARK_LABELS = ["Diastolic (foot)", "Systolic peak", "Dicrotic notch", "Dicrotic wave"]


def monitor_readings(t, p, imarks):
    '''
    Comme un moniteur : SYS/DIA (PAM), fréquence cardiaque et PPV.
    Renvoie un dictionnaire de nombres (None si la valeur n'est pas mesurable).
    '''
    t, p, imarks = np.asarray(t), np.asarray(p), np.asarray(imarks)
    feet = np.where(imarks == 0)[0]
    peaks = np.where(imarks == 1)[0]
    readings = {"sys": None, "dia": None, "map": None, "hr": None, "ppv": None}
    if len(feet) < 2 or len(peaks) < 1:
        return readings

    readings["sys"] = float(np.mean(p[peaks]))
    readings["dia"] = float(np.mean(p[feet]))
    # PAM = moyenne de la pression sur des battements complets
    readings["map"] = float(np.mean(p[feet[0]:feet[-1]]))
    readings["hr"] = float(60 / np.mean(np.diff(t[feet])))

    # pression pulsée de chaque battement : pic - pied qui le précède
    pp = []
    for pk in peaks:
        before = feet[feet < pk]
        if len(before) > 0:
            pp.append(p[pk] - p[before[-1]])
    if len(pp) >= 2:
        pp = np.array(pp)
        readings["ppv"] = float(100 * (pp.max() - pp.min()) / ((pp.max() + pp.min()) / 2))
    return readings


def format_monitor(readings):
    '''Texte affiché dans l'encadré noir façon moniteur'''
    r = readings
    if r["sys"] is None:
        return "ART   ---/---\n      (---)\nHR     -- /min\nPPV    -- %"
    ppv_txt = f"{r['ppv']:4.0f}" if r["ppv"] is not None else "  --"
    return (f"ART  {r['sys']:3.0f}/{r['dia']:<3.0f}\n"
            f"      ({r['map']:3.0f})\n"
            f"HR   {r['hr']:4.0f} /min\n"
            f"PPV  {ppv_txt} %")


def main():
    sfabp = 250
    p, marks = abpsyn(sfabp=sfabp, N=6, seed=0)
    t = np.arange(len(p)) / sfabp

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(t, p, color="#C0392B", linewidth=1.6, label="ABP")
    for i in range(4):
        idx = np.where(marks == i)[0]
        ax.scatter(t[idx], p[idx], color=MARK_COLORS[i], s=25,
                   zorder=5, label=MARK_LABELS[i])

    ax.set_title("Synthetic Arterial Blood Pressure", fontsize=17,
                 fontweight="bold", pad=15)
    ax.set_xlabel("Time (seconds)", fontsize=12)
    ax.set_ylabel("Pressure (mmHg)", fontsize=12)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(40, 160)
    ax.grid(color="#DDDDDD", linewidth=0.5)
    ax.legend(loc="upper right", ncol=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig("synthetic_ABP.png", dpi=300, bbox_inches="tight")


def calc_N(hrmean, time_to_draw):
    # quelques battements de plus pour remplir la fenêtre même si le cœur ralentit
    return max(int(np.ceil(hrmean / 60 * time_to_draw * 1.3)) + 2, 3)


# Paramètres prédéfinis pour des situations cliniques courantes
PRESETS = {
    "Normal": dict(hrmean=75, sys=120, dia=80, peakfrac=0.3, notch=0.6,
                   tau=1.5, regurg=0.0, ppv=5, damping=0.65, fn=20),
    "Hypertension": dict(hrmean=80, sys=170, dia=100, peakfrac=0.3, notch=0.5,
                         tau=1.8, regurg=0.0, ppv=5, damping=0.65, fn=20),
    "Hypovolemic shock": dict(hrmean=120, sys=85, dia=55, peakfrac=0.3, notch=0.3,
                              tau=1.0, regurg=0.0, ppv=22, damping=0.65, fn=20),
    "Aortic stenosis": dict(hrmean=70, sys=105, dia=80, peakfrac=0.6, notch=0.15,
                            tau=1.5, regurg=0.0, ppv=5, damping=0.65, fn=20),
    "Aortic regurgitation": dict(hrmean=80, sys=160, dia=45, peakfrac=0.25, notch=0.1,
                                 tau=1.2, regurg=0.6, ppv=5, damping=0.65, fn=20),
    "Underdamped line": dict(hrmean=75, sys=120, dia=80, peakfrac=0.3, notch=0.6,
                             tau=1.5, regurg=0.0, ppv=5, damping=0.12, fn=8),
    "Overdamped line": dict(hrmean=75, sys=120, dia=80, peakfrac=0.3, notch=0.6,
                            tau=1.5, regurg=0.0, ppv=5, damping=1.5, fn=8),
}


# ======================================================================
# Fonctions de génération et d'export, utilisables sans interface graphique
# (appelées par l'interface matplotlib ci-dessous)
# ======================================================================

# Paramètres par défaut d'une simulation
DEFAULT_PARAMS = {
    "time_to_draw": 8,
    "sfabp": 250,
    "hrmean": 75,
    "hrstd": 1.0,
    "sys": 120,
    "dia": 80,
    "ppv": 5,
    "peakfrac": 0.3,
    "notch": 0.6,
    "tau": 1.5,
    "regurg": 0.0,
    "damping": 0.65,
    "fn": 20,
    "rr_resp": 12,
    "anoise": 0.0,
    "ABP_DELAY": 0.18, 
    "seed": 0,
}

# Paramètres réglables : libellé et bornes (utilisés pour les curseurs matplotlib). Les 7 premiers = colonne de gauche.
PARAM_SPECS = {
    "time_to_draw": {"label": "Window (s)", "min": 2, "max": 30},
    "hrmean": {"label": "Heart rate (BPM)", "min": 30, "max": 180},
    "hrstd": {"label": "HR std (BPM)", "min": 0, "max": 10},
    "sys": {"label": "Systolic (mmHg)", "min": 60, "max": 220},
    "dia": {"label": "Diastolic (mmHg)", "min": 20, "max": 130},
    "ppv": {"label": "Resp. PPV (%)", "min": 0, "max": 40},
    "rr_resp": {"label": "Resp. rate (/min)", "min": 6, "max": 40},
    "peakfrac": {"label": "Upstroke delay", "min": 0.1, "max": 0.8},
    "notch": {"label": "Dicrotic notch depth", "min": 0, "max": 1.5},
    "tau": {"label": "Diastolic decay RC (s)", "min": 0.3, "max": 4},
    "regurg": {"label": "Aortic regurgitation", "min": 0, "max": 1},
    "damping": {"label": "Line damping ζ", "min": 0.05, "max": 2},
    "fn": {"label": "Line natural freq (Hz)", "min": 4, "max": 40},
    "anoise": {"label": "Noise (mmHg)", "min": 0, "max": 5},
}

INT_PARAMS = {"sfabp", "seed"}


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
    if p["sfabp"] <= 0:
        raise ValueError("sfabp doit être > 0")
    if p["sys"] <= p["dia"]:
        raise ValueError("sys doit être supérieure à dia")
    return p


def generate_abp(params=None, duration=None, T=None):
    '''
    Fonction principale : paramètres -> données de pression artérielle.

    params : dictionnaire (partiel ou complet) de paramètres, voir DEFAULT_PARAMS.
    duration : durée générée (s) ; par défaut time_to_draw (utilisé par l'export en flux).
    T : durées des battements (s) partagées avec les autres courbes ; None = tirées ici.
    delay : retard (s) du pouls radial après le pic R de l'ECG ; 0 = pas de retard.
    Renvoie un dictionnaire directement sérialisable en JSON :
        signal      : "abp"
        params      : paramètres complets utilisés
        readings    : valeurs lues comme sur un moniteur (sys, dia, map, hr, ppv)
        t           : temps (s)
        p           : pression (mmHg)
        marks       : marqueur de chaque échantillon (-1, 0, 1, 2, 3)
        mark_labels : nom des marqueurs 0..3
    '''
    prm = check_params(params)
    span = prm["time_to_draw"] if duration is None else duration
    # Retard du pouls : battements ajoutés avant t = 0, puis début coupé (shift secondes)
    shift = 0.0
    delay = params["ABP_DELAY"]
    if delay > 0:
        if T is None:
            np.random.seed(prm["seed"])
            T = beat_durations(calc_N(prm["hrmean"], span), prm["hrmean"], prm["hrstd"], 0.6)
        T, shift = delay_beats(T, delay)
    p, marks = abpsyn(
        sfabp=prm["sfabp"],
        N=calc_N(prm["hrmean"], span),
        anoise=prm["anoise"],
        hrmean=prm["hrmean"],
        hrstd=prm["hrstd"],
        sys=prm["sys"],
        dia=prm["dia"],
        peakfrac=prm["peakfrac"],
        notch=prm["notch"],
        tau=prm["tau"],
        regurg=prm["regurg"],
        ppv=prm["ppv"],
        damping=prm["damping"],
        fn=prm["fn"],
        fresp=prm["rr_resp"] / 60,
        seed=prm["seed"],
        T=T,
    )
    cut = int(round(shift * prm["sfabp"]))     # 0 sans retard
    p, marks = p[cut:], marks[cut:]
    t = np.arange(len(p)) / prm["sfabp"]

    # On ne garde que la fenêtre demandée
    keep = t <= span
    t, p, marks = t[keep], p[keep], marks[keep]

    return {
        "signal": "abp",
        "params": prm,
        "readings": monitor_readings(t, p, marks),
        "t": np.round(t, 4).tolist(),
        "p": np.round(p, 3).tolist(),
        "marks": marks.tolist(),
        "mark_labels": MARK_LABELS,
    }


# Limites d'alarme (valeurs par défaut usuelles d'un moniteur, adulte)
SYS_LOW, SYS_HIGH = 90, 160      # mmHg
MAP_LOW = 65                     # mmHg (objectif minimal de perfusion des organes)
HR_LOW, HR_HIGH = 50, 120        # /min


def abp_alarm(r):
    '''Raisons d'alarme séparées par "; ", None si pas d'alarme'''
    alarms = []
    if r.get("sys") is not None and r["sys"] < SYS_LOW:
        alarms.append(f"SYS low (<{SYS_LOW})")
    if r.get("sys") is not None and r["sys"] > SYS_HIGH:
        alarms.append(f"SYS high (>{SYS_HIGH})")
    if r.get("map") is not None and r["map"] < MAP_LOW:
        alarms.append(f"MAP low (<{MAP_LOW})")
    if r.get("hr") is not None and r["hr"] < HR_LOW:
        alarms.append(f"HR low (<{HR_LOW})")
    if r.get("hr") is not None and r["hr"] > HR_HIGH:
        alarms.append(f"HR high (>{HR_HIGH})")
    return "; ".join(alarms) or None


def stream_readings(t, p, marks):
    '''Lectures exportées : celles du moniteur + pression pulsée + alarme'''
    r = measured_only(monitor_readings(t, p, marks))
    if "sys" not in r:
        return {}                                 # pas encore assez de battements
    r["pp"] = r["sys"] - r["dia"]
    r["alarm"] = abp_alarm(r)
    return r


def stream_chunk(params, duration, k):
    '''
    Morceau de courbe pour l'export en flux (voir stream_export.py) :
    `duration` secondes générées avec la graine seed + k.
    Colonnes : value = pression (mmHg) ; lectures du moniteur, mises à jour à chaque
    pied de battement, mesurées sur les 10 dernières secondes :
        sys, dia, map (mmHg), pp = pression pulsée sys - dia (mmHg), hr (/min),
        ppv = variation respiratoire de la pression pulsée (%), alarm (texte ou None)
    '''
    p = dict(params)
    p["seed"] = int(p.get("seed", 0)) + k
    data = generate_abp(p, duration=duration)
    t, pr, marks = np.asarray(data["t"]), np.asarray(data["p"]), np.asarray(data["marks"])
    readings = causal_readings(
        t, np.where(marks == 0)[0],
        lambda a, b: stream_readings(t[a:b], pr[a:b], marks[a:b]),
        window=10, decimals={"sys": 1, "dia": 1, "map": 1, "pp": 1, "hr": 1, "ppv": 1,
                             "alarm": None})
    return make_chunk(t, {"value": data["p"], **readings}, marks, data["mark_labels"])


# ======================================================================
# Interface interactive matplotlib
# ======================================================================


def add_random_pressure_waves(t, p, waves, height_offset=0.0, seed=None):
    """
    Ajoute des perturbations gaussiennes aléatoires autour de `p` et renvoie
    (p_modifie, centres_t).
    - `waves`: liste de dicts contenant `rate` (vagues/s) ou `per_minute` (vagues/min),
      `amplitude` (tuple min/max en mmHg) et `width` (tuple min/max en s).
    - `height_offset`: décalage vertical (en mmHg) appliqué à la hauteur des vagues
      par rapport à `p` (positif = monte, négatif = baisse).
    - Le nombre de vagues suit une loi de Poisson pour garder l'apparition ou
      non-apparition aléatoire selon la fréquence demandée.
    """
    t = np.asarray(t, dtype=float)
    p = np.asarray(p, dtype=float)
    if not waves or len(t) < 2:
        return p.copy(), np.array([], dtype=float)

    rng = np.random.default_rng(seed)
    result = p.copy()
    centers = []
    duration = float(t[-1] - t[0])
    low_t = float(t[0] + 0.15)
    high_t = float(max(low_t + 0.05, t[-1] - 0.15))

    for wave in waves:
        if "per_minute" in wave and wave["per_minute"] is not None:
            rate_per_sec = float(wave["per_minute"]) / 60.0
        else:
            rate_per_sec = float(wave.get("rate", 0.0))

        expected_count = max(0.0, rate_per_sec * duration)
        count = int(rng.poisson(expected_count))
        wave_offset = float(wave.get("height_offset", height_offset))

        for _ in range(count):
            center = float(rng.uniform(low_t, high_t))
            amplitude = float(rng.uniform(*wave["amplitude"]))
            width = float(rng.uniform(*wave["width"]))
            gauss = np.exp(-0.5 * ((t - center) / width) ** 2)
            # Déplace la hauteur de la vague par rapport à la pression de base p
            result += (amplitude + wave_offset) * gauss
            centers.append(center)

    return result, np.asarray(centers, dtype=float)


def interactive_abp(fig=None):
    '''
    Interface interactive complète.
    fig : figure matplotlib où dessiner l'interface (utilisé par monitor.py) ;
          None = ouvre sa propre fenêtre (plt.show()).
    '''

    from matplotlib.widgets import Slider, Button, RadioButtons

    # ----------------------------------
    # Initial parameters
    # ----------------------------------

    params = patient.get_parameters_for(sys.modules[__name__])
    saved = patient.Patient_history.patient   # the random waves are saved with the patient (history, scenarios)
    state = {
        "busy": False,            # suspend le rafraîchissement pendant un réglage groupé
        "data": None,              # dernières données générées (pour l'affichage moniteur)
        "random_waves": saved["abp_random_waves"],   # couches de vagues aléatoires ajoutées
        "wave_per_min": 18.0,      # nombre de vagues/min souhaité (avec tirage aléatoire)
        "wave_height": saved["abp_wave_height"],     # décalage vertical (mmHg) par rapport à pressure
        "wave_seed": saved["abp_wave_seed"],         # incrémenté quand on clique "New beats" ou on modifie les vagues
    }

    def generate():
        data = generate_abp(params)
        state["data"] = data
        t = np.asarray(data["t"])
        p = np.asarray(data["p"])
        p, centers = add_random_pressure_waves(
            t,
            p,
            state["random_waves"],
            height_offset=state["wave_height"],
            seed=state["wave_seed"],
        )
        state["random_wave_centers"] = centers
        data["readings"] = monitor_readings(t, p, np.asarray(data["marks"]))
        return (t, p, np.asarray(data["marks"]))

    t, p, marks = generate()

    # ----------------------------------
    # Figure
    # ----------------------------------

    standalone = fig is None
    if standalone:
        fig = plt.figure(figsize=(15, 9.0))
    ax = fig.add_subplot()
    fig.subplots_adjust(left=0.08, bottom=0.54, right=0.78, top=0.90)
    fig.suptitle("Interactive Arterial Blood Pressure Simulator",
                 fontsize=18, fontweight="bold")

    line, = ax.plot(t, p, color="#C0392B", linewidth=1.6)
    ax.set_title("Synthetic invasive arterial pressure (ABP)")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Pressure (mmHg)")
    ax.grid(color="#DDDDDD", linewidth=0.5)

    markers = []
    for i in range(4):
        idx = np.where(marks == i)[0]
        markers.append(ax.scatter(t[idx], p[idx], color=MARK_COLORS[i],
                                  s=25, zorder=5, label=MARK_LABELS[i]))
    random_wave_markers = ax.scatter([], [], color="#F39C12", marker="o",
                                     s=38, edgecolors="black", linewidths=0.5,
                                     zorder=7, label="Added random waves")
    ax.legend(loc="upper right", ncol=5, fontsize=9)

    # Affichage façon moniteur (rouge = pression artérielle, comme en réanimation)
    monitor = fig.text(
        0.81, 0.73, "", fontsize=15, family="monospace",
        color="#FF4C4C", fontweight="bold",
        bbox=dict(facecolor="black", edgecolor="#555555",
                  boxstyle="round,pad=0.6"),
    )

    # ----------------------------------
    # Sliders
    # ----------------------------------

    sliders = {}

    def create_slider(name, label, position, minimum, maximum, init_val):
        slider_ax = fig.add_axes(position)
        sliders[name] = Slider(slider_ax, label, minimum, maximum,
                               valinit=init_val)

    names = list(PARAM_SPECS)
    left_col, right_col = names[:7], names[7:]

    for row, name in enumerate(left_col):
        spec = PARAM_SPECS[name]
        create_slider(name, spec["label"], [0.14, 0.45 - row * 0.046, 0.28, 0.024],
                      spec["min"], spec["max"], params[name])
    for row, name in enumerate(right_col):
        spec = PARAM_SPECS[name]
        create_slider(name, spec["label"], [0.64, 0.45 - row * 0.046, 0.28, 0.024],
                      spec["min"], spec["max"], params[name])

    # Curseurs dédiés aux vagues aléatoires : fréquence (/min) et hauteur relative à pressure (mmHg)
    create_slider("wave_per_min", "Waves / min", [0.14, 0.115, 0.28, 0.024],
                  0.0, 60.0, state["wave_per_min"])
    create_slider("wave_height", "Wave height (mmHg)", [0.64, 0.115, 0.28, 0.024],
                  -40.0, 40.0, state["wave_height"])



    # ----------------------------------
    # Update
    # ----------------------------------

    def redraw():
        exporter.invalidate()   # l'export en flux suit les nouveaux paramètres
        try:
            t, p, marks = generate()
            line.set_data(t, p)
            for i in range(4):
                idx = np.where(marks == i)[0]
                markers[i].set_offsets(
                    np.column_stack((t[idx], p[idx]))
                    if len(idx) > 0 else np.empty((0, 2))
                )
            centers = state.get("random_wave_centers", np.array([]))
            if len(centers):
                center_y = np.interp(centers, t, p)
                random_wave_markers.set_offsets(np.column_stack((centers, center_y)))
            else:
                random_wave_markers.set_offsets(np.empty((0, 2)))
            ax.set_xlim(0, params["time_to_draw"])
            ax.set_ylim(max(0, p.min() - 15), p.max() + 25)
            monitor.set_text(format_monitor(state["data"]["readings"]))
            fig.canvas.draw_idle()
        except Exception as e:
            print("ABP generation error:", e)

    def update(value):
        if state["busy"]:
            return
        for name in PARAM_SPECS:
            params[name] = sliders[name].val

        state["wave_per_min"] = float(sliders["wave_per_min"].val)
        state["wave_height"] = float(sliders["wave_height"].val)


        if not any(s.drag_active for s in sliders.values()):
            save_in_history()
        redraw()

    # Saves the pressure settings and the random waves in the patient history (Ctrl+Z, Scope, saved scenarios).
    # An impossible pressure (systolic <= diastolic) is not saved: it cannot be drawn.
    def save_in_history(description=None):
        if params["sys"] > params["dia"]:
            patient.update_parameters_history({**params, "abp_random_waves": state["random_waves"], "abp_wave_height": state["wave_height"], "abp_wave_seed": state["wave_seed"]}, description)

    for slider in sliders.values():
        slider.on_changed(update)

    # A slider moved with the mouse is saved in the patient history when the mouse button is released
    def on_release(event):
        save_in_history()

    fig.canvas.mpl_connect("button_release_event", on_release)

    def set_many(values):
        state["busy"] = True
        for name, v in values.items():
            if name in sliders:
                sliders[name].set_val(v)
        state["busy"] = False
        update(None)

    # ----------------------------------
    # Presets
    # ----------------------------------

    fig.text(0.81, 0.665, "Clinical presets", fontsize=14, fontweight="bold")
    radio_ax = fig.add_axes([0.81, 0.445, 0.185, 0.215])
    n_presets = len(PRESETS)
    radio = RadioButtons(radio_ax, list(PRESETS.keys()),
                         label_props={"fontsize": [13] * n_presets},
                         radio_props={"s": [160] * n_presets})
    radio.on_clicked(lambda label: set_many(PRESETS[label]))

    # ----------------------------------
    # Buttons
    # ----------------------------------

    reset_button = Button(fig.add_axes([0.81, 0.025, 0.07, 0.045]), "Reset")

    def reset(event):
        state["random_waves"].clear()
        state["wave_seed"] = 0
        state["busy"] = True
        for s in sliders.values():
            s.reset()
        state["wave_per_min"] = float(sliders["wave_per_min"].val)
        state["wave_height"] = float(sliders["wave_height"].val)
        state["busy"] = False
        update(None)

    reset_button.on_clicked(reset)

    new_button = Button(fig.add_axes([0.89, 0.025, 0.09, 0.045]), "New beats")

    def new_beats(event):
        params["seed"] += 1
        state["wave_seed"] += 1
        save_in_history("New beats")
        redraw()

    new_button.on_clicked(new_beats)

    # Contrôles des vagues aléatoires : ajout, espacement (/min) avec part aléatoire, et suppression
    def add_wave_layer(per_minute, amplitude=(-6.0, 6.0), width=(0.025, 0.065)):
        state["random_waves"].append({
            "per_minute": float(per_minute),
            "amplitude": amplitude,
            "width": width,
        })
        state["wave_seed"] += 1
        save_in_history("Add random waves")
        redraw()

    def undo_wave(event):
        if state["random_waves"]:
            state["random_waves"].pop()
            state["wave_seed"] += 1
            save_in_history("Remove random waves")
            redraw()

    def clear_waves(event):
        if state["random_waves"]:
            state["random_waves"].clear()
            save_in_history("Clear random waves")
            redraw()

  
    occasional_button = Button(fig.add_axes([0.15, 0.025, 0.095, 0.045]), "Occasional")
    regular_button = Button(fig.add_axes([0.255, 0.025, 0.085, 0.045]), "Regular")
    frequent_button = Button(fig.add_axes([0.35, 0.025, 0.085, 0.045]), "Frequent")
    undo_wave_button = Button(fig.add_axes([0.445, 0.025, 0.085, 0.045]), "Undo wave")
    clear_waves_button = Button(fig.add_axes([0.54, 0.025, 0.095, 0.045]), "Clear waves")

 
    occasional_button.on_clicked(
        lambda event: add_wave_layer(12.0, (-5.0, 5.0), (0.025, 0.060)))
    regular_button.on_clicked(
        lambda event: add_wave_layer(33.0, (-7.0, 7.0), (0.025, 0.070)))
    frequent_button.on_clicked(
        lambda event: add_wave_layer(66.0, (-9.0, 9.0), (0.020, 0.065)))
    undo_wave_button.on_clicked(undo_wave)
    clear_waves_button.on_clicked(clear_waves)

    # Export en flux : le fichier .jsonl grandit en temps réel jusqu'au clic sur "Stop export"
    exporter = StreamExporter("pression_arterielle", lambda duration, k: stream_chunk(params, duration, k))
    export_button = add_stream_button(fig, exporter, [0.735, 0.025, 0.065, 0.045], (0.08, 0.055))

    # ----------------------------------
    # Afficher / cacher les points de contrôle des courbes
    # ----------------------------------

    points_button = Button(fig.add_axes([0.645, 0.025, 0.08, 0.045]), "Hide points")

    def toggle_points(event):
        visible = not markers[0].get_visible()
        for m in markers:
            m.set_visible(visible)
        random_wave_markers.set_visible(visible)
        ax.get_legend().set_visible(visible)   # la légende ne décrit que les points
        points_button.label.set_text("Hide points" if visible else "Show points")
        fig.canvas.draw_idle()

    points_button.on_clicked(toggle_points)

    redraw()
    if standalone:
        plt.show()
    else:
        fig.widgets_refs = dict(locals())   # garde les curseurs et boutons en vie (voir monitor.py)


if __name__ == "__main__":
    interactive_abp()