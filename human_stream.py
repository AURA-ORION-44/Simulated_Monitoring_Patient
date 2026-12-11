'''
Flux en temps réel des simulateurs (ECG, SpO2, capnographie, pression artérielle).

    import human_stream
    rows = human_stream.get_latest("ecg")     # premier appel : démarre la simulation de l'ECG
    ...
    rows = human_stream.get_latest("ecg")     # échantillons produits depuis l'appel précédent

La simulation d'une courbe démarre au premier appel de get_latest() pour cette courbe et
avance avec l'heure réelle, même quand personne ne l'appelle : chaque appel renvoie tout
ce qui a été « joué » depuis l'appel précédent pour cette même courbe, une seule fois.
Les autres courbes ne sont pas touchées. Rien n'est écrit sur le disque.

Démonstration : python human_stream.py
'''

import importlib
import threading

import patient   # imported first: ecg, spo2 and pression_arterielle import each other through patient
from stream_export import LiveStream

# Courbe demandée (majuscules ignorées) -> simulateur (module) qui la produit.
# Chaque simulateur renvoie sa courbe et ses valeurs du moniteur sur les mêmes lignes.
CURVES = {
    "ecg": "ecg",
    "spo2": "spo2", "pleth": "spo2", "o2": "spo2",
    "capnography": "capnography", "capno": "capnography", "co2": "capnography", "co2_wave": "capnography",
    "pression_arterielle": "pression_arterielle", "art": "pression_arterielle",
    "art_wave": "pression_arterielle", "abp": "pression_arterielle",
}

# Preset utilisé au démarrage d'une courbe quand get_latest() n'en précise pas
DEFAULT_PRESETS = {"ecg": "Healthy heart", "spo2": "Normal",
                   "capnography": "Normal", "pression_arterielle": "Normal"}

ECG_PARAMS = ("kind", "hrmean", "hrstd", "lfhfratio", "rrjitter", "fwave", "anoise")

# Colonnes exportées : colonne du morceau de courbe -> nom de la constante du moniteur
EXPORT_COLUMNS = {
    "ecg": {"value": "ECG", "hr": "FC"},
    "spo2": {"value": "PLETH", "spo2": "SpO2"},
    "capnography": {"value": "CO2_WAVE", "etco2": "EtCO2", "rr": "RR"},
    "pression_arterielle": {"value": "ART_WAVE", "sys": "ART_SYS", "dia": "ART_DIA", "map": "ART_MEAN"},
}


class _Simulation:
    '''Un simulateur qui joue sa courbe en temps réel, lignes gardées en mémoire'''

    def __init__(self, source, preset):
        self.source = source
        self.module = importlib.import_module(source)
        self.preset = None
        self._set_params(preset)
        self.exporter = LiveStream(source, self._chunk, columns=EXPORT_COLUMNS[source])
        self.exporter.start()
        self.exporter.mark(preset)

    def _set_params(self, preset):
        m = self.module
        if preset not in m.PRESETS:
            raise ValueError(f"Preset inconnu pour {self.source} : {preset!r}. Choix : {list(m.PRESETS)}")
        if self.source == "ecg":
            p = m.preset_params(preset)
            self.params = {key: p[key] for key in ECG_PARAMS}
            self.params.update(sfecg=m.DEFAULT_PARAMS["sfecg"], sfint=m.DEFAULT_PARAMS["sfint"])
            self.waves = list(p["waves"])
        else:
            self.params = {**m.DEFAULT_PARAMS, **m.PRESETS[preset]}
        self.preset = preset

    def _chunk(self, duration, k):
        if self.source == "ecg":
            return self.module.ecg_stream_chunk(dict(self.params), self.waves, duration)
        return self.module.stream_chunk(self.params, duration, k)

    def set_preset(self, preset):
        '''Change de preset maintenant ; ce qui précède reste joué avec l'ancien'''
        if preset == self.preset:
            return
        self.exporter.tick()          # échantillons déjà écoulés : ancien preset
        self._set_params(preset)
        self.exporter.mark(preset)
        self.exporter.invalidate()    # la suite est régénérée avec le nouveau preset

    def read(self):
        return self.exporter.take()


_simulations = {}
_lock = threading.Lock()


def get_latest(curve, preset=None):
    '''
    Renvoie les lignes de la courbe `curve` produites depuis l'appel précédent pour cette
    même courbe (chaque ligne une seule fois). Le premier appel démarre la simulation et ne
    renvoie que la ligne de preset (et au plus le premier échantillon).

    curve  : "ecg", "spo2", "capnography" ou "pression_arterielle"
             (aussi "PLETH", "O2", "CO2", "CO2_WAVE", "ART", "ART_WAVE", "ABP"... ; majuscules ignorées)
    preset : (optionnel) preset du simulateur, ex. "Atrial fibrillation" pour l'ECG ;
             appliqué à partir de maintenant. Sans preset : celui en cours (au premier
             appel, DEFAULT_PRESETS). Liste : human_stream.presets(curve).

    Liste de dictionnaires dans l'ordre du temps, ex. pour "ecg" :
        {"time": "2026-12-08T11:01:22.345", "ECG": 0.83, "FC": 74.8}
        {"time": "2026-12-08T11:01:25.100", "source": "ecg", "event": "preset", "preset": "Atrial fibrillation"}
    time : date et heure réelles de l'échantillon (ISO 8601, à la milliseconde).
    Colonnes : ecg -> ECG, FC ; spo2 -> PLETH, SpO2 ; capnography -> CO2_WAVE, EtCO2, RR ;
               pression_arterielle -> ART_WAVE, ART_SYS, ART_DIA, ART_MEAN.
    Les valeurs du moniteur (FC, SpO2...) valent null tant qu'aucune mesure n'est possible.
    Les lignes "event" marquent un changement de preset.
    '''
    source = _source(curve)
    with _lock:
        sim = _simulations.get(source)
        if sim is None:
            sim = _simulations[source] = _Simulation(source, preset or DEFAULT_PRESETS[source])
        elif preset is not None:
            sim.set_preset(preset)
        return sim.read()


def presets(curve):
    '''Presets disponibles pour la courbe `curve`'''
    return list(importlib.import_module(_source(curve)).PRESETS)


def stop(curve=None):
    '''Arrête la simulation de `curve` (toutes si None) ; l'appel suivant la redémarre'''
    with _lock:
        sources = list(_simulations) if curve is None else [_source(curve)]
        for source in sources:
            sim = _simulations.pop(source, None)
            if sim is not None:
                sim.exporter.stop()


def _source(curve):
    source = CURVES.get(str(curve).strip().lower())
    if source is None:
        raise ValueError(f"Courbe inconnue '{curve}'. Valeurs autorisées : {sorted(set(CURVES.values()))}")
    return source


if __name__ == "__main__":
    # Démonstration : chaque seconde, les nouvelles lignes de chaque courbe (Ctrl+C pour arrêter)
    import time

    curves = list(DEFAULT_PRESETS)
    for curve in curves:
        get_latest(curve)
    try:
        while True:
            time.sleep(1)
            for curve in curves:
                rows = get_latest(curve)
                last = next((row for row in reversed(rows) if "event" not in row), None)
                print(f"{curve:20s} {len(rows):4d} lignes, dernière : {last}")
            print()
    except KeyboardInterrupt:
        print("Arret.")
