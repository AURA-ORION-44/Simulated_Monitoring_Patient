'''
Lecture en temps réel des courbes simulées, en mémoire (utilisé par human_stream.py).

Une courbe est « jouée » en temps réel à partir de start() : à chaque appel de take(),
on reçoit les échantillons dont l'heure est passée depuis l'appel précédent, comme le
flux d'un moniteur. Chaque échantillon est un dictionnaire, ex. pour l'ECG :
    {"time": "2026-12-01T10:35:12.345", "ECG": 0.8312, "FC": 74.8}

    time : date et heure réelles de l'échantillon (ISO 8601, à la milliseconde) =
           heure de start() + temps écoulé sur la courbe
    autres champs : les colonnes données par `columns`, sous les noms des constantes d'un
           moniteur (ECG/FC, PLETH/SpO2, CO2_WAVE/EtCO2/RR, ART_WAVE/ART_SYS/ART_DIA/ART_MEAN).
           Les valeurs du moniteur sont mesurées sur les dernières secondes de courbe
           (jamais sur le futur), mises à jour à chaque battement / cycle respiratoire et
           constantes entre deux mises à jour ; None tant qu'aucune mesure n'est possible

Au changement de preset, un marqueur est ajouté à l'instant du changement, juste avant le
premier échantillon généré avec ce preset :
    {"time": "2026-12-01T10:35:20.100", "source": "ecg", "event": "preset", "preset": "Atrial fibrillation"}

La courbe est générée par morceaux de CHUNK_SECONDS secondes, chacun avec une nouvelle
graine aléatoire ; après un changement de paramètres, la suite est régénérée aussitôt.
'''

import time
from datetime import datetime, timedelta

import numpy as np

CHUNK_SECONDS = 20.0   # durée d'un morceau de courbe généré d'un coup


# Valeur « pas encore mesurée dans ce morceau » : à l'écriture, elle est remplacée par la
# dernière valeur écrite (début d'un morceau, changement de paramètres), comme un moniteur
# qui garde l'affichage précédent tant qu'il n'a pas de nouvelle mesure.
NOT_YET = object()


def make_chunk(t, columns, marks, mark_labels, hold=()):
    '''
    Met au format attendu par StreamExporter un morceau de courbe :
        t           : temps (s) commençant à 0
        columns     : {"value": [...], autres colonnes éventuelles: [...]}
        marks       : indice du marqueur de chaque échantillon (-1 = aucun)
        mark_labels : nom des marqueurs
        hold        : colonnes dont les None du début (avant la 1re valeur) signifient
                      « pas encore mesuré » (ex. spo2 avant le premier battement)
    '''
    columns = {name: list(values) for name, values in columns.items()}
    for name in hold:
        col = columns[name]
        for i, v in enumerate(col):
            if v is not None:
                break
            col[i] = NOT_YET
    return {
        "t": np.asarray(t, dtype=float),
        "columns": columns,
        "marks": [mark_labels[m] if m >= 0 else None for m in np.asarray(marks, dtype=int)],
    }


def causal_readings(t, update_idx, measure, window, decimals):
    '''
    Lectures du moniteur pour chaque échantillon, comme sur un vrai moniteur :
    à chaque indice de update_idx (ex. chaque pic R, chaque fin d'expiration),
    on mesure sur les `window` dernières secondes (jusqu'à cet instant inclus),
    puis la valeur reste affichée jusqu'à la mise à jour suivante.

    measure(a, b) : dictionnaire de lectures mesurées sur les échantillons a..b-1 ;
                    une lecture absente du dictionnaire (pas encore assez de données)
                    garde sa valeur précédente
    decimals      : {nom de lecture: nombre de décimales}
                    (None = valeur non numérique, ex. texte, recopiée telle quelle)
    Renvoie {nom: liste d'une valeur par échantillon} (NOT_YET avant la 1re mesure ;
    None = mesure impossible, ex. onde absente).
    '''
    t = np.asarray(t, dtype=float)
    n = len(t)
    out = {name: [NOT_YET] * n for name in decimals}
    current = dict.fromkeys(decimals, NOT_YET)
    upd = sorted(int(i) for i in update_idx)
    for a, b in zip(upd, upd[1:] + [n]):
        lo = int(np.searchsorted(t, t[a] - window))
        r = measure(lo, a + 1)
        for name, d in decimals.items():
            if name in r:
                v = r[name]
                if d is not None:
                    v = None if v is None or not np.isfinite(v) else round(float(v), d)
                current[name] = v
            out[name][a:b] = [current[name]] * (b - a)
    return out


def measured_only(readings):
    '''Retire les lectures None (pas encore assez de battements / cycles pour les mesurer)'''
    return {k: v for k, v in readings.items() if v is not None}


class StreamExporter:
    '''
    Joue une courbe en temps réel et garde ses échantillons en mémoire jusqu'à take().

    signal_type : nom du simulateur ("ecg", "spo2"...), champ "source" des marqueurs
    chunk_fn    : chunk_fn(duration, k) -> dict renvoyé par make_chunk(),
                  le k-ième morceau de `duration` secondes (k sert de graine)
    columns     : {colonne du morceau: nom exporté}, ex. {"value": "ECG", "hr": "FC"}
    '''

    def __init__(self, signal_type, chunk_fn, columns, chunk_seconds=CHUNK_SECONDS):
        self.signal_type = signal_type
        self.chunk_fn = chunk_fn
        self.columns = columns
        self.chunk_seconds = chunk_seconds
        self.running = False

    def start(self):
        '''Démarre la courbe maintenant (temps 0 = maintenant)'''
        self.running = True
        self.buffer = []         # échantillons produits, vidé par take()
        self.events = []         # marqueurs de preset en attente (voir mark)
        self.t0 = time.monotonic()
        self.start_datetime = datetime.now()   # date et heure réelles du temps 0
        self.chunk = None        # morceau en cours
        self.pos = 0             # prochain échantillon à produire dans ce morceau
        self.next_offset = 0.0   # temps du premier échantillon du prochain morceau
        self.k = 0               # numéro du morceau (graine)
        self.last = {}           # dernières lectures produites (colonnes "hold")

    def stop(self):
        self.running = False

    def _position(self):
        '''Temps (s, sur la courbe) du prochain échantillon qui sera produit'''
        if self.chunk is not None and self.pos < len(self.chunk["t"]):
            return float(self.chunk["t"][self.pos])
        return self.next_offset

    def _stamp(self, seconds):
        return (self.start_datetime + timedelta(seconds=seconds)).isoformat(timespec="milliseconds")

    def mark(self, preset):
        '''Le preset vient d'être choisi : marqueur à cet instant du flux'''
        if self.running:
            self.events.append({"time": self._stamp(self._position()), "source": self.signal_type,
                                "event": "preset", "preset": preset})

    def invalidate(self):
        '''Les paramètres ont changé : la suite du flux sera régénérée'''
        if self.running and self.chunk is not None:
            self.next_offset = self._position()
            self.chunk = None

    def _load_chunk(self):
        c = self.chunk_fn(self.chunk_seconds, self.k)
        self.k += 1
        if len(c["t"]) < 2:
            raise ValueError("morceau de courbe vide")
        dt = c["t"][1] - c["t"][0]
        c["t"] = self.next_offset + c["t"]
        self.next_offset = float(c["t"][-1] + dt)
        self.chunk, self.pos = c, 0

    def _rows(self, start, end):
        c = self.chunk
        for i in range(start, end):
            row = {"time": self._stamp(float(c["t"][i]))}
            for name, out_name in self.columns.items():
                v = c["columns"][name][i]
                if v is NOT_YET:
                    v = self.last.get(name)     # garder l'affichage précédent
                else:
                    self.last[name] = v
                row[out_name] = v
            yield row

    def tick(self):
        '''Produit tous les échantillons dont le temps est écoulé depuis start()'''
        if not self.running:
            return
        elapsed = time.monotonic() - self.t0
        self.buffer.extend(self.events)          # marqueurs avant les échantillons qui les suivent
        self.events = []
        while True:
            if self.chunk is None or self.pos >= len(self.chunk["t"]):
                self._load_chunk()
            end = int(np.searchsorted(self.chunk["t"], elapsed, side="right"))
            if end > self.pos:
                self.buffer.extend(self._rows(self.pos, end))
                self.pos = end
            if end < len(self.chunk["t"]):
                break

    def take(self):
        '''Échantillons (et marqueurs) produits depuis l'appel précédent, une seule fois'''
        self.tick()
        rows, self.buffer = self.buffer, []
        return rows
