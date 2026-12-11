'''
Export en flux (stream) des courbes simulées.

Quand on clique sur « Start export », la courbe est « jouée » en temps réel :
toutes les TICK_MS millisecondes, les échantillons dont le temps est écoulé sont
ajoutés à la fin du fichier. Le fichier grandit donc au fil du temps, comme le flux
d'un moniteur, jusqu'au clic sur « Stop export ».

Format : JSON Lines (.jsonl), c'est-à-dire un objet JSON par ligne. Chaque ligne
est un JSON valide à elle seule, ce qui permet de lire le fichier pendant qu'il
est encore en train d'être écrit (contrairement à un seul gros tableau JSON).

Exemple de lignes :
    {"type": "ecg", "time": "2026-12-01T10:35:12.345", "value": 0.8312, "hr": 74.8, "mark": "R"}
    {"type": "ecg", "time": "2026-12-01T10:35:12.349", "value": 0.7911, "hr": 74.8, "mark": null}

    type  : "ecg", "spo2", "capnography" ou "pression_arterielle"
    time  : date et heure réelles de l'échantillon (ISO 8601, à la milliseconde) =
            heure du clic sur « Start export » + temps écoulé sur la courbe
    value : valeur de la courbe à cet instant (mV, mmHg, % ...)
    lectures du moniteur (hr, etco2, rr, sys, dia, map, ppv, spo2, pr, pi...) :
            mesurées sur les dernières secondes de courbe (jamais sur le futur),
            mises à jour à chaque battement / cycle respiratoire et constantes
            entre deux mises à jour ; null tant qu'aucune mesure n'est possible
    mark  : nom du point de contrôle (pic P/Q/R/S/T, phase...), null sinon

Si le simulateur fournit info_fn (cas de l'ECG), le fichier contient aussi des lignes
« paramètres », écrites au début de l'export puis à chaque changement de paramètres
(curseur, preset...), juste avant le premier échantillon généré avec ces paramètres :
    {"type": "ecg", "time": "...", "record": "parameters", "preset": "Healthy heart", ...}
    record : "parameters" (les lignes d'échantillons n'ont pas ce champ)
    time   : instant à partir duquel ces paramètres s'appliquent
    autres champs : tous les paramètres utilisés pour générer la suite de la courbe

La courbe est générée par morceaux de CHUNK_SECONDS secondes, chacun avec une
nouvelle graine aléatoire. Si on bouge un curseur pendant l'export, la suite du
flux est régénérée immédiatement avec les nouveaux paramètres ; le temps continue
d'augmenter normalement.
'''

import glob
import json
import os
import time
from datetime import datetime, timedelta

import numpy as np

CHUNK_SECONDS = 20.0   # durée d'un morceau de courbe généré d'un coup
TICK_MS = 100          # intervalle d'écriture dans le fichier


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
    Écrit une courbe en temps réel dans un fichier JSON Lines.

    signal_type : valeur du champ "type" de chaque ligne
    chunk_fn    : chunk_fn(duration, k) -> dict renvoyé par make_chunk(),
                  le k-ième morceau de `duration` secondes (k sert de graine)
    info_fn     : (optionnel) info_fn() -> dict de tous les paramètres utilisés,
                  écrit dans une ligne « parameters » au début et à chaque changement
    '''

    def __init__(self, signal_type, chunk_fn, folder="exports",
                 chunk_seconds=CHUNK_SECONDS, info_fn=None):
        self.signal_type = signal_type
        self.chunk_fn = chunk_fn
        self.info_fn = info_fn
        self.folder = folder
        self.chunk_seconds = chunk_seconds
        self.file = None
        self.path = None

    @property
    def running(self):
        return self.file is not None

    def start(self):
        '''
        Supprime les anciens fichiers de flux du même type, ouvre un nouveau fichier
        horodaté et remet le temps à 0 ; renvoie son chemin.
        Les fichiers des autres types (ecg, spo2...) ne sont pas touchés.
        '''
        os.makedirs(self.folder, exist_ok=True)
        for old in glob.glob(os.path.join(self.folder, f"{self.signal_type}_stream_*.jsonl")):
            os.remove(old)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(self.folder, f"{self.signal_type}_stream_{stamp}.jsonl")
        self.file = open(self.path, "w", encoding="utf-8", newline="\n")
        self.t0 = time.monotonic()
        self.start_datetime = datetime.now()   # date et heure réelles du début de l'export
        self.chunk = None        # morceau en cours d'écriture
        self.pos = 0             # prochain échantillon à écrire dans ce morceau
        self.next_offset = 0.0   # temps du premier échantillon du prochain morceau
        self.k = 0               # numéro du morceau (graine)
        self.lines_written = 0
        self.last = {}           # dernières lectures écrites (colonnes "hold")
        self.info_pending = self.info_fn is not None   # ligne « parameters » à écrire
        return self.path

    def stop(self):
        if self.file is not None:
            self.file.close()
            self.file = None

    def invalidate(self):
        '''Les paramètres ont changé : la suite du flux sera régénérée'''
        if self.running and self.chunk is not None:
            if self.pos < len(self.chunk["t"]):
                self.next_offset = float(self.chunk["t"][self.pos])
            self.chunk = None
        if self.running and self.info_fn is not None:
            self.info_pending = True

    def _load_chunk(self):
        c = self.chunk_fn(self.chunk_seconds, self.k)
        self.k += 1
        if len(c["t"]) < 2:
            raise ValueError("morceau de courbe vide")
        dt = c["t"][1] - c["t"][0]
        c["t"] = self.next_offset + c["t"]
        self.next_offset = float(c["t"][-1] + dt)
        self.chunk, self.pos = c, 0

    def _info_line(self):
        '''Ligne « parameters » : paramètres utilisés à partir de next_offset'''
        stamp = self.start_datetime + timedelta(seconds=self.next_offset)
        row = {"type": self.signal_type, "time": stamp.isoformat(timespec="milliseconds"),
               "record": "parameters", **self.info_fn()}
        return json.dumps(row, ensure_ascii=False)

    def _lines(self, start, end):
        c = self.chunk
        names = list(c["columns"])
        for i in range(start, end):
            stamp = self.start_datetime + timedelta(seconds=float(c["t"][i]))
            row = {"type": self.signal_type, "time": stamp.isoformat(timespec="milliseconds")}
            for name in names:
                v = c["columns"][name][i]
                if v is NOT_YET:
                    v = self.last.get(name)     # garder l'affichage précédent
                else:
                    self.last[name] = v
                row[name] = v
            row["mark"] = c["marks"][i]
            yield json.dumps(row, ensure_ascii=False)

    def tick(self):
        '''Écrit tous les échantillons dont le temps est écoulé depuis start()'''
        if not self.running:
            return
        elapsed = time.monotonic() - self.t0
        lines = []
        while True:
            if self.chunk is None or self.pos >= len(self.chunk["t"]):
                if self.info_pending:
                    lines.append(self._info_line())
                    self.info_pending = False
                self._load_chunk()
            end = int(np.searchsorted(self.chunk["t"], elapsed, side="right"))
            if end > self.pos:
                lines.extend(self._lines(self.pos, end))
                self.pos = end
            if end < len(self.chunk["t"]):
                break
        if lines:
            self.file.write("\n".join(lines) + "\n")
            self.file.flush()
            self.lines_written += len(lines)

    def elapsed(self):
        '''Durée (s) écoulée depuis start(), 0 si l'export est arrêté'''
        return time.monotonic() - self.t0 if self.running else 0.0


def add_stream_button(fig, exporter, button_rect, msg_xy):
    '''
    Ajoute à une fenêtre matplotlib le bouton « Start export / Stop export »
    et le texte d'état, et branche le minuteur qui écrit le flux.

    L'export ne s'arrête jamais tout seul : il tourne jusqu'au clic sur
    « Stop export » (bouton rouge) ou jusqu'à la fermeture de la fenêtre.
    Pendant l'enregistrement, le texte d'état affiche chaque seconde la durée
    enregistrée et le nombre de lignes écrites.
    Renvoie le bouton (à garder dans une variable pour qu'il reste actif).
    '''
    from matplotlib.widgets import Button

    IDLE = ("#D9EAD3", "#B6D7A8")        # vert : prêt à démarrer
    RECORDING = ("#E06666", "#CC4125")   # rouge : enregistrement en cours

    button = Button(fig.add_axes(button_rect), "Start export",
                    color=IDLE[0], hovercolor=IDLE[1])
    msg = fig.text(msg_xy[0], msg_xy[1], "", fontsize=9, color="#2CA02C")
    timer = fig.canvas.new_timer(interval=TICK_MS)
    last_shown = [-1]   # dernière seconde affichée (texte rafraîchi 1 fois par seconde)

    def set_button(text, colors):
        button.label.set_text(text)
        button.color, button.hovercolor = colors
        button.ax.set_facecolor(colors[0])

    def show(text, color):
        msg.set_color(color)
        msg.set_text(text)
        fig.canvas.draw_idle()

    def stop(error=None):
        timer.stop()
        duration, lines = exporter.elapsed(), exporter.lines_written
        exporter.stop()
        set_button("Start export", IDLE)
        if error is None:
            show(f"Export stopped after {duration:.0f} s ({lines} lines): {exporter.path}", "#555555")
        else:
            show(f"Export error: {error}", "#D62728")

    def tick():
        try:
            exporter.tick()
        except Exception as e:
            stop(e)
            return
        seconds = int(exporter.elapsed())
        if seconds != last_shown[0]:
            last_shown[0] = seconds
            show(f"● REC {seconds // 60:02d}:{seconds % 60:02d}  "
                 f"({exporter.lines_written} lines)  -  click 'Stop export' to finish",
                 "#D62728")

    timer.add_callback(tick)

    def on_click(event):
        if exporter.running:
            stop()
            return
        try:
            exporter.start()
        except Exception as e:
            show(f"Export error: {e}", "#D62728")
            return
        last_shown[0] = -1
        set_button("Stop export", RECORDING)
        timer.start()
        tick()

    button.on_clicked(on_click)
    fig.canvas.mpl_connect("close_event", lambda event: (timer.stop(), exporter.stop()))
    return button


class LiveStream:
    '''
    Joue une courbe en temps réel et garde ses échantillons en mémoire jusqu'à take()
    (sans fichier ni interface : utilisé par human_stream.py).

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
