# Simulateurs de signaux physiologiques : export des données

🇫🇷 Français | 🇬🇧 [English](SIMULATORS.en.md)

Ce dossier contient quatre simulateurs de signaux physiologiques synthétiques.
Chacun peut être utilisé de deux façons :

1. via une fenêtre interactive matplotlib (curseurs, presets, boutons) ;
2. directement en Python, via des fonctions de génération et d'export en flux.

Le moniteur `monitor.py` regroupe les quatre fenêtres dans une seule : un bouton par signal
(ECG, SpO2, ABP, CO2), une interface affichée à la fois (voir `README.md`).

| Fichier | Signal | Nom court |
|---|---|---|
| `capnography.py` | Capnogramme (CO2 expiré) | `capno` |
| `pression_arterielle.py` | Pression artérielle invasive (ABP) | `abp` |
| `spo2.py` | Oxymétrie de pouls (pléthysmogramme + SpO2) | `spo2` |
| `ecg.py` | Électrocardiogramme (ECGSYN) | `ecg` |
| `stream_export.py` | Export en flux (temps réel) commun aux quatre signaux | — |
| `monitor.py` | Moniteur : les quatre interfaces dans une seule fenêtre | — |

---

## 1. Prérequis

- [uv](https://docs.astral.sh/uv/) : installe Python 3.13 et les dépendances (`numpy`, `scipy`,
  `matplotlib`, voir `pyproject.toml`) :

```bash
uv sync
```

---

## 2. Utilisation en local (fenêtre matplotlib)

```bash
uv run python monitor.py        # les quatre signaux dans une seule fenêtre
uv run python capnography.py    # ou pression_arterielle.py, spo2.py, ecg.py : un seul signal
```

Boutons disponibles dans chaque fenêtre :

| Bouton | Rôle |
|---|---|
| **Start export / Stop export** | Démarre / arrête l'export en flux (temps réel) de la courbe |
| **Hide points / Show points** | Cache ou affiche les points de contrôle de la courbe (et leur légende) |
| **Reset** | Remet tous les curseurs à leur valeur initiale |
| **New beats / New breaths** | Génère une nouvelle courbe aléatoire avec les mêmes paramètres |
| *Clinical presets* | Applique des paramètres typiques d'une situation clinique |

La fenêtre ECG a ses propres boutons : **+ Add wave**, **- Remove wave**, **Hide points**, **Reset**, **Start export**
et les *Clinical presets* (Healthy heart, Atrial fibrillation, Ventricular fibrillation,
Tachycardia, Myocardial infarction (STEMI), Stroke (AVC)) ; **Reset** revient au preset Healthy heart.

### Le bouton « Start export »

Un clic crée un fichier horodaté dans le dossier `exports/` et **supprime les anciens fichiers
de flux du même type** (ceux des autres signaux sont conservés)
(créé automatiquement **dans le dossier depuis lequel le script est lancé**) :

```
exports/capnography_stream_20261201_142530.jsonl
```

Tant que l'export tourne, la courbe est « jouée » en temps réel : toutes les 100 ms, les
échantillons dont le temps est écoulé sont ajoutés à la fin du fichier. Le fichier grandit
donc au fil du temps, comme le flux d'un moniteur. Un nouveau clic (« Stop export ») ou la
fermeture de la fenêtre arrête l'export : **il ne s'arrête jamais tout seul**.

Pendant l'enregistrement, le bouton devient **rouge** (« Stop export ») et la fenêtre affiche
chaque seconde `● REC mm:ss (N lines)`. À l'arrêt, elle affiche la durée enregistrée,
le nombre de lignes et le chemin du fichier.

- Si on bouge un curseur (ou un preset, Reset, New beats…) pendant l'export, la suite du flux
  utilise immédiatement les nouveaux paramètres ; le temps continue d'augmenter normalement.
- La courbe est générée par morceaux de 20 s (`CHUNK_SECONDS` dans `stream_export.py`),
  chacun avec une nouvelle graine aléatoire.
- L'export ECG suit les ondes de la fenêtre, y compris celles ajoutées avec « + Add wave »,
  et le fichier contient tous les paramètres utilisés (lignes « parameters », voir section 3).

---

## 3. Format d'export : JSON Lines (`.jsonl`)

Un objet JSON **par ligne**, une ligne par échantillon (plus, pour l'ECG, des lignes
« parameters », voir plus bas). Chaque ligne est un JSON valide à
elle seule : on peut donc lire le fichier pendant qu'il est encore en train d'être écrit
(ce qui n'est pas possible avec un seul gros tableau JSON).

```json
{"type": "capnography", "time": "2026-12-01T10:35:23.840", "value": 38.009, "etco2": 37.7, "rr": 15.2, "mark": "EtCO2"}
{"type": "capnography", "time": "2026-12-01T10:35:23.850", "value": 37.120, "etco2": 37.7, "rr": 15.2, "mark": null}
```

| Champ | Contenu |
|---|---|
| `type` | `ecg`, `spo2`, `capnography` ou `pression_arterielle` |
| `time` | date et heure réelles de l'échantillon (ISO 8601, à la milliseconde) : heure du clic sur « Start export » + temps écoulé sur la courbe |
| `value` | valeur de la courbe à cet instant (voir tableau ci-dessous) |
| lectures du moniteur | les chiffres affichés par un moniteur (voir tableau ci-dessous) |
| `mark` | nom du point de contrôle à cet instant, `null` sinon |

| `type` | `value` | Lectures du moniteur | Mises à jour à chaque | Marqueurs (`mark`) |
|---|---|---|---|---|
| `ecg` | ECG (mV) | `hr` (/min), `rr_ms` (ms), `rr_cv`, `st` (mV), `qt`, `qtc` (ms), `rhythm`, `level`, `alarms` (voir ci-dessous) | pic R (chaque seconde s'il n'y a pas d'onde R, ex. fibrillation ventriculaire) | noms des ondes du preset : P, Q, R, S, T (+ ST, U… selon le preset ou les ondes ajoutées) ; aucun en fibrillation ventriculaire |
| `capnography` | CO2 (mmHg) | `etco2` (mmHg), `rr` (/min) | point EtCO2 (fin d'expiration) | Phase II start, Phase III start, EtCO2, Baseline |
| `pression_arterielle` | pression (mmHg) | `sys`, `dia`, `map`, `pp` (mmHg), `hr` (/min), `ppv` (%), `alarm` (voir ci-dessous) | pied de battement | Systolic peak, Dicrotic notch, Dicrotic wave, Diastolic (foot) |
| `spo2` | pléthysmogramme (% du DC) | `spo2` (%), `pr` (/min), `pi`, `pvi` (%), `alarm` (voir ci-dessous) ; plus `sao2` (vraie, %), `red`, `ir` | pied d'onde | Foot, Systolic peak, Dicrotic notch, Diastolic peak |

Les lectures fonctionnent comme sur un vrai moniteur :
- elles sont mesurées sur les dernières secondes de courbe déjà écoulées (10 s ; 20 s pour la
  capnographie), jamais sur le futur ;
- elles sont mises à jour une fois par battement / cycle respiratoire, et restent constantes
  entre deux mises à jour ;
- elles valent `null` seulement au tout début de l'export, avant la première mesure
  (ex. : `etco2`, `rr` pendant les premiers cycles respiratoires).

### Lignes « parameters » de l'ECG

Le fichier ECG contient tous les paramètres utilisés pour générer la courbe : une ligne
`"record": "parameters"` est écrite au début de l'export, puis à chaque changement
(curseur, preset, + Add wave / - Remove wave, Reset), juste avant le premier échantillon
généré avec les nouveaux paramètres. Les lignes d'échantillons n'ont pas de champ `record`.

```json
{"type": "ecg", "time": "2026-12-04T09:30:29.228", "record": "parameters", "preset": "Healthy heart", "kind": "sinus", "sfecg": 256, "sfint": 512, "hrmean": 70.0, "hrstd": 1.0, "lfhfratio": 0.6, "rrjitter": 0.0, "fwave": 0.0, "anoise": 0.0, "waves": [{"name": "P", "ti": -70.0, "ai": 1.2, "bi": 0.25}, ...], "units": {"value": "mV", ...}}
```

| Champ | Contenu |
|---|---|
| `time` | instant à partir duquel ces paramètres s'appliquent |
| `preset` | dernier preset choisi (les curseurs ont pu être modifiés depuis : les valeurs exactes sont dans les autres champs) |
| `kind` | `sinus` (rythme organisé, ECGSYN) ou `vf` (fibrillation ventriculaire) |
| `sfecg`, `sfint` | fréquence d'échantillonnage de la courbe / interne (Hz) |
| `hrmean`, `hrstd`, `lfhfratio` | fréquence cardiaque moyenne (/min), son écart-type, rapport LF/HF |
| `rrjitter`, `fwave`, `anoise` | irrégularité RR, amplitude des ondes de fibrillation (mV), bruit |
| `waves` | ondes actives : `name`, position `ti` (degrés), amplitude `ai`, largeur `bi` |
| `units` | unités des colonnes |

### Lectures ECG

| Champ | Signification | Valeurs normales (adulte) |
|---|---|---|
| `hr` | fréquence cardiaque (/min) | 60–100 |
| `rr_ms` | intervalle moyen entre deux pics R (ms) | 600–1000 |
| `rr_cv` | irrégularité des RR : écart-type / moyenne | < 0,10 |
| `st` | niveau du segment ST (mV), 40 ms après l'onde S (80 ms après R s'il n'y a pas de S), par rapport au segment PR | entre −0,1 et +0,1 |
| `qt` | début de Q → fin de T (ms), méthode de la tangente | dépend de la FC |
| `qtc` | QT corrigé (formule de Bazett, QT / √RR) (ms) | < 450 (H), < 470 (F) |
| `rhythm` | `SINUS RHYTHM`, `SINUS TACHYCARDIA` / `TACHYCARDIA` (> 100), `SINUS BRADYCARDIA` / `BRADYCARDIA` (< 60), `ATRIAL FIBRILLATION` (RR irréguliers sans onde P), `IRREGULAR RHYTHM`, `VENTRICULAR FIBRILLATION`, `ANALYSING...` (pas encore deux pics R) | — |
| `level` | `ok`, `warning` ou `critical` | `ok` |
| `alarms` | liste : `ST ELEVATION` (ST ≥ 0,20 mV, critique), `ST DEPRESSION` (ST ≤ −0,15 mV), `LONG QT` (QTc > 480 ms ; critique > 500), `NO ORGANIZED RHYTHM` (fibrillation ventriculaire) | `[]` |

Mesures : médiane sur les battements des 10 dernières secondes. Une mesure impossible (onde
absente du preset, ex. pas d'onde P) vaut `null`. Ce sont les mesures **de la courbe simulée** ;
les seuils sont dans la fonction `ecg_readings` de `ecg.py`.

### Lectures pression artérielle et SpO2

| Champ | Signification | Valeurs normales (adulte) |
|---|---|---|
| `sys` / `dia` | pression systolique / diastolique (mmHg) | 90–140 / 60–90 |
| `map` | pression artérielle moyenne (mmHg) | 70–105 (≥ 65 pour perfuser les organes) |
| `pp` | pression pulsée = sys − dia (mmHg) : étroite (choc, sténose aortique), large (insuffisance aortique) | 30–60 |
| `ppv` | variation respiratoire de la pression pulsée (%) : > 13 % = probable réponse au remplissage | < 13 |
| `spo2` | saturation affichée par l'oxymètre (%) | 95–100 |
| `pr` | fréquence du pouls (/min) | 60–100 |
| `pi` | indice de perfusion (%) | 0,3–10 |
| `pvi` | Pleth Variability Index, variation respiratoire du PI (%) : > 14 % = probable réponse au remplissage | < 14 |
| `sao2` | vraie saturation (référence du simulateur, pas affichée par un vrai moniteur) | — |
| `red`, `ir` | intensités lumineuses brutes rouge / infrarouge (pour la recherche) | — |

`alarm` vaut `null` ou les raisons séparées par `; ` :
- pression artérielle : SYS < 90 ou > 160, MAP < 65, FC < 50 ou > 120
  (limites `SYS_LOW`, `SYS_HIGH`, `MAP_LOW`, `HR_LOW`, `HR_HIGH` en haut de `pression_arterielle.py`) ;
- SpO2 : SpO2 < 90, pouls < 50 ou > 120, PI < 0,3 (perfusion trop faible)
  (limites `SPO2_LOW`, `PR_LOW`, `PR_HIGH`, `PI_LOW` en haut de `spo2.py`).

Comme sur un vrai oxymètre, l'alarme SpO2 se base sur la SpO2 **affichée** : en cas
d'intoxication au CO, la SpO2 reste normale alors que la vraie `sao2` est basse, sans alarme.

Lire le fichier en Python :

```python
import json
with open("exports/ecg_stream_20261201_142530.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

from datetime import datetime
instant = datetime.fromisoformat(rows[0]["time"])     # texte -> date et heure Python
```

---

## 4. Utilisation en Python (sans interface)

`capnography.py`, `pression_arterielle.py` et `spo2.py` exposent les mêmes fonctions
(exemple avec la capnographie ; pour l'ECG, voir plus bas) :

```python
from capnography import generate_capno, stream_chunk, DEFAULT_PARAMS
from stream_export import StreamExporter

data = generate_capno({"rr_resp": 20, "etco2": 45})   # paramètres partiels acceptés
print(data["readings"])                               # {'etco2': ..., 'rr': ...}

# Export en flux sans fenêtre : appeler tick() régulièrement
exporter = StreamExporter("capnography", lambda d, k: stream_chunk(DEFAULT_PARAMS, d, k))
exporter.start()      # crée le fichier .jsonl
exporter.tick()       # écrit les échantillons écoulés depuis start()
exporter.stop()
```

| Fonction / constante | Rôle |
|---|---|
| `generate_xxx(params)` | Paramètres → dictionnaire de données (fenêtre `time_to_draw`) |
| `stream_chunk(params, duration, k)` | Morceau de `duration` s pour l'export en flux (graine `seed + k`) |
| `DEFAULT_PARAMS` | Valeurs par défaut de tous les paramètres |
| `PARAM_SPECS` | Libellé, minimum et maximum de chaque paramètre réglable |
| `PRESETS` | Situations cliniques prédéfinies |

`xxx` = `capno`, `abp` ou `spo2`. L'export en flux lui-même est dans `stream_export.py`.

L'ECG fonctionne par presets :

```python
import numpy as np
from ecg import PRESETS, preset_params, ecg_from_preset, ecg_readings

s, peaks = ecg_from_preset("Atrial fibrillation", duration=10)   # hrmean=..., etc. pour modifier
t = np.arange(len(s)) / 256
names = [w[0] for w in preset_params("Atrial fibrillation")["waves"]]
print(ecg_readings(t, np.asarray(s), np.asarray(peaks).astype(int), 10, names))
```

| Fonction / constante (`ecg.py`) | Rôle |
|---|---|
| `PRESETS`, `preset_params(name)` | Presets cliniques ; paramètres complets d'un preset |
| `ecg_from_preset(name, sfecg, duration, **overrides)` | Courbe ECG d'un preset → `(s, peaks)` |
| `ecg_readings(t, s, peaks, window, names, kind)` | Lectures du moniteur (voir « Lectures ECG ») |
| `ecg_stream_chunk(params, waves, duration)` | Morceau de courbe pour l'export en flux |

**À savoir :**
- Un paramètre inconnu ou hors bornes lève une `ValueError`.
- Mêmes paramètres (y compris `seed`) → **même courbe**. Pour une nouvelle courbe aléatoire, changer `seed`
  (sauf ECG : chaque appel donne une nouvelle courbe aléatoire).
- ABP : `sys` doit être supérieure à `dia`.

---

## 5. Limites connues

- Entre deux morceaux de 20 s (et quand on bouge un curseur pendant l'export), la courbe
  repart d'un nouveau battement / cycle : il peut y avoir un petit saut de valeur à cet instant.
- SpO2 : la désaturation (`desat_t`) se répète dans chaque morceau de 20 s si elle tombe dedans.
- La fenêtre ECG n'a pas de bouton New beats.
- Les fenêtres et le moniteur ont besoin d'un écran.
