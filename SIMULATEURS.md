# Simulateurs de signaux physiologiques : export des données

🇫🇷 Français | 🇬🇧 [English](SIMULATORS.en.md)

Ce dossier contient quatre simulateurs de signaux physiologiques synthétiques.
Chacun peut être utilisé de deux façons :

1. via une fenêtre interactive matplotlib (curseurs, presets, boutons) ;
2. directement en Python, via des fonctions de génération et d'export en flux.

| Fichier | Signal | Nom court |
|---|---|---|
| `capnography.py` | Capnogramme (CO2 expiré) | `capno` |
| `pression_arterielle.py` | Pression artérielle invasive (ABP) | `abp` |
| `spo2.py` | Oxymétrie de pouls (pléthysmogramme + SpO2) | `spo2` |
| `ecg.py` | Électrocardiogramme (ECGSYN) | `ecg` |
| `stream_export.py` | Export en flux (temps réel) commun aux quatre signaux | — |

---

## 1. Prérequis

- Python **3.10 ou plus**
- Dépendances :

```
numpy
scipy
matplotlib
```

---

## 2. Utilisation en local (fenêtre matplotlib)

```bash
py capnography.py           # ou pression_arterielle.py, spo2.py, ecg.py
```

Boutons disponibles dans chaque fenêtre :

| Bouton | Rôle |
|---|---|
| **Start export / Stop export** | Démarre / arrête l'export en flux (temps réel) de la courbe |
| **Hide points / Show points** | Cache ou affiche les points de contrôle de la courbe (et leur légende) |
| **Reset** | Remet tous les curseurs à leur valeur initiale |
| **New beats / New breaths** | Génère une nouvelle courbe aléatoire avec les mêmes paramètres |
| *Clinical presets* | Applique des paramètres typiques d'une situation clinique (sauf ECG) |

La fenêtre ECG a ses propres boutons : **+ Add wave**, **- Remove wave**, **Reset** et **Start export**.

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
- L'export ECG suit les ondes de la fenêtre, y compris celles ajoutées avec « + Add wave ».

---

## 3. Format d'export : JSON Lines (`.jsonl`)

Un objet JSON **par ligne**, une ligne par échantillon. Chaque ligne est un JSON valide à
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
| `ecg` | ECG (mV) | `hr` (/min), `rr`, `pr`, `qrs`, `qt`, `qtc` (ms), `st` (mV), `rhythm`, `alarm` (voir ci-dessous) | pic R | P, Q, R, S, T (+ U, V, W si ajoutées) |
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

### Lectures ECG

| Champ | Signification | Valeurs normales (adulte) |
|---|---|---|
| `hr` | fréquence cardiaque (/min) | 60–100 |
| `rr` | intervalle entre deux pics R (ms) | 600–1000 |
| `pr` | début de P → début du QRS (ms) : conduction auriculo-ventriculaire | 120–200 |
| `qrs` | durée du QRS (ms) : conduction dans les ventricules | < 120 |
| `qt` | début du QRS → fin de T (ms) | dépend de la FC |
| `qtc` | QT corrigé (formule de Bazett, QT / √RR) (ms) | < 450 (H), < 470 (F) |
| `st` | décalage du segment ST par rapport au segment PR (mV), 60 ms après la fin du QRS (40 ms si FC > 100) | entre −0,1 et +0,1 |
| `rhythm` | `Sinus rhythm`, `Sinus bradycardia` (< 60), `Sinus tachycardia` (> 100), `No P wave` | — |
| `alarm` | `null` ou raisons séparées par `; ` : FC < 50, FC > 120, QTc > 500 ms, ST > ±0,2 mV | — |

Mesures : début / fin du QRS par la pente, début de P et fin de T par la méthode de la
tangente (méthode standard du QT), médiane sur les battements complets des 10 dernières
secondes. Une mesure impossible (onde supprimée ou trop petite) vaut `null`.

Ce sont les mesures **de la courbe simulée** : avec les réglages par défaut, le modèle ECGSYN
donne un QRS un peu large à fréquence lente (≈ 120 ms à 60 /min) et un léger sus-décalage ST
à fréquence rapide (≈ 0,15 mV), car la T commence juste après le QRS. Les limites d'alarme
sont modifiables en haut de `ecg.py` (`HR_LOW`, `HR_HIGH`, `QTC_HIGH`, `ST_LIMIT`).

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

Chaque fichier expose les mêmes fonctions (exemple avec la capnographie) :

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
| `PRESETS` | Situations cliniques prédéfinies (sauf ECG) |

`xxx` = `capno`, `abp`, `spo2` ou `ecg`. L'export en flux lui-même est dans `stream_export.py`.

**À savoir :**
- Un paramètre inconnu ou hors bornes lève une `ValueError`.
- Mêmes paramètres (y compris `seed`) → **même courbe**. Pour une nouvelle courbe aléatoire, changer `seed`.
- ABP : `sys` doit être supérieure à `dia`.

---

## 5. Limites connues

- Entre deux morceaux de 20 s (et quand on bouge un curseur pendant l'export), la courbe
  repart d'un nouveau battement / cycle : il peut y avoir un petit saut de valeur à cet instant.
- SpO2 : la désaturation (`desat_t`) se répète dans chaque morceau de 20 s si elle tombe dedans.
- La fenêtre ECG n'a pas les boutons Hide points / New beats.
- La fenêtre matplotlib n'est pas utilisable dans Docker (pas d'écran) ; seules les fonctions Python le sont.
