# Simulateurs de signaux physiologiques : export des données

🇫🇷 Français | 🇬🇧 [English](SIMULATORS.en.md)

Ce dossier contient quatre simulateurs de signaux physiologiques synthétiques.
Chacun peut être utilisé de deux façons :

1. via une fenêtre interactive matplotlib (curseurs, presets, boutons) ;
2. directement en Python, via des fonctions de génération et d'export.

| Fichier | Signal | Nom court |
|---|---|---|
| `capnography.py` | Capnogramme (CO2 expiré) | `capno` |
| `pression_arterielle.py` | Pression artérielle invasive (ABP) | `abp` |
| `spo2.py` | Oxymétrie de pouls (pléthysmogramme + SpO2) | `spo2` |
| `ecg.py` | Électrocardiogramme (ECGSYN) | `ecg` |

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
| **Export data** | Exporte la courbe affichée en CSV **et** en JSON |
| **Hide points / Show points** | Cache ou affiche les points de contrôle de la courbe (et leur légende) |
| **Reset** | Remet tous les curseurs à leur valeur initiale |
| **New beats / New breaths** | Génère une nouvelle courbe aléatoire avec les mêmes paramètres |
| *Clinical presets* | Applique des paramètres typiques d'une situation clinique (sauf ECG) |

### Le bouton « Export data »

Un clic crée deux fichiers horodatés dans le dossier `exports/`
(créé automatiquement **dans le dossier depuis lequel le script est lancé**) :

```
exports/capno_20261130_142530.csv
exports/capno_20261130_142530.json
```

Le chemin des fichiers créés s'affiche en vert dans la fenêtre. Les données exportées
correspondent exactement à ce qui est affiché (fenêtre de temps et paramètres courants).

---

## 3. Formats d'export

### CSV : une ligne par échantillon

La dernière colonne de marqueur contient le nom du point de contrôle, ou reste vide pour un point ordinaire.

| Signal | Colonnes |
|---|---|
| capno | `time_s, co2_mmHg, phase` |
| abp | `time_s, pressure_mmHg, mark` |
| spo2 | `time_s, pleth_pct_dc, mark, spo2_displayed_pct, sao2_true_pct, red, ir` |
| ecg | `time_s, ecg, peak` |

Exemple (`capno`) :

```csv
time_s,co2_mmHg,phase
1.58,0.443,
1.59,0.748,Phase II start
1.6,1.256,
```

### JSON : paramètres + mesures + échantillons

```json
{
  "signal": "capnography",
  "params":   { "time_to_draw": 20, "rr_resp": 15, "etco2": 38, "seed": 0, "...": "..." },
  "readings": { "etco2": 37.6, "rr": 15.2 },
  "t":        [0.0, 0.01, 0.02, "..."],
  "co2":      [0.0, 0.0, 0.0, "..."],
  "phases":   [-1, -1, -1, "..."],
  "phase_labels": ["Phase II start", "Phase III start", "EtCO2", "Baseline"],
  "exported_at": "2026-11-30T14:25:30"
}
```

Champs propres à chaque signal :

| Signal | Courbe(s) | Marqueurs | `readings` |
|---|---|---|---|
| capno | `co2` | `phases` / `phase_labels` | `etco2`, `rr` |
| abp | `p` | `marks` / `mark_labels` | `sys`, `dia`, `map`, `hr`, `ppv` |
| spo2 | `pleth`, `spo2`, `sao2`, `red`, `ir` | `marks` / `mark_labels` | `spo2`, `pr`, `pi`, `sao2`, `alarm` |
| ecg | `ecg` | `peaks` / `peak_labels` (P, Q, R, S, T) | `hr` |

Les marqueurs valent `-1` pour un point ordinaire, sinon l'indice dans la liste des labels.
Une valeur non mesurable vaut `null` (ex. : `spo2` avant le premier battement).

---

## 4. Utilisation en Python (sans interface)

Chaque fichier expose les mêmes fonctions (exemple avec la capnographie) :

```python
from capnography import generate_capno, export_capno, save_capno

data = generate_capno({"rr_resp": 20, "etco2": 45})   # paramètres partiels acceptés
print(data["readings"])                               # {'etco2': ..., 'rr': ...}

csv_text  = export_capno(data, "csv")                 # texte CSV
json_text = export_capno(data, "json")                # texte JSON
paths     = save_capno(data, folder="exports")        # écrit les 2 fichiers, renvoie leurs chemins
```

| Fonction / constante | Rôle |
|---|---|
| `generate_xxx(params)` | Paramètres → dictionnaire de données (sérialisable en JSON) |
| `export_xxx(data, fmt)` | Données → texte `"csv"` ou `"json"` |
| `save_xxx(data, folder)` | Écrit les fichiers CSV + JSON horodatés |
| `DEFAULT_PARAMS` | Valeurs par défaut de tous les paramètres |
| `PARAM_SPECS` | Libellé, minimum et maximum de chaque paramètre réglable |
| `PRESETS` | Situations cliniques prédéfinies (sauf ECG) |

`xxx` = `capno`, `abp`, `spo2` ou `ecg`.

**À savoir :**
- Un paramètre inconnu ou hors bornes lève une `ValueError`.
- Mêmes paramètres (y compris `seed`) → **même courbe**. Pour une nouvelle courbe aléatoire, changer `seed`.
- ABP : `sys` doit être supérieure à `dia`.

---

## 5. Limites connues

- `ecg.py` : la fenêtre matplotlib permet d'ajouter/retirer des ondes (jusqu'à 8) et de régler
  position, amplitude et largeur de chacune, mais n'a pas les boutons Export data / Hide points /
  New beats. L'export de l'ECG se fait en Python via `save_ecg()` / `export_ecg()`
  (ondes P, Q, R, S, T uniquement).
- La fenêtre matplotlib n'est pas utilisable dans Docker (pas d'écran) ; seules les fonctions Python le sont.
