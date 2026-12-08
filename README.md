# human_stream

Courbes simulées d'un patient, en temps réel, sans interface :
ECG, SpO2 (pléthysmogramme), capnographie, pression artérielle.

## Installation

```
uv sync            # ou : pip install numpy scipy
```

## Utilisation

```python
import human_stream

human_stream.get_latest("ecg")          # 1er appel : démarre la simulation de l'ECG
rows = human_stream.get_latest("ecg")   # tout ce qui a été produit depuis l'appel précédent
```

Chaque appel renvoie **toutes les lignes produites depuis l'appel précédent pour la même
courbe**, dans l'ordre du temps, chacune une seule fois. La simulation avance avec l'heure
réelle, même entre deux appels. Chaque courbe a sa propre simulation.

| Courbe (`curve`) | Colonnes |
|---|---|
| `"ecg"` | `ECG` (mV), `FC` (/min) |
| `"spo2"` (ou `"pleth"`, `"o2"`) | `PLETH` (% du DC), `SpO2` (%) |
| `"capnography"` (ou `"co2"`, `"co2_wave"`) | `CO2_WAVE` (mmHg), `EtCO2` (mmHg), `RR` (/min) |
| `"pression_arterielle"` (ou `"art"`, `"abp"`) | `ART_WAVE`, `ART_SYS`, `ART_DIA`, `ART_MEAN` (mmHg) |

Exemple de lignes :

```python
{"time": "2026-12-08T11:01:22.345", "ECG": 0.83, "FC": 74.8}
{"time": "2026-12-08T11:01:25.100", "source": "ecg", "event": "preset", "preset": "Atrial fibrillation"}
```

- `time` : date et heure réelles de l'échantillon (ISO 8601, à la milliseconde).
- Les valeurs du moniteur (`FC`, `SpO2`, `EtCO2`...) valent `None` au tout début, avant la
  première mesure, puis sont mises à jour à chaque battement / cycle respiratoire.
- Les lignes avec `"event": "preset"` marquent un changement de situation clinique.

Situations cliniques (presets) :

```python
human_stream.presets("ecg")                                   # liste des presets
human_stream.get_latest("ecg", preset="Atrial fibrillation")  # change à partir de maintenant
human_stream.stop("ecg")                                      # arrête ; l'appel suivant redémarre
```

## Démonstration

```
uv run python human_stream.py
```

Affiche chaque seconde le nombre de nouvelles lignes et la dernière valeur de chaque courbe
(Ctrl+C pour arrêter).

## Fichiers

- `human_stream.py` : `get_latest()`, `presets()`, `stop()`
- `stream_export.py` : lecture en temps réel d'une courbe
- `ecg.py`, `spo2.py`, `capnography.py`, `pression_arterielle.py` : modèles des courbes
