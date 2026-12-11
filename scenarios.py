'''Scenarios saved by the user: a JSON file with, for each name, the values that differ from the base patient.'''

import json
from pathlib import Path

# File of the saved scenarios, next to this module (not tracked by git)
SAVE_FILE = Path(__file__).with_name("saved_scenarios.json")


def load_scenarios(path=SAVE_FILE):
    '''Returns the saved scenarios {name: changes}, {} if nothing was saved yet'''
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def save_scenario(name, values, base, path=SAVE_FILE):
    '''
    Saves under `name` the values that differ from `base` and returns them.
    Raises ValueError if the name is empty or already saved.
    '''
    name = name.strip()
    if not name:
        raise ValueError("The scenario needs a name")
    saved = load_scenarios(path)
    if name in saved:
        raise ValueError(f"A scenario named '{name}' already exists")
    saved[name] = {key: value for key, value in values.items() if base.get(key) != value}
    with open(path, "w", encoding="utf-8") as file:
        json.dump(saved, file, indent=4)
    return saved[name]
