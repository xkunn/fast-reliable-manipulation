"""Load a named LIBERO chunk-policy recipe or an individual evaluation YAML file."""
from pathlib import Path

import yaml


def load_recipe(name_or_path):
    path = Path(name_or_path)
    if path.is_file() or path.suffix in (".yaml", ".yml"):
        return yaml.safe_load(path.read_text())
    presets = Path(__file__).resolve().parents[1] / "experiments/chunk-policies.yaml"
    recipes = yaml.safe_load(presets.read_text())
    name = str(name_or_path)
    if name not in recipes:
        raise ValueError(f"Unknown chunk recipe {name!r}. Choose from {', '.join(recipes)}.")
    return recipes[name]
