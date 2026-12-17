"""Citirea configuratiei comune si caile proiectului.

Celelalte module folosesc ROOT, deci caile nu depind de folderul curent.
"""
import json
from pathlib import Path

# Folderul radacina al proiectului (cel care contine config.json).
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"
RESULTS_DIR = ROOT / "results"
PROMPTS_DIR = ROOT / "prompts"


def load_config(path=None):
    """Citeste config.json si il intoarce ca dictionar."""
    path = Path(path) if path else ROOT / "config.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)
