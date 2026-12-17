"""Fixture comun: pipeline-ul pe datele reale (descarcate o singura data)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def P():
    from src.pipeline import prepare_all
    try:
        return prepare_all(save=False, verbose=False)
    except OSError as exc:  # fara internet si fara cache local
        pytest.skip(f"Datele LaRoSeDa nu pot fi incarcate: {exc}")
