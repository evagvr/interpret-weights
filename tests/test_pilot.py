"""Modele dezactivate, .env, artefactele comune si pilotul (fara retea, fara apeluri reale)."""
import json

import numpy as np
import pytest

import src.llm as llm

CFG_API = {"llm": {"mode": "api", "temperature": 0.0, "max_retries": 1,
                   "min_seconds_between_calls": 0}}


class FakeResponse:
    def __init__(self, data, status=200):
        self._data, self.status_code, self.headers = data, status, {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._data


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Rezultate si .env intr-un folder temporar; requests.post inregistrat, nu trimis."""
    import requests
    monkeypatch.setattr(llm, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(llm, "ROOT", tmp_path)
    for k in ("ALLOW_API_CALLS", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(k, "")      # inregistreaza starea initiala, restaurata dupa test
        monkeypatch.delenv(k)
    sent = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.append({"url": url, "headers": headers, "json": json})
        if "generativelanguage" in url:
            return FakeResponse({"candidates": [{"content": {"parts": [
                {"text": '{"estimated_accuracy": 0.7, '}, {"text": '"reasoning": "x"}'}]}}]})
        return FakeResponse({"choices": [{"message": {"content": '{"estimated_accuracy": 0.6, "reasoning": "y"}'}}]})
    monkeypatch.setattr(requests, "post", fake_post)
    return tmp_path, sent


def test_mixed_config_only_enabled_model_makes_calls(sandbox, monkeypatch):
    tmp, sent = sandbox
    monkeypatch.setenv("ALLOW_API_CALLS", "1")
    monkeypatch.setenv("GROQ_API_KEY", "fals")
    models = [
        {"name": "gpt-oss-120b", "provider": "groq", "model_id": "openai/gpt-oss-120b", "enabled": True},
        {"name": "gemini", "provider": "gemini", "model_id": "gemini-2.5-flash", "enabled": False},
        {"name": "gemma", "provider": "openrouter", "model_id": "google/gemma-4-26b-a4b-it:free", "enabled": False},
        {"name": "claude-web", "provider": "manual", "model_id": "Claude (test)", "enabled": False},
    ]
    # un raspuns manual salvat pentru un model dezactivat se importa in continuare
    manual = tmp / "llm_responses" / "exp" / "claude-web" / "p1.txt"
    manual.parent.mkdir(parents=True)
    manual.write_text('{"estimated_accuracy": 0.5, "reasoning": "z"}')
    out = {m["name"]: llm.get_response("P", "exp", "p1", m, CFG_API) for m in models}
    assert len(sent) == 1 and "groq" in sent[0]["url"]      # doar modelul activ
    assert out["gpt-oss-120b"]["raw_response"]
    assert out["gemini"] is None and out["gemma"] is None   # dezactivate: missing, fara eroare
    assert out["claude-web"]["source"] == "manual"
    statuses = [llm.check_response(out[n], "accuracy_estimation", [])[0] for n in out]
    assert statuses == ["valid", "missing", "missing", "valid"]


def test_disabled_model_without_permission_still_makes_no_call(sandbox):
    _, sent = sandbox
    m = {"name": "gemini", "provider": "gemini", "model_id": "gemini-2.5-flash", "enabled": False}
    assert llm.get_response("P", "exp", "p1", m, CFG_API) is None
    assert sent == []


def test_dotenv_is_loaded_without_overwriting_or_printing(sandbox, monkeypatch, capsys):
    tmp, _ = sandbox
    (tmp / ".env").write_text("GEMINI_API_KEY=cheie-din-env\nGROQ_API_KEY=din-env\n# comentariu\n")
    monkeypatch.setenv("GROQ_API_KEY", "deja-setata")
    loaded = llm.load_dotenv_file()
    import os
    assert loaded == ["GEMINI_API_KEY"]                     # doar numele, nu valorile
    assert os.environ["GEMINI_API_KEY"] == "cheie-din-env"
    assert os.environ["GROQ_API_KEY"] == "deja-setata"      # nesuprascrisa
    assert "cheie-din-env" not in capsys.readouterr().out


def test_gemini_request_and_response_format_simulated(sandbox):
    tmp, sent = sandbox
    (tmp / ".env").write_text("ALLOW_API_CALLS=1\nGEMINI_API_KEY=cheie-secreta\n")
    m = {"name": "gemini", "provider": "gemini", "model_id": "gemini-2.5-flash", "enabled": True}
    rec = llm.get_response("PROMPT", "exp", "p1", m, CFG_API)   # .env citit automat
    req = sent[0]
    assert req["url"] == ("https://generativelanguage.googleapis.com/v1beta/models/"
                          "gemini-2.5-flash:generateContent")
    assert req["headers"]["x-goog-api-key"] == "cheie-secreta"
    assert "key=" not in req["url"]                              # cheia nu e in URL
    assert req["json"] == {"contents": [{"parts": [{"text": "PROMPT"}]}],
                           "generationConfig": {"temperature": 0.0}}
    assert rec["raw_response"] == '{"estimated_accuracy": 0.7, "reasoning": "x"}'  # parti concatenate
    assert llm.check_response(rec, "accuracy_estimation", [])[0] == "valid"
    saved = (tmp / "llm_responses" / "exp" / "gemini" / "p1.json").read_text()
    assert "cheie-secreta" not in saved                          # cheia nu se salveaza


# --- Artefactele comune ------------------------------------------------------

def test_load_common_weights_matches_csv():
    import pandas as pd
    from src.classifiers import load_common_weights
    from src.config import ARTIFACTS_DIR
    w, b = load_common_weights(100)
    table = pd.read_csv(ARTIFACTS_DIR / "lr_weights_100.csv", keep_default_na=False)
    assert len(w) == 100 and np.allclose(w, table["weight"].to_numpy()) and np.isfinite(b)


def test_check_weights_match_tolerance():
    from src.classifiers import WEIGHT_ATOL, check_weights_match
    w, b = np.linspace(-1, 1, 100), -0.15
    assert check_weights_match(w + WEIGHT_ATOL / 10, b, w, b) < WEIGHT_ATOL
    with pytest.raises(ValueError, match="requirements-lock"):
        check_weights_match(w + 10 * WEIGHT_ATOL, b, w, b)
    with pytest.raises(ValueError):
        check_weights_match(w, b + 1.0, w, b)                    # interceptul conteaza
    with pytest.raises(ValueError):
        check_weights_match(w[:50], b, w, b)


def _artifact_dir_copy(tmp_path, monkeypatch):
    import shutil
    import src.classifiers as cl
    import src.pipeline as pl
    import src.representation as rp
    from src.config import ARTIFACTS_DIR
    art = tmp_path / "artifacts"
    shutil.copytree(ARTIFACTS_DIR, art)
    for mod in (cl, pl, rp):
        monkeypatch.setattr(mod, "ARTIFACTS_DIR", art)
    return art


def test_pipeline_does_not_overwrite_artifacts(P, tmp_path, monkeypatch):
    import hashlib
    from src.pipeline import prepare_all
    art = _artifact_dir_copy(tmp_path, monkeypatch)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in art.iterdir()}
    Q = prepare_all(save=True, verbose=False)
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in art.iterdir()}
    assert before == after
    assert Q["lr_weight_diff_vs_saved"] <= 1e-3


def test_pipeline_stops_if_common_weights_differ(P, tmp_path, monkeypatch):
    from src.pipeline import prepare_all
    art = _artifact_dir_copy(tmp_path, monkeypatch)
    path = art / "lr_weights_100.json"
    payload = json.loads(path.read_text())
    payload["intercept"] += 0.05                               # alt clasificator
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="difera de cele comune"):
        prepare_all(save=True, verbose=False)
    assert json.loads(path.read_text())["intercept"] == payload["intercept"]  # nesuprascris


# --- Pilotul: rulare pe un model si rulare offline pe modelele participante ---

def test_pilot_collect_one_model_and_centralize_offline(P, tmp_path, monkeypatch):
    import copy

    import requests

    import src.pilot as pilot
    from src.config import load_config
    monkeypatch.setattr(llm, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(pilot, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(requests, "post", lambda *a, **k: (_ for _ in ()).throw(AssertionError("retea!")))
    cfg = copy.deepcopy(load_config())
    cfg["llm"]["mode"] = "offline"
    for m in cfg["llm"]["models"]:
        if "COMPLETATI" in m["model_id"]:
            m["model_id"] = f"{m['name']} (test)"
    participants = cfg["pilot"]["models"]
    assert len(participants) == 4

    # rulare pe un singur model -> tabel cu sufix
    df = P["splits"]["validation"]
    doc = str(pilot.pilot_documents(df, 10, cfg["seed"])["index"].iloc[0])
    for name in participants:
        f = tmp_path / "llm_responses" / "pilot_reconstruction_vocab" / name / f"doc_{doc}.txt"
        f.parent.mkdir(parents=True)
        f.write_text('{"logit": -0.5, "prediction": 0, "top_positive": [], "top_negative": []}')
    pilot.run_pilot("vocab", pilot.participant_models(cfg, ["claude-web"]), cfg, P=P)
    assert (tmp_path / "pilot" / "pilot_vocab_10docs__claude-web_summary.csv").exists()
    assert not (tmp_path / "pilot" / "pilot_vocab_10docs_summary.csv").exists()

    # implicit: exact modelele din pilot.models, fara chei
    _, summary = pilot.run_pilot("vocab", None, cfg, P=P)
    assert summary["model_name"].tolist() == participants
    assert (summary["n_valid"] + summary["n_invalid"] == 1).all()
    assert (tmp_path / "pilot" / "pilot_vocab_10docs_summary.csv").exists()
    with pytest.raises(ValueError, match="necunoscute"):
        pilot.participant_models(cfg, ["nu-exista"])
