import pytest

import src.llm as llm
from src.prompting import SCHEMAS, build_accuracy_information

CFG_OFFLINE = {"llm": {"mode": "offline", "temperature": 0, "max_retries": 1,
                       "min_seconds_between_calls": 0}}
MANUAL_MODEL = {"name": "claude-web", "provider": "manual", "model_id": "test"}
GROQ_MODEL = {"name": "gpt-oss", "provider": "groq", "model_id": "openai/gpt-oss-20b",
              "enabled": True}


@pytest.fixture
def tmp_results(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "RESULTS_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def no_network(monkeypatch):
    import requests

    def boom(*a, **k):
        raise AssertionError("Apel de retea neasteptat!")
    monkeypatch.setattr(requests, "post", boom)


def test_offline_mode_makes_no_call_and_exports_prompt(tmp_results, no_network):
    rec = llm.get_response("PROMPT", "exp", "p1", GROQ_MODEL, CFG_OFFLINE)
    assert rec is None
    assert (tmp_results / "llm_prompts" / "exp" / "p1.txt").read_text() == "PROMPT"


def test_api_mode_without_permission_is_refused(tmp_results, no_network, monkeypatch):
    monkeypatch.setattr(llm, "ROOT", tmp_results)
    monkeypatch.delenv("ALLOW_API_CALLS", raising=False)
    cfg = {"llm": {**CFG_OFFLINE["llm"], "mode": "api"}}
    with pytest.raises(PermissionError):
        llm.get_response("PROMPT", "exp", "p1", GROQ_MODEL, cfg)


def test_openrouter_requires_free_model(monkeypatch):
    monkeypatch.setenv("ALLOW_API_CALLS", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    with pytest.raises(PermissionError, match=":free"):
        llm.check_api_allowed({"name": "m", "provider": "openrouter",
                               "model_id": "vendor/paid-model", "enabled": True})


def test_manual_import(tmp_results, no_network):
    manual = tmp_results / "llm_responses" / "exp" / "claude-web" / "p1.txt"
    manual.parent.mkdir(parents=True)
    manual.write_text('Iata:\n```json\n{"logit": 1.5, "prediction": 1, '
                      '"top_positive": [3], "top_negative": []}\n```')
    rec = llm.get_response("PROMPT", "exp", "p1", MANUAL_MODEL, CFG_OFFLINE)
    obj, err = llm.parse_response(rec, SCHEMAS["decision_reconstruction"])
    assert err is None and obj["prediction"] == 1 and rec["source"] == "manual"
    assert (manual.parent / "p1.json").exists()  # salvat cu metadate
    # Acelasi prompt -> se refoloseste; alt prompt -> eroare, nu amestecam versiuni
    assert llm.get_response("PROMPT", "exp", "p1", MANUAL_MODEL, CFG_OFFLINE)["raw_response"]
    with pytest.raises(ValueError):
        llm.get_response("ALT PROMPT", "exp", "p1", MANUAL_MODEL, CFG_OFFLINE)


@pytest.mark.parametrize("text, ok", [
    ('{"estimated_accuracy": 0.8, "reasoning": "x"}', True),
    ('Raspuns: {"estimated_accuracy": 0.8, "reasoning": "x"} gata', True),
    ('{"estimated_accuracy": "80%", "reasoning": "x"}', False),
    ('{"estimated_accuracy": 0.8}', False),
    ('nu stiu', False),
    ('{"estimated_accuracy": 0.8, ', False),
])
def test_json_validation(text, ok):
    obj, err = llm.parse_response({"raw_response": text}, SCHEMAS["accuracy_estimation"])
    assert (err is None) == ok


def test_accuracy_prompt_has_no_unknown_conditions():
    with pytest.raises(ValueError):
        build_accuracy_information("validation_accuracy", [1.0], 0.0, ["bun"])
