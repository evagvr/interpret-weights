"""Validarea semantica, top-k overlap, cache-ul LLM, repararea ponderilor si variantele LR."""
import json
import math

import numpy as np
import pytest

import src.llm as llm
from src.classifiers import parse_external_weights, weights_to_payload
from src.evaluation import make_lr_variants, repair_metrics, topk_overlap, topk_reference
from src.prompting import build_weight_repair_prompt

NAMES = [f"w{i}" for i in range(100)]


def status_of(text, task="decision_reconstruction", names=NAMES):
    return llm.check_response({"raw_response": text, "error": None}, task, names)[0]


# --- Validare semantica ------------------------------------------------------

VALID_RECON = {"logit": 1.5, "prediction": 1, "top_positive": [3, 7], "top_negative": [68]}


@pytest.mark.parametrize("change", [
    {"logit": "NaN"}, {"logit": "Infinity"}, {"logit": "-Infinity"},
    {"top_positive": [999]}, {"top_positive": [-1]}, {"top_positive": [3, 3]},
    {"top_positive": [True]}, {"top_positive": [3.0]},
    {"top_positive": [3], "top_negative": [3]},
    {"top_positive": [1, 2, 3, 4]},
    {"prediction": 2}, {"prediction": True}, {"prediction": 1.0},
])
def test_invalid_reconstruction_responses(change):
    obj = {**VALID_RECON, **change}
    text = json.dumps(obj).replace('"NaN"', "NaN").replace('"Infinity"', "Infinity").replace('"-Infinity"', "-Infinity")
    assert status_of(text) == "invalid"


def test_wrong_but_valid_logit_is_a_result_not_an_error():
    # Un logit finit, chiar daca e calculat gresit, este un raspuns valid.
    assert status_of(json.dumps({**VALID_RECON, "logit": -123.4, "prediction": 1})) == "valid"


@pytest.mark.parametrize("obj, ok", [
    ({"estimated_accuracy": 0.7, "reasoning": "x"}, True),
    ({"estimated_accuracy": 1.5, "reasoning": "x"}, False),
    ({"estimated_accuracy": -0.1, "reasoning": "x"}, False),
    ({"estimated_accuracy": True, "reasoning": "x"}, False),
])
def test_accuracy_estimation_range(obj, ok):
    assert (status_of(json.dumps(obj), "accuracy_estimation") == "valid") == ok


def test_accuracy_estimation_nan():
    assert status_of('{"estimated_accuracy": NaN, "reasoning": "x"}', "accuracy_estimation") == "invalid"


@pytest.mark.parametrize("obj, ok", [
    ({"sentiment": 1, "confidence": 0.8, "key_features": [1, 2], "explanation": "x"}, True),
    ({"sentiment": 1, "confidence": 1.2, "key_features": [1], "explanation": "x"}, False),
    ({"sentiment": 3, "confidence": 0.5, "key_features": [1], "explanation": "x"}, False),
    ({"sentiment": 0, "confidence": 0.5, "key_features": [100], "explanation": "x"}, False),
])
def test_tfidf_interpretation_validation(obj, ok):
    assert (status_of(json.dumps(obj), "tfidf_interpretation") == "valid") == ok


def test_weight_generation_validation():
    good = weights_to_payload(np.ones(100), 0.0, NAMES)
    assert status_of(json.dumps(good), "weight_generation") == "valid"
    short = {**good, "weights": good["weights"][:99]}
    assert status_of(json.dumps(short), "weight_generation") == "invalid"
    assert status_of(json.dumps(good).replace('"weight": 1.0', '"weight": NaN', 1), "weight_generation") == "invalid"
    assert status_of(json.dumps({**good, "intercept": "x"}), "weight_generation") == "invalid"
    assert status_of(json.dumps(good).replace('"intercept": 0.0', '"intercept": Infinity'), "weight_generation") == "invalid"
    no_intercept = {"weights": good["weights"]}
    assert status_of(json.dumps(no_intercept), "weight_generation") == "invalid"
    assert status_of(json.dumps(no_intercept), "weight_repair") == "valid"


def test_status_categories():
    assert llm.check_response(None, "accuracy_estimation", NAMES)[0] == "missing"
    assert llm.check_response({"error": "HTTPError"}, "accuracy_estimation", NAMES)[0] == "api_error"
    assert llm.check_response({"raw_response": "nu stiu", "error": None}, "accuracy_estimation", NAMES)[0] == "invalid"


# --- Top-k overlap -----------------------------------------------------------

def test_topk_basic_and_fewer_claims():
    contrib = {1: 0.9, 2: 0.5, 3: 0.1, 4: -0.7, 5: 0.0}
    assert topk_reference(contrib, 2, +1) == ({1, 2}, 2)
    assert topk_overlap(contrib, [1, 2], 2, +1) == 1.0
    assert topk_overlap(contrib, [1, 3], 2, +1) == 0.5      # 3 are semn corect, dar nu e dominant
    assert topk_overlap(contrib, [1], 2, +1) == 0.5         # prea putini indici = ratare
    assert topk_overlap(contrib, [4], 3, -1) == 1.0         # o singura contributie negativa: k_eff = 1
    assert topk_overlap(contrib, [5], 3, -1) == 0.0         # contributia 0 nu e niciodata dominanta


def test_topk_ties_and_empty():
    contrib = {1: 0.5, 2: 0.5, 3: 0.2}
    ref, k_eff = topk_reference(contrib, 1, +1)
    assert ref == {1, 2} and k_eff == 1                     # egalitate la granita: ambele acceptate
    assert topk_overlap(contrib, [2], 1, +1) == 1.0
    assert math.isnan(topk_overlap({1: 0.3}, [], 3, -1))    # nicio contributie negativa: nedefinit


# --- Cache, reincercari, repetari --------------------------------------------

CFG = {"llm": {"mode": "api", "temperature": 0.0, "max_retries": 1, "min_seconds_between_calls": 0}}
MODEL = {"name": "gpt-oss", "provider": "groq", "model_id": "openai/gpt-oss-20b", "enabled": True}


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(llm, "ROOT", tmp_path)   # fara .env real in teste
    monkeypatch.setenv("ALLOW_API_CALLS", "1")
    monkeypatch.setenv("GROQ_API_KEY", "fals")
    calls = []

    def fake_call(prompt, model_cfg, config):
        calls.append(prompt)
        if fake_call.fail:
            raise RuntimeError("HTTP 503 simulat")
        return '{"estimated_accuracy": 0.7, "reasoning": "x"}'
    fake_call.fail = False
    monkeypatch.setattr(llm, "call_api", fake_call)
    return tmp_path, calls, fake_call


def test_cache_is_reused(api_env):
    _, calls, _ = api_env
    llm.get_response("P", "exp", "p1", MODEL, CFG)
    llm.get_response("P", "exp", "p1", MODEL, CFG)
    assert len(calls) == 1


def test_failed_call_is_retried_later_and_error_kept(api_env):
    tmp, calls, fake = api_env
    fake.fail = True
    rec = llm.get_response("P", "exp", "p1", MODEL, CFG)
    assert rec["error"] and not (tmp / "llm_responses/exp/gpt-oss/p1.json").exists()
    fake.fail = False
    rec = llm.get_response("P", "exp", "p1", MODEL, CFG)
    assert rec["error"] is None and len(calls) == 2
    errors = (tmp / "llm_responses/exp/gpt-oss/p1.errors.jsonl").read_text().splitlines()
    assert len(errors) == 1                                 # eroarea veche este pastrata


def test_intentional_repetition_gets_new_response(api_env):
    tmp, calls, _ = api_env
    llm.get_response("P", "exp", "p1", MODEL, CFG)
    llm.get_response("P", "exp", "p1", MODEL, CFG, run_id="r2")
    assert len(calls) == 2 and (tmp / "llm_responses/exp/gpt-oss/p1__r2.json").exists()


def test_cache_refuses_other_model_or_settings(api_env):
    llm.get_response("P", "exp", "p1", MODEL, CFG)
    with pytest.raises(ValueError):
        llm.get_response("P", "exp", "p1", {**MODEL, "model_id": "alt-model"}, CFG)
    with pytest.raises(ValueError):
        llm.get_response("P", "exp", "p1", MODEL, {"llm": {**CFG["llm"], "temperature": 0.7}})


def test_manual_import_requires_real_model_id(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "RESULTS_DIR", tmp_path)
    manual = tmp_path / "llm_responses/exp/claude-web/p1.txt"
    manual.parent.mkdir(parents=True)
    manual.write_text("{}")
    cfg = {"llm": {**CFG["llm"], "mode": "offline"}}
    with pytest.raises(ValueError, match="COMPLETATI|model_id"):
        llm.get_response("P", "exp", "p1", {"name": "claude-web", "provider": "manual",
                                            "model_id": "COMPLETATI: ..."}, cfg)


# --- Reparare si variante ------------------------------------------------------

def test_repair_prompt_hides_original_information():
    w_orig = np.linspace(-1, 1, 100)
    w_bad = w_orig.copy(); w_bad[[5, 50]] *= -1
    prompt = build_weight_repair_prompt(w_bad, 0.25, NAMES)
    assert f"{w_orig[5]:.4f}" not in prompt                 # ponderea originala a indexului 5 nu apare
    assert "damaged" in prompt and "50 |" in prompt
    for forbidden in ["10%", "accuracy", "sign_flip"]:
        assert forbidden not in prompt


def test_repair_metrics_separate_weights_from_performance():
    w = np.array([1.0, -2.0, 3.0, 0.5])
    bad = np.array([-1.0, -2.0, 3.0, 0.5])
    fixed = np.array([0.2, -2.0, 3.0, -0.5])                # repara 0, strica 3
    m = repair_metrics(w, bad, fixed, [0])
    assert m["damaged_sign_restored"] == 1 and m["intact_sign_broken"] == 1
    assert m["intact_weights_changed"] == 1


def test_repair_payload_without_intercept():
    payload = {"weights": weights_to_payload(np.ones(3), 0, ["a", "b", "c"])["weights"]}
    w, b = parse_external_weights(payload, ["a", "b", "c"], require_intercept=False)
    assert b is None and w.tolist() == [1, 1, 1]


def test_variants_are_reproducible_and_neutrally_named():
    w = np.linspace(-2, 2, 100)
    a, b = make_lr_variants(w, 0.1), make_lr_variants(w, 0.1)
    assert [v["variant_id"] for v in a] == ["V1", "V2", "V3", "V4"]
    assert all(np.array_equal(x["w"], y["w"]) for x, y in zip(a, b))
    assert sorted(v["hidden_description"] for v in a)[0] == "original"


def test_pilot_documents_are_subset_of_original_sample(P):
    from src.data import sample_fixed_documents
    from src.pilot import pilot_documents
    small = pilot_documents(P["splits"]["validation"], 10, 42)
    big = sample_fixed_documents(P["splits"]["validation"], 20, 42)
    assert set(small.index) <= set(big.index) and small["label"].sum() == 5 and len(small) == 10


def test_save_result_does_not_duplicate_identical_records(tmp_path, monkeypatch):
    import src.evaluation as ev
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    rec = {"experiment": "x", "source": "run", "seed": 42, "value": 0.5}
    ev.save_result(rec, "demo", "m")
    ev.save_result(rec, "demo", "m")                       # aceeasi celula rulata din nou
    ev.save_result({**rec, "value": 0.6}, "demo", "m")     # rezultat diferit: se adauga
    assert len(ev.load_results("demo", "m")) == 2
