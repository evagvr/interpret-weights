"""Acces minimal la LLM-uri, cu cost zero si fara apeluri accidentale.

Trei moduri (config.json -> llm.mode):
- "offline": nu iese nimic pe retea. Se folosesc doar raspunsurile deja salvate.
- "manual":  promptul se scrie intr-un fisier .txt; raspunsul din interfata web
             (Claude / ChatGPT / Gemini) se lipeste intr-un .txt in folderul
             modelului si este importat de cod.
- "api":     apeluri reale catre Gemini / Groq / OpenRouter. Pornesc DOAR daca:
             modelul are "enabled": true, cheia exista in variabila de mediu,
             iar variabila ALLOW_API_CALLS este "1".

Nu exista fallback catre alt model sau alt furnizor. Daca un apel esueaza,
eroarea se salveaza si experimentul continua cu urmatorul document.

Unde se salveaza totul (pentru reproductibilitate):
- results/llm_prompts/<experiment>/<prompt_id>.txt                  promptul exact
- results/llm_responses/<experiment>/<model_name>/<prompt_id>.json  raspuns + metadate
- results/llm_responses/<experiment>/<model_name>/<prompt_id>.txt   raspunsul lipit
  (doar in modul manual)
- results/llm_responses/<experiment>/<model_name>/<prompt_id>.errors.jsonl  erorile API
- repetari intentionate: acelasi nume cu sufixul __r2, __r3 ... (parametrul run_id)
Un raspuns salvat nu se mai cere a doua oara.
Un apel esuat nu se salveaza ca raspuns, deci se reincearca la rularea urmatoare.
"""
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone

from src.config import RESULTS_DIR, ROOT, load_config

API_KEY_ENV = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY",
               "openrouter": "OPENROUTER_API_KEY"}
_last_call_time = 0.0


def load_dotenv_file(path=None):
    """Citeste perechi CHEIE=valoare din .env (fara biblioteci in plus).

    Nu suprascrie variabilele deja setate in sistem si nu afiseaza valorile.
    Intoarce doar numele variabilelor noi. get_response() o apeleaza automat
    inainte de un apel API.
    """
    path = path or ROOT / ".env"
    loaded = []
    if not os.path.exists(path):
        return loaded
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                key = key.strip()
                if key not in os.environ:
                    os.environ[key] = value.strip().strip('"').strip("'")
                    loaded.append(key)
    return loaded


def prompt_sha256(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _paths(experiment, model_name, prompt_id, run_id="r1"):
    """Caile fisierelor pentru un prompt si o incercare (run_id).

    run_id = "r1" (implicit) -> <prompt_id>.json / .txt
    alt run_id (de ex. "r2")  -> <prompt_id>__r2.json / .txt
    O repetare intentionata a experimentului primeste alt run_id, ca sa nu
    refoloseasca automat raspunsul primei incercari.
    """
    stem = prompt_id if run_id == "r1" else f"{prompt_id}__{run_id}"
    prompt_path = RESULTS_DIR / "llm_prompts" / experiment / f"{prompt_id}.txt"
    resp_dir = RESULTS_DIR / "llm_responses" / experiment / model_name
    return (prompt_path, resp_dir / f"{stem}.json", resp_dir / f"{stem}.txt",
            resp_dir / f"{stem}.errors.jsonl")


def export_prompt(prompt, experiment, prompt_id):
    """Scrie promptul intr-un fisier, ca sa poata fi copiat in interfata web."""
    path = _paths(experiment, "_", prompt_id)[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(prompt, encoding="utf-8")
    return path


def _save_record(record, json_path):
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)


def _generation_settings(model_cfg, config):
    """Ce face parte din "cheia" unui raspuns, pe langa prompt."""
    settings = {"provider": model_cfg.get("provider", "manual"), "model_id": model_cfg.get("model_id")}
    if settings["provider"] != "manual":
        settings["temperature"] = config["llm"]["temperature"]
    return settings


def get_response(prompt, experiment, prompt_id, model_cfg, config=None, run_id="r1"):
    """Intoarce un dictionar cu raspunsul brut si metadatele, sau None.

    None = "inca nu exista raspuns" (de ex. in modul manual, inainte de lipirea
    raspunsului). Ordinea: raspuns salvat -> raspuns manual -> API (doar pentru
    modelele cu "enabled": true; un model dezactivat nu genereaza trafic).

    - Un raspuns salvat se refoloseste doar daca promptul, furnizorul, modelul
      si setarile de generare sunt identice; altfel ValueError.
    - Un apel API esuat nu se salveaza ca raspuns: eroarea se adauga in
      <prompt_id>.errors.jsonl, iar la urmatoarea rulare se reincearca.
    """
    config = config or load_config()
    mode = config["llm"]["mode"]
    export_prompt(prompt, experiment, prompt_id)
    _, json_path, manual_path, errors_path = _paths(experiment, model_cfg["name"], prompt_id, run_id)
    expected = {"prompt_sha256": prompt_sha256(prompt), **_generation_settings(model_cfg, config)}

    if json_path.exists():
        with open(json_path, encoding="utf-8") as f:
            record = json.load(f)
        saved = {"prompt_sha256": record.get("prompt_sha256"),
                 **record.get("generation", {"provider": record.get("provider"),
                                             "model_id": record.get("model_id")})}
        if saved != expected:
            raise ValueError(
                f"{json_path} a fost salvat pentru alt prompt sau alt model/configuratie "
                f"({saved} vs {expected}). Folositi alt experiment sau run_id.")
        return record

    if manual_path.exists():
        if "COMPLETATI" in str(model_cfg.get("model_id")):
            raise ValueError(f"Completati in config.json model_id pentru {model_cfg['name']} "
                             "(modelul exact afisat in interfata) inainte de import.")
        record = _base_record(prompt, experiment, prompt_id, model_cfg, config, "manual", run_id)
        record["raw_response"] = manual_path.read_text(encoding="utf-8")
        _save_record(record, json_path)
        return record

    if mode != "api" or model_cfg.get("provider", "manual") == "manual":
        return None
    if not model_cfg.get("enabled"):
        # Model dezactivat, fara raspuns salvat: niciun apel, statusul ramane "missing".
        return None

    load_dotenv_file()  # cheile din .env (fara suprascriere, fara afisare)
    record = _base_record(prompt, experiment, prompt_id, model_cfg, config, "api", run_id)
    try:
        record["raw_response"] = call_api(prompt, model_cfg, config)
    except PermissionError:
        raise  # configurare lipsa: oprim, nu salvam nimic
    except Exception as exc:  # eroarea se pastreaza, dar nu se salveaza ca raspuns
        record["error"] = f"{type(exc).__name__}: {exc}"
        errors_path.parent.mkdir(parents=True, exist_ok=True)
        with open(errors_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record
    _save_record(record, json_path)
    return record


def _base_record(prompt, experiment, prompt_id, model_cfg, config, source, run_id):
    generation = _generation_settings(model_cfg, config)
    return {
        "experiment": experiment, "prompt_id": prompt_id, "run_id": run_id,
        "model_name": model_cfg["name"], "provider": generation["provider"],
        "model_id": generation["model_id"], "generation": generation, "source": source,
        # interfata (API / web), pentru comparatia API vs. web
        "interface": model_cfg.get("interface"),
        "prompt_sha256": prompt_sha256(prompt), "prompt": prompt,
        "raw_response": None, "error": None,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# Apeluri API (doar in modul "api")
# ---------------------------------------------------------------------------

def check_api_allowed(model_cfg):
    """Ridica PermissionError daca un apel real nu are voie sa porneasca."""
    if os.environ.get("ALLOW_API_CALLS") != "1":
        raise PermissionError("Apelurile API sunt oprite. Setati ALLOW_API_CALLS=1 in .env.")
    if not model_cfg.get("enabled"):
        raise PermissionError(f"Modelul {model_cfg['name']} are enabled=false in config.json.")
    provider = model_cfg["provider"]
    if provider not in API_KEY_ENV:
        raise PermissionError(f"Furnizor necunoscut: {provider}")
    if not os.environ.get(API_KEY_ENV[provider]):
        raise PermissionError(f"Lipseste cheia {API_KEY_ENV[provider]} in .env.")
    if not model_cfg.get("model_id"):
        raise PermissionError("model_id lipseste: completati-l dupa verificare.")
    if provider == "openrouter" and not model_cfg["model_id"].endswith(":free"):
        raise PermissionError("Pe OpenRouter acceptam doar modele cu sufixul ':free'.")


def call_api(prompt, model_cfg, config):
    """Un singur apel real, cu respectarea limitelor si retry la 429 / 5xx."""
    import requests  # import local: nu e nevoie de el in modul offline

    global _last_call_time
    check_api_allowed(model_cfg)
    provider, model_id = model_cfg["provider"], model_cfg["model_id"]
    key = os.environ[API_KEY_ENV[provider]]
    temperature = config["llm"]["temperature"]

    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
        headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
        body = {"contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temperature}}
    else:
        url = {"groq": "https://api.groq.com/openai/v1/chat/completions",
               "openrouter": "https://openrouter.ai/api/v1/chat/completions"}[provider]
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        body = {"model": model_id, "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}]}

        if provider == "groq":
            body["max_completion_tokens"] = 6500

    for attempt in range(config["llm"]["max_retries"]):
        wait = config["llm"]["min_seconds_between_calls"] - (time.time() - _last_call_time)
        if wait > 0:
            time.sleep(wait)
        _last_call_time = time.time()
        resp = requests.post(url, headers=headers, json=body, timeout=120)
        if resp.status_code == 429 or resp.status_code >= 500:
            delay = float(resp.headers.get("retry-after", 10 * (attempt + 1)))
            print(f"[{model_cfg['name']}] HTTP {resp.status_code}, astept {delay:.0f}s ...")
            time.sleep(delay)
            continue
        resp.raise_for_status()
        data = resp.json()
        if provider == "gemini":
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts)
        if provider == "groq":
            print("Finish reason:", data["choices"][0].get("finish_reason"))
            print("Token usage:", data.get("usage"))
        return data["choices"][0]["message"]["content"]
    raise RuntimeError(f"Limita de incercari depasita pentru {model_cfg['name']}")


# ---------------------------------------------------------------------------
# Parsarea si validarea raspunsurilor JSON
# ---------------------------------------------------------------------------

def extract_json(text):
    """Extrage primul obiect JSON dintr-un raspuns. Intoarce (obiect, eroare).

    Accepta raspunsuri inconjurate de ```json ... ``` sau de text explicativ.
    Nu "repara" JSON-ul: daca e invalid, intoarce eroarea (care se numara).
    """
    if not text:
        return None, "raspuns gol"
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            return None, "nu am gasit niciun obiect JSON"
        candidate = text[start:end + 1]
    try:
        return json.loads(candidate), None
    except json.JSONDecodeError as exc:
        return None, f"JSON invalid: {exc}"


def validate_fields(obj, schema):
    """Verifica tipurile cheilor obligatorii. schema = {"cheie": tip sau (tipuri)}.

    Intoarce o lista de erori (goala daca totul este in regula).
    """
    if not isinstance(obj, dict):
        return ["raspunsul nu este un obiect JSON"]
    errors = []
    for key, expected in schema.items():
        types = expected if isinstance(expected, tuple) else (expected,)
        if key not in obj:
            errors.append(f"lipseste cheia '{key}'")
        elif isinstance(obj[key], bool) and bool not in types:
            errors.append(f"'{key}' este true/false, nu {types}")  # bool e subclasa de int
        elif not isinstance(obj[key], types):
            errors.append(f"'{key}' nu are tipul asteptat {types}")
    return errors


def parse_response(record, schema):
    """Combina extract_json + validate_fields. Intoarce (obiect sau None, eroare sau None)."""
    if record is None:
        return None, "fara raspuns"
    if record.get("error"):
        return None, record["error"]
    obj, err = extract_json(record.get("raw_response"))
    if err:
        return None, err
    errors = validate_fields(obj, schema)
    return (obj, None) if not errors else (None, "; ".join(errors))


def check_response(record, task, feature_names):
    """Clasifica un raspuns in exact una din patru categorii.

    Intoarce (status, obiect, eroare), unde status este:
    - "missing":   nu exista raspuns (de ex. inca nelipit manual);
    - "api_error": apelul a esuat (eroarea este in record["error"]);
    - "invalid":   exista text, dar nu respecta protocolul (JSON, tipuri, NaN,
                   indici in afara vocabularului, valori in afara intervalului...);
    - "valid":     respecta protocolul. Poate fi totusi gresit (de ex. logit
                   calculat gresit); asta este un rezultat, nu o eroare.
    """
    from src.prompting import SCHEMAS, validate_semantics  # import local: evitam import circular

    if record is None:
        return "missing", None, None
    if record.get("error"):
        return "api_error", None, record["error"]
    obj, err = parse_response(record, SCHEMAS[task])
    if err:
        return "invalid", None, err
    errors = validate_semantics(task, obj, feature_names)
    if errors:
        return "invalid", None, "; ".join(errors)
    return "valid", obj, None


def enabled_models(config=None):
    """Modelele din config.json cu enabled=true."""
    config = config or load_config()
    return [m for m in config["llm"]["models"] if m.get("enabled")]
