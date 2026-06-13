import json
from pathlib import Path

CONFIG_FILE = Path(__file__).parent.parent.parent / "llm_config.json"

DEFAULTS = {
    "backend": "ollama",
    "ollama_base_url": "http://localhost:11434",
    "ollama_model": "llama3.2:3b",
    "hf_model": "microsoft/Phi-3.5-mini-instruct",
    "hf_token": "",
    "hf_use_local": False,
    "base_model": "microsoft/Phi-3.5-mini-instruct",
    "adapter_path": "",
    "ba_model": "",
    "architect_model": "",
    "dev_model": "",
    "qa_model": "",
}


def load() -> dict:
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text())
            return {**DEFAULTS, **data}
        except Exception:
            pass
    return dict(DEFAULTS)


def save(updates: dict) -> dict:
    current = load()
    current.update(updates)
    CONFIG_FILE.write_text(json.dumps(current, indent=2))
    return current
