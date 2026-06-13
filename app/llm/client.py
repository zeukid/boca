import json
from collections.abc import Callable
from typing import AsyncIterator

import httpx

from app.llm.config import load as load_cfg
from app.llm.repair import (
    REPAIR_INSTRUCTION,
    JsonRepairError,
    extract_valid_json,
)


MAX_REPAIR_ATTEMPTS = 2
REPAIR_SYSTEM = (
    "You repair malformed JSON. Preserve all data and meaning. "
    "Return only the corrected JSON."
)


async def _resolve_ollama_model(model: str, base_url: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{base_url}/api/tags")
            resp.raise_for_status()
            installed = [m["name"] for m in resp.json().get("models", [])]
    except Exception:
        return model

    if not installed or model in installed:
        return model
    base = model.split(":")[0]
    for name in installed:
        if name.split(":")[0] == base:
            return name
    return installed[0]


async def _ollama_stream(
    system: str,
    user: str,
    model: str,
    base_url: str,
) -> AsyncIterator[str]:
    payload = {
        "model": model,
        "stream": True,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {
            "temperature": 0.2,
            "num_predict": 6000,
        },
    }
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("POST", f"{base_url}/api/chat", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    token = data.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if data.get("done"):
                        break
                except json.JSONDecodeError:
                    continue


async def _hf_stream(
    system: str,
    user: str,
    model: str,
    token: str,
) -> AsyncIterator[str]:
    url = f"https://api-inference.huggingface.co/models/{model}/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": True,
        "max_tokens": 6000,
        "temperature": 0.2,
    }

    async with httpx.AsyncClient(timeout=120) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                chunk = line[6:]
                if chunk == "[DONE]":
                    break
                try:
                    data = json.loads(chunk)
                    delta = data["choices"][0]["delta"].get("content", "")
                    if delta:
                        yield delta
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue


async def _hf_local_stream(
    system: str,
    user: str,
    model: str,
) -> AsyncIterator[str]:
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
        import torch
        import threading
    except ImportError:
        raise RuntimeError(
            "transformers and torch must be installed for local HuggingFace inference. "
            "Run: pip install transformers torch"
        )

    tokenizer = AutoTokenizer.from_pretrained(model)
    lm = AutoModelForCausalLM.from_pretrained(
        model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(lm.device)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = {**inputs, "streamer": streamer, "max_new_tokens": 6000, "temperature": 0.2, "do_sample": True}

    thread = threading.Thread(target=lm.generate, kwargs=gen_kwargs)
    thread.start()

    import asyncio
    for token in streamer:
        yield token
        await asyncio.sleep(0)

    thread.join()


async def _raw_stream(
    system: str,
    user: str,
    agent: str = "default",
    model_override: str | None = None,
) -> AsyncIterator[str]:
    cfg = load_cfg()
    backend: str = cfg["backend"]

    def resolve_model() -> str:
        override = cfg.get(f"{agent}_model", "")
        if override:
            return override
        if backend == "ollama":
            return cfg["ollama_model"]
        return cfg["hf_model"]

    model = model_override or resolve_model()

    if backend == "ollama":
        model = await _resolve_ollama_model(model, cfg["ollama_base_url"])
        async for token in _ollama_stream(
            system=system,
            user=user,
            model=model,
            base_url=cfg["ollama_base_url"],
        ):
            yield token

    elif backend == "huggingface":
        if cfg.get("hf_use_local"):
            async for token in _hf_local_stream(system=system, user=user, model=model):
                yield token
        else:
            async for token in _hf_stream(
                system=system,
                user=user,
                model=model,
                token=cfg.get("hf_token", ""),
            ):
                yield token

    else:
        raise ValueError(f"Unknown LLM backend: {backend!r}")


async def stream(
    system: str,
    user: str,
    agent: str = "default",
    on_repair_attempt: Callable[[int], None] | None = None,
    model_override: str | None = None,
) -> AsyncIterator[str]:
    output = ""
    async for token in _raw_stream(system, user, agent, model_override):
        output += token

    valid_json = extract_valid_json(output)
    if valid_json is not None:
        yield valid_json
        return

    broken_output = output
    for attempt in range(1, MAX_REPAIR_ATTEMPTS + 1):
        if on_repair_attempt:
            on_repair_attempt(attempt)

        repair_prompt = f"{broken_output}\n\n{REPAIR_INSTRUCTION}"
        repaired_output = ""
        async for token in _raw_stream(
            REPAIR_SYSTEM,
            repair_prompt,
            agent,
            model_override,
        ):
            repaired_output += token

        valid_json = extract_valid_json(repaired_output)
        if valid_json is not None:
            yield valid_json
            return
        broken_output = repaired_output

    raise JsonRepairError(
        agent=agent,
        attempts=MAX_REPAIR_ATTEMPTS,
        last_output=broken_output,
    )
