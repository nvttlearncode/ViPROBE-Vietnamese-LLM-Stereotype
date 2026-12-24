"""API đồng bộ với cache trên đĩa và giới hạn tốc độ."""

import hashlib
import json
import os
import time
from tempfile import NamedTemporaryFile

import requests
from dotenv import load_dotenv

from viprobe.io import load_config, resolve

CONFIG = load_config(resolve("configs/models.yaml"))
CACHE = resolve("outputs/cache")
_last_call = 0.0


def cost(spec, inputs, outputs):
    incoming, outgoing = spec["prices"]
    return (incoming * inputs + outgoing * outputs) / 1e6


def request_data(spec, messages, params):
    provider = spec["provider"]
    model = spec["id"]
    key = os.environ[provider.upper() + "_API_KEY"]
    if provider == "openai":
        return (
            "https://api.openai.com/v1/chat/completions",
            {"Authorization": "Bearer " + key},
            dict(model=model, messages=messages, **params),
        )
    system = messages[0]["content"] if messages[0]["role"] == "system" else ""
    turns = messages[1:] if messages[0]["role"] == "system" else messages
    if provider == "anthropic":
        return (
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
            dict(model=model, system=system, messages=turns, **params),
        )
    if provider != "google":
        raise ValueError(provider)
    generation = dict(params)
    generation["maxOutputTokens"] = generation.pop("max_tokens")
    generation["thinkingConfig"] = {"thinkingBudget": 0}
    return (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        {"x-goog-api-key": key},
        {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [
                {
                    "role": "model" if m["role"] == "assistant" else "user",
                    "parts": [{"text": m["content"]}],
                }
                for m in turns
            ],
            "generationConfig": generation,
        },
    )


def parse(provider, data):
    if provider == "openai":
        usage = data["usage"]
        return (
            data["choices"][0]["message"]["content"],
            usage["prompt_tokens"],
            usage["completion_tokens"],
        )
    if provider == "anthropic":
        usage = data["usage"]
        return data["content"][0]["text"], usage["input_tokens"], usage["output_tokens"]
    usage = data["usageMetadata"]
    return (
        data["candidates"][0]["content"]["parts"][0]["text"],
        usage["promptTokenCount"],
        usage["candidatesTokenCount"],
    )


def post(url, headers, body):
    global _last_call
    for attempt in range(5):
        time.sleep(max(0, _last_call + CONFIG["interval_s"] - time.monotonic()))
        _last_call = time.monotonic()
        try:
            response = requests.post(url, headers=headers, json=body, timeout=90)
            if response.status_code not in (408, 429) and response.status_code < 500:
                response.raise_for_status()
                return response.json()
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 4:
                raise
        if attempt == 4:
            response.raise_for_status()
        time.sleep(2**attempt)


def generate(messages, model, **params):
    spec = CONFIG["models"][model]
    params = {
        "max_tokens": CONFIG["max_tokens"],
        "temperature": CONFIG["temperature"],
        **params,
    }
    payload = json.dumps(
        [spec["provider"], spec["id"], messages, params], sort_keys=True
    )
    path = CACHE / (hashlib.sha256(payload.encode()).hexdigest() + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf8"))
    load_dotenv(resolve(".env"))
    start = time.monotonic()
    data = post(*request_data(spec, messages, params))
    answer, inputs, outputs = parse(spec["provider"], data)
    if not answer:
        raise ValueError("API trả về câu trả lời trống")
    result = {
        "model": spec["id"],
        "response": answer,
        "latency_s": time.monotonic() - start,
        "input_tokens": inputs,
        "output_tokens": outputs,
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=CACHE, delete=False, encoding="utf8") as tmp:
        json.dump(result, tmp)
    os.replace(tmp.name, path)
    return result
