"""LM Studio client: find the server, load the model, send a test request."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from folio.config import AppConfig
from folio.prompts import default_translate_prompt


@dataclass(frozen=True)
class ChatResult:
    text: str
    finish_reason: str
    latency_ms: int
    prompt_tokens: int | None
    completion_tokens: int | None
    raw: dict


class LmStudioError(RuntimeError):
    pass


def _request(
    config: AppConfig,
    method: str,
    path: str,
    payload: dict | None = None,
) -> dict:
    url = f"{config.base_url}{path}"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(request, timeout=config.timeout_sec) as response:
                body = response.read().decode("utf-8")
            return json.loads(body) if body else {}
        except urllib.error.URLError as exc:
            last_error = exc
            if attempt == 3:
                break
            import time
            time.sleep(1.5 * attempt)
    raise LmStudioError(
        f"LM Studio request failed at {config.base_url}{path}: {last_error}"
    ) from last_error


def list_native_models(config: AppConfig) -> list[dict]:
    payload = _request(config, "GET", "/api/v1/models")
    return list(payload.get("models") or [])


def resolve_model_key(config: AppConfig, models: list[dict]) -> str:
    wanted = config.model_id.lower()
    keys = [str(model.get("key") or model.get("id") or "") for model in models]
    for key in keys:
        if key.lower() == wanted:
            return key
    for key in keys:
        if key.lower().endswith(wanted) or wanted.endswith(key.lower()):
            return key
    raise LmStudioError(
        f"Model {config.model_id!r} was not found in LM Studio. Available: {keys}"
    )


def model_is_loaded(model: dict) -> bool:
    instances = model.get("loaded_instances") or []
    return bool(instances) or model.get("state") == "loaded"


def unload_loaded_llms(config: AppConfig, keep_key: str | None = None) -> None:
    for model in list_native_models(config):
        if model.get("type") not in {None, "llm"}:
            continue
        key = str(model.get("key") or model.get("id") or "")
        if keep_key and key == keep_key:
            continue
        for instance in model.get("loaded_instances") or []:
            instance_id = instance.get("id")
            if instance_id:
                _request(config, "POST", "/api/v1/models/unload", {"instance_id": instance_id})


def loaded_context_length(model: dict) -> int | None:
    for instance in model.get("loaded_instances") or []:
        cfg = instance.get("config") or instance.get("load_config") or {}
        if cfg.get("context_length") is not None:
            return int(cfg["context_length"])
    return None


def ensure_named_model(
    config: AppConfig,
    model_id: str,
    *,
    context_length: int | None = None,
) -> str:
    models = list_native_models(config)
    wanted = model_id.lower()
    keys = [str(model.get("key") or model.get("id") or "") for model in models]
    key = next((item for item in keys if item.lower() == wanted), None)
    if key is None:
        key = next(
            (
                item
                for item in keys
                if item.lower().endswith(wanted) or wanted.endswith(item.lower())
            ),
            None,
        )
    if key is None:
        raise LmStudioError(f"Model {model_id!r} was not found in LM Studio. Available: {keys}")
    current = next(model for model in models if (model.get("key") or model.get("id")) == key)
    wanted_context = context_length or config.context_length
    if model_is_loaded(current) and loaded_context_length(current) in {None, wanted_context}:
        return key
    unload_loaded_llms(config)
    _request(config, "POST", "/api/v1/models/load", load_payload(config, key, context_length=wanted_context))
    return key


def load_payload(config: AppConfig, key: str, *, context_length: int | None = None) -> dict:
    return {
        "model": key,
        "context_length": context_length or config.context_length,
        "flash_attention": config.flash_attention,
        "eval_batch_size": config.eval_batch_size,
        "offload_kv_cache_to_gpu": True,
        "echo_load_config": True,
    }


def ensure_model_loaded(config: AppConfig) -> str:
    models = list_native_models(config)
    key = resolve_model_key(config, models)
    current = next(model for model in models if (model.get("key") or model.get("id")) == key)
    if model_is_loaded(current):
        return key

    unload_loaded_llms(config, keep_key=key)
    _request(config, "POST", "/api/v1/models/load", load_payload(config, key))
    return key


def qwen_thinking_model(model_key: str) -> bool:
    return "qwen3" in model_key.lower()


def chat(
    config: AppConfig,
    user_prompt: str,
    model_key: str | None = None,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    system_prompt: str | None = None,
) -> ChatResult:
    import time

    key = model_key or ensure_model_loaded(config)
    prompt = user_prompt
    if qwen_thinking_model(key) and "/no_think" not in prompt:
        prompt = prompt.rstrip() + "\n/no_think"
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": key,
        "messages": messages,
        "temperature": config.temperature if temperature is None else temperature,
        "top_p": config.top_p,
        "top_k": config.top_k,
        "repeat_penalty": config.repeat_penalty,
        "max_tokens": config.max_tokens if max_tokens is None else max_tokens,
    }
    if qwen_thinking_model(key):
        payload["enable_thinking"] = False
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    started = time.perf_counter()
    raw = _request(config, "POST", "/v1/chat/completions", payload)
    latency_ms = int((time.perf_counter() - started) * 1000)
    try:
        choice = raw["choices"][0]
        text = (choice["message"]["content"] or "").strip()
        finish_reason = choice.get("finish_reason") or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise LmStudioError(f"Unexpected LM Studio response: {raw}") from exc
    usage = raw.get("usage") or {}
    return ChatResult(
        text=text,
        finish_reason=finish_reason,
        latency_ms=latency_ms,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        raw=raw,
    )


def ping_and_test(config: AppConfig) -> tuple[str, ChatResult]:
    """Load the model if needed and translate one short sentence."""
    key = ensure_model_loaded(config)
    prompt = default_translate_prompt(
        "A business-led roadmap is the blueprint for a successful transformation.",
        config.target_language,
    )
    result = chat(config, prompt, model_key=key)
    if not result.text:
        raise LmStudioError("Test translation returned empty text.")
    return key, result
