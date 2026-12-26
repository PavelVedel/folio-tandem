"""Load config.toml from the project root."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.toml"


@dataclass(frozen=True)
class AppConfig:
    base_url: str
    timeout_sec: int
    model_id: str
    context_length: int
    combiner_context_length: int
    flash_attention: bool
    eval_batch_size: int
    temperature: float
    top_p: float
    top_k: int
    repeat_penalty: float
    max_tokens: int
    source_language: str
    target_language: str
    page_from: int
    page_to: int
    batch_size: int
    context_overlap: int
    overlap_with_translation: bool
    sectioned_overlap_prompt: bool
    prompt_file: str
    delimiter_window: int
    layout: str
    combine_before_translate: bool
    rewrite_combine: bool
    glossary_page_from: int
    glossary_page_to: int
    glossary_min_frequency: int
    glossary_max_terms: int
    glossary_neighbor_segments: int
    glossary_review_model: str
    glossary_review_temperature: float
    glossary_review_max_tokens: int


def load_config(path: Path = CONFIG_PATH) -> AppConfig:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    server = raw["server"]
    model = raw["model"]
    combiner = raw.get("combiner") or {}
    inference = raw["inference"]
    translation = raw["translation"]
    glossary = raw["glossary"]
    return AppConfig(
        base_url=server["base_url"].rstrip("/"),
        timeout_sec=int(server["timeout_sec"]),
        model_id=model["id"],
        context_length=int(model["context_length"]),
        combiner_context_length=int(combiner.get("context_length") or 8192),
        flash_attention=bool(model["flash_attention"]),
        eval_batch_size=int(model.get("eval_batch_size", 512)),
        temperature=float(inference["temperature"]),
        top_p=float(inference["top_p"]),
        top_k=int(inference["top_k"]),
        repeat_penalty=float(inference["repeat_penalty"]),
        max_tokens=int(inference["max_tokens"]),
        source_language=translation["source_language"],
        target_language=translation["target_language"],
        page_from=int(translation["page_from"]),
        page_to=int(translation["page_to"]),
        batch_size=int(translation["batch_size"]),
        context_overlap=int(translation["context_overlap"]),
        overlap_with_translation=bool(translation.get("overlap_with_translation", False)),
        sectioned_overlap_prompt=bool(translation.get("sectioned_overlap_prompt", False)),
        prompt_file=str(translation.get("prompt_file") or "prompts/context_sections.txt"),
        delimiter_window=int(translation.get("delimiter_window") or 0),
        layout=str(translation.get("layout") or "hybrid"),
        combine_before_translate=bool(translation.get("combine_before_translate", True)),
        rewrite_combine=bool(translation.get("rewrite_combine", False)),
        glossary_page_from=int(glossary["page_from"]),
        glossary_page_to=int(glossary["page_to"]),
        glossary_min_frequency=int(glossary["min_frequency"]),
        glossary_max_terms=int(glossary["max_terms"]),
        glossary_neighbor_segments=int(glossary["neighbor_segments"]),
        glossary_review_model=glossary["review_model"],
        glossary_review_temperature=float(glossary["review_temperature"]),
        glossary_review_max_tokens=int(glossary["review_max_tokens"]),
    )
