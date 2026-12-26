"""Load editable prompt templates from the prompts/ folder.

Hy-MT3 wants a user instruction and no system prompt.
Edit the .txt files if you want to try another wording.
"""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = ROOT / "prompts"
PROMPT_VERSION = "hy-mt3-v1"

PLAIN_PROMPT_FILE = PROMPTS_DIR / "plain.txt"
CONTEXT_PROMPT_FILE = PROMPTS_DIR / "context.txt"
CONTEXT_SECTIONS_PROMPT_FILE = PROMPTS_DIR / "context_sections.txt"
CONTEXT_CONTINUE_PROMPT_FILE = PROMPTS_DIR / "context_continue.txt"
CONTEXT_DELIMITERS_PROMPT_FILE = PROMPTS_DIR / "context_delimiters.txt"
CONTEXT_SUMMARY_PROMPT_FILE = PROMPTS_DIR / "context_summary.txt"
GLOSSARY_PROMPT_FILE = PROMPTS_DIR / "glossary.txt"
BACKGROUND_PROMPT_FILE = PROMPTS_DIR / "background.txt"
GLOSSARY_TERM_PROMPT_FILE = PROMPTS_DIR / "glossary_term.txt"
QWEN_GLOSSARY_PROMPT_FILE = PROMPTS_DIR / "qwen_glossary.txt"
COMBINE_PAGE_PROMPT_FILE = PROMPTS_DIR / "combine_page.txt"


def read_template(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() + "\n"


def default_translate_prompt(text: str, target_language: str) -> str:
    return read_template(PLAIN_PROMPT_FILE).format(
        target_language=target_language,
        source_text=text,
    )


def context_translate_prompt(
    text: str,
    target_language: str,
    *,
    book_title: str = "",
    overlap_text: str = "",
) -> str:
    return read_template(CONTEXT_PROMPT_FILE).format(
        book_title=book_title or "Unknown book",
        overlap_text=overlap_text or "(none)",
        target_language=target_language,
        source_text=text,
    )


def context_sections_translate_prompt(
    text: str,
    target_language: str,
    *,
    book_title: str = "",
    previous_original: str = "",
    previous_translation: str = "",
    next_original: str = "",
    template_path: Path | None = None,
) -> str:
    return read_template(template_path or CONTEXT_SECTIONS_PROMPT_FILE).format(
        book_title=book_title or "Unknown book",
        previous_original=previous_original or "(none)",
        previous_translation=previous_translation or "(none)",
        next_original=next_original or "(none)",
        target_language=target_language,
        source_text=text,
    )


def delimiter_translate_prompt(
    text: str,
    target_language: str,
    *,
    book_title: str = "",
    template_path: Path | None = None,
) -> str:
    return read_template(template_path or CONTEXT_DELIMITERS_PROMPT_FILE).format(
        book_title=book_title or "Unknown book",
        target_language=target_language,
        source_text=text,
    )


def context_summary_translate_prompt(
    text: str,
    target_language: str,
    *,
    book_title: str = "",
    previous_original: str = "",
    previous_translation: str = "",
    context_summary: str = "",
) -> str:
    return read_template(CONTEXT_SUMMARY_PROMPT_FILE).format(
        book_title=book_title or "Unknown book",
        context_summary=context_summary or "(none)",
        previous_original=previous_original or "(none)",
        previous_translation=previous_translation or "(none)",
        target_language=target_language,
        source_text=text,
    )


def glossary_translate_prompt(
    text: str,
    target_language: str,
    terms: list[tuple[str, str]],
    *,
    book_title: str = "",
    overlap_text: str = "",
) -> str:
    glossary_lines = "\n".join(
        f"{term_en} translates to {term_ru}" for term_en, term_ru in terms
    )
    return read_template(GLOSSARY_PROMPT_FILE).format(
        book_title=book_title or "Unknown book",
        overlap_text=overlap_text or "(none)",
        glossary_lines=glossary_lines or "(none)",
        target_language=target_language,
        source_text=text,
    )


def background_translate_prompt(prompt: str, background: str) -> str:
    return read_template(BACKGROUND_PROMPT_FILE).format(
        background=background,
        prompt=prompt,
    )


def glossary_term_prompt(
    term_en: str,
    target_language: str,
    *,
    book_title: str,
    contexts: str,
) -> str:
    return read_template(GLOSSARY_TERM_PROMPT_FILE).format(
        book_title=book_title,
        term_en=term_en,
        contexts=contexts,
        target_language=target_language,
    )


def qwen_glossary_prompt(
    *,
    book_title: str,
    term_en: str,
    frequency: int,
    contexts: str,
) -> str:
    return read_template(QWEN_GLOSSARY_PROMPT_FILE).format(
        book_title=book_title,
        term_en=term_en,
        frequency=frequency,
        contexts=contexts,
    )


def combine_page_prompt(*, book_title: str, page: int, segments_json: str) -> str:
    return read_template(COMBINE_PAGE_PROMPT_FILE).format(
        book_title=book_title,
        page=page,
        segments_json=segments_json,
    )


def prompt_file_for(
    *,
    use_glossary: bool,
    model_id: str = "",
    sectioned_overlap_prompt: bool = False,
) -> Path:
    if use_glossary:
        return GLOSSARY_PROMPT_FILE
    if "1.8b" in model_id.lower():
        return PLAIN_PROMPT_FILE
    return CONTEXT_SECTIONS_PROMPT_FILE
