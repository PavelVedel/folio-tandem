"""Cheap automatic checks for one translated segment.

These checks do not prove quality. They catch empty answers, cut-off replies,
copied instructions, and suspicious length changes so a human can inspect them.
"""

from __future__ import annotations


INSTRUCTION_MARKERS = (
    "translate the following",
    "only output the translated",
    "without any additional explanation",
    "reference the following translations",
)


def length_ratio(source: str, translated: str) -> float:
    if not source:
        return 0.0
    return len(translated) / max(len(source), 1)


def validate_translation(
    source: str,
    translated: str,
    *,
    finish_reason: str,
    glossary_pairs: list[tuple[str, str]] | None = None,
) -> list[dict]:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append(
            {
                "check_name": name,
                "result": "pass" if ok else "fail",
                "detail": detail,
            }
        )

    add("non_empty", bool(translated.strip()), "translation is empty" if not translated.strip() else "ok")
    add(
        "finish_reason",
        finish_reason in {"stop", "eos", ""},
        f"finish_reason={finish_reason or 'missing'}",
    )

    lowered = translated.lower()
    leaked = [marker for marker in INSTRUCTION_MARKERS if marker in lowered]
    add("no_instruction_leak", not leaked, ", ".join(leaked) if leaked else "ok")

    ratio = length_ratio(source, translated)
    # Short labels can change length a lot; long paragraphs should stay in a wide band.
    if len(source) >= 40:
        add("length_ratio", 0.35 <= ratio <= 2.8, f"ratio={ratio:.2f}")
    else:
        add("length_ratio", True, f"ratio={ratio:.2f} (short source)")

    if glossary_pairs:
        missing = []
        translated_lower = translated.lower()
        for term_en, term_ru in glossary_pairs:
            if term_ru and term_ru.lower() not in translated_lower:
                missing.append(f"{term_en} -> {term_ru}")
        add(
            "glossary_terms",
            not missing,
            "; ".join(missing) if missing else "ok",
        )

    return checks


def status_from_checks(checks: list[dict]) -> str:
    failed = {item["check_name"] for item in checks if item["result"] == "fail"}
    hard = {"non_empty", "finish_reason", "no_instruction_leak"}
    if failed & hard:
        return "failed"
    if failed:
        return "needs_review"
    return "translated"
