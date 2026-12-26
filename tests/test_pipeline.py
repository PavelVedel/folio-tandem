from folio.compare import highlight_against, render_compare_html
from folio.glossary import extract_candidates, keep_original, looks_like_name, parse_qwen_decision, term_group_key
from folio.prompts import context_translate_prompt, default_translate_prompt, glossary_translate_prompt
from folio.validate import status_from_checks, validate_translation


def test_default_prompt_asks_for_russian_only():
    prompt = default_translate_prompt("Hello world", "Russian")
    assert "Translate the following text into Russian" in prompt
    assert "Hello world" in prompt
    assert "only output the translated result" in prompt


def test_glossary_prompt_lists_terms():
    prompt = glossary_translate_prompt(
        "The operating model matters.",
        "Russian",
        [("operating model", "операционная модель")],
        book_title="Rewired",
        overlap_text="The previous paragraph.",
    )
    assert "Book title: Rewired" in prompt
    assert "The previous paragraph." in prompt
    assert "operating model translates to операционная модель" in prompt
    assert "ONLY output the translated result" in prompt

    context_prompt = context_translate_prompt(
        "The operating model matters.",
        "Russian",
        book_title="Rewired",
        overlap_text="The previous paragraph.",
    )
    assert "Book title: Rewired" in context_prompt
    assert "The previous paragraph." in context_prompt
    assert "Reference the following translations" not in context_prompt


def test_extract_candidates_keeps_repeated_terms_and_places():
    segments = [
        {"id": "p0001_s000", "page": 1, "seq": 0, "kind": "header", "source_text": "Rewired"},
        {"id": "p0001_s001", "page": 1, "seq": 1, "kind": "paragraph", "source_text": "The operating model supports Tech & AI."},
        {"id": "p0002_s000", "page": 2, "seq": 0, "kind": "header", "source_text": "Rewired"},
        {"id": "p0002_s001", "page": 2, "seq": 1, "kind": "paragraph", "source_text": "A strong operating model needs Tech & AI leaders."},
        {"id": "p0003_s001", "page": 3, "seq": 1, "kind": "paragraph", "source_text": "API design is part of the operating model."},
    ]
    terms = extract_candidates(segments, min_frequency=2, max_terms=10, book_title="Sample Book")
    names = {item["term_en"] for item in terms}
    assert "operating model" in names
    assert "Rewired" not in names
    assert keep_original("API")
    operating = next(item for item in terms if item["term_en"] == "operating model")
    assert operating["looks_like_name"] is False
    assert operating["frequency"] >= 2
    assert operating["evidence"][0]["segment_id"] == "p0001_s001"
    assert operating["evidence"][0]["kind"] == "paragraph"
    assert "page 1" in operating["evidence"][0]["where"]
    assert operating["evidence"][0]["after"]


def test_bigrams_keep_only_adjacent_source_words():
    segments = [
        {"id": "p0001_s001", "page": 1, "seq": 1, "kind": "paragraph", "source_text": "Teams need to build the operating model."},
        {"id": "p0002_s001", "page": 2, "seq": 1, "kind": "paragraph", "source_text": "Leaders need to build a stronger operating model."},
    ]
    terms = extract_candidates(segments, min_frequency=2, max_terms=20, book_title="Sample Book")
    names = {item["term_en"] for item in terms}
    assert "operating model" in names
    assert "need build" not in names


def test_sentence_start_capital_is_not_treated_as_a_name():
    evidence = [
        {"snippet": "Companies need a new operating model."},
        {"snippet": "Companies also need talent."},
    ]
    assert not looks_like_name(evidence, "companies")
    named = [
        {"snippet": "Leaders at McKinsey described the change."},
        {"snippet": "The McKinsey team returned later."},
    ]
    assert looks_like_name(named, "mckinsey")


def test_singular_and_plural_share_one_group():
    assert term_group_key("data product") == term_group_key("data products")
    assert term_group_key("capability") == term_group_key("capabilities")
    assert keep_original("AI")


def test_parse_qwen_decision_reads_json_block():
    decision = parse_qwen_decision(
        'Here is the answer:\n{"is_term": true, "keep_original": true, "term_ru": "AI", "reason": "abbreviation"}'
    )
    assert decision["is_term"] is True
    assert decision["keep_original"] is True
    assert decision["term_ru"] == "AI"


def test_validation_flags_empty_and_instruction_leak():
    empty = validate_translation("Hello", "", finish_reason="stop")
    assert status_from_checks(empty) == "failed"

    leaked = validate_translation(
        "Hello there, this is a longer source sentence.",
        "Translate the following text into Russian: привет",
        finish_reason="stop",
    )
    assert status_from_checks(leaked) == "failed"

    good = validate_translation(
        "A business-led roadmap is the blueprint for success.",
        "Дорожная карта бизнеса — это план успеха.",
        finish_reason="stop",
    )
    assert status_from_checks(good) == "translated"


def test_compare_html_highlights_differences():
    html = render_compare_html(
        page=16,
        run_a={"name": "plain", "use_glossary": 0, "model_id": "hy-mt3-1.8b", "settings_json": "{}"},
        run_b={"name": "glossary", "use_glossary": 1, "model_id": "hy-mt3-1.8b", "settings_json": "{}"},
        rows=[
            {
                "id": "p0016_s003",
                "kind": "paragraph",
                "source": "The book is organized in six sections.",
                "a": "Книга состоит из шести разделов.",
                "a_status": "translated",
                "b": "Книга организована в шесть секций.",
                "b_status": "translated",
            }
        ],
    )
    assert "The book is organized in six sections." in html
    assert "plain" in html
    assert "glossary" in html
    assert "hy-mt3-1.8b" in html
    assert "Prompt file" in html
    assert "plain.txt" in html or "glossary.txt" in html
    assert "Translate the following text into {target_language}" in html
    assert "<mark>" in highlight_against(
        "Книга состоит из шести разделов.",
        "Книга организована в шесть секций.",
    )
