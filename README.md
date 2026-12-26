# folio-tandem

A local learning pipeline for translating a book. It can read a PDF into SQLite, build a glossary, translate pages, compare runs, and rebuild a translated PDF.

The program stores order, pages, source text, terms, and translations. Glossary quality and translation quality are reviewed after the automatic run.

## What it can do

1. Read a PDF from `input/` and write segments to SQLite.
2. Build a glossary: term, frequency, places in the book, automatic translation.
3. Combine split PDF segments, then translate pages from `config.toml` with or without a glossary.
4. Check model replies with simple rules.
5. Show one page: original, translation A, translation B, and differences.
6. Rebuild a translated PDF from the original layout.

The source PDF is left unchanged.

## Setup

You need Python 3.11 and LM Studio with a local server at `http://127.0.0.1:1234`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Model and runtime settings live in [`config.toml`](config.toml). The current translation model is `hy-mt3-7b`, pages 1–626, with overlap and the sectioned prompt.

## Launch

Start the LM Studio server, put a PDF in `input/`, and run the bat file you need.

CLI menu steps:

1. Read the PDF into SQLite
2. Build the glossary
3. Translate pages
4. Compare translations of one page

## Bat files

All bat files are in the project root. Before launch you need LM Studio at `http://127.0.0.1:1234` and the `.venv` virtual environment.

- `book.bat` — full path from PDF to PDF. If the book is not in the database yet, it reads the source into SQLite. Then it joins split segments with the combiner, translates pages 1–626 without a glossary, builds a Russian PDF in `data/`, and opens it. If the run stops, the next launch resumes the combiner and translation from the last saved point.
- `translate.bat` — translation only for pages 1–626. It first asks whether to use the glossary. Answer `N` to enable the combiner. The result is saved to SQLite. This bat does not build a PDF.
- `glossary.bat` — builds the glossary for the pages in `config.toml` and saves the terms to the database.
- `compare.bat` — opens an HTML comparison of one page: original, two translation runs, differences, prompt, and timing.
- `compare_combine.bat` — compares translation of pages 292–293 without combining and with combining. It builds two PDFs and opens them.
- `context.bat` — runs the short context-summary bench with Qwen and saves an HTML report.

Without the menu:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m folio.cli --step glossary
.\.venv\Scripts\python.exe -m folio.cli --step translate
.\.venv\Scripts\python.exe -m folio.cli --step translate --glossary
.\.venv\Scripts\python.exe -m folio.cli --step book --page-from 1 --page-to 626
.\.venv\Scripts\python.exe -m folio.cli --step compare --page 16 --run-a 1 --run-b 2
```

Before translation the program checks the server, loads the model if needed, and sends a test request.

## How translation works

Hy-MT3 is a dedicated translation model. It needs an empty system prompt and the official instruction:

```text
Translate the following text into Russian. Note that you should only output the translated result without any additional explanation:
```

The accepted 7B prompt is `prompts/context_sections.txt`. It adds `[Book title]`, `[Previous original text]`, `[Previous translated text]`, and `[Text to translate]`.

If the glossary is enabled, lines such as `operating model translates to ...` are added above the source text.

When `combine_before_translate` is true and the glossary is off, Qwen first groups neighboring segments on each page. Hy-MT then translates the groups.

## Validation

After each reply the code checks that:

- the translation is not empty
- the model finished the reply instead of cutting it off
- the text does not contain a piece of the instruction
- the length does not look random
- if the glossary is on, the chosen term is visible in the translation

This is a coarse failure filter. Visual quality is reviewed on the compare step.

## How PDF reading works

A PDF stores glyphs with positions, fonts, and sizes. `src/folio/ingest.py` joins a block into text and assigns IDs such as `p0042_s003`.

Database tables:

- `books`, `segments` — source text
- `glossary_runs`, `glossary`, `glossary_candidates` — terms and where they appear
- `combine_runs`, `segment_groups` — combiner groups
- `runs`, `translations`, `qa_results` — translation runs and checks

## Tests

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest
```

Tests do not call LM Studio.

## Limits

- Only `paragraph` and `heading` segments are translated.
- Automatic glossary extraction is noisy and can keep ordinary words.
- Glossary checks in Russian text handle inflection poorly.
- Tables, diagrams, and columns can still break because ingest stores PDF blocks as they appear in the file.
- Original book fonts do not contain Cyrillic, so export uses Georgia fallbacks.

Books, databases, translations, and HTML comparisons stay local and should not go into Git.
