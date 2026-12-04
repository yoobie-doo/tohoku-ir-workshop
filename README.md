# Finding passages you cannot (yet) read

A 45-minute Google Colab exercise in cross-lingual information retrieval, for a workshop session that leads into machine translation. Participants search Classical Chinese, Arabic and Persian texts with English or Japanese questions, then save a provenance-tagged **reading basket** (`reading_basket.json`) for the MT session.

| Open in Colab | |
|---|---|
| English | `IR_exercise_EN.ipynb` |
| 日本語 | `IR_exercise_JA.ipynb` |

## Files

| File | What it is |
|---|---|
| `IR_exercise_EN.ipynb`, `IR_exercise_JA.ipynb` | Participant notebooks. **Generated, do not edit by hand.** |
| `workshop_ir.py` | The engine both notebooks import: tokenization, BM25, embeddings, the OpenRouter calls, Rocchio, the basket |
| `notebook_source/` | The single source: `cells.py` (cell layout and code), `strings.py` (every EN and JA text), `config.json` (GitHub repo) |
| `build_notebooks.py` | Writes both notebooks and `data/ui_strings.json` from `notebook_source/` |
| `build_corpus.py` | Fetches the four texts from Wikisource, segments them, and computes embeddings |
| `build_cached_examples.py` | Saves real Gemini output for the example questions (the fallback when a key fails) |
| `data/` | Corpus, embeddings, character-variant map, UI strings, cached examples, `SOURCES.md` |
| `FACILITATOR.md` | Expected output per step, golden passages, common problems |
| `design.md` | The design this was built from |

## Rebuilding

```bash
pip install -r requirements-build.txt
python build_corpus.py --pinned        # rebuild data/ exactly from data/revisions.json
python build_notebooks.py --check      # regenerate both notebooks after editing notebook_source/
OPENROUTER_API_KEY=sk-or-… python build_cached_examples.py
```

To change any text, edit `notebook_source/strings.py` and rebuild. The Japanese is written as Japanese rather than translated line by line, so edit both languages.

## Licence

The texts are in the public domain. The Wikisource transcriptions and the derived data are CC BY-SA 4.0. Details and page revisions are in `data/SOURCES.md`.
