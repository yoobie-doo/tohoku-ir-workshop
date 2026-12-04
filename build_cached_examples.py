#!/usr/bin/env python3
"""Save real Gemini output for the three example questions (organizer prep, run once).

    OPENROUTER_API_KEY=sk-or-... python build_cached_examples.py

Participants whose key fails see this saved output in Steps 4 and 6, labelled
"⚠ example, not live". The script runs the notebook's own pipeline (workshop_ir.py) for every
example question in English and Japanese, so the cached gists and judgments cover exactly the
cards those participants will see. About 15 short calls: a few cents on the workshop key.

Writes data/cached_examples.json. Rerun it whenever the corpus, the embeddings or MODEL change.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

import workshop_ir as w

ROOT = Path(__file__).resolve().parent


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def main() -> None:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        sys.exit("Set OPENROUTER_API_KEY first.")
    w.setup("en", str(ROOT / "data"))
    w.S.T = {k: k for k in w.S.T}  # print keys, not participant messages
    if not w.check_key(key):
        sys.exit("The key test failed (see above).")
    w.start_model_loading()
    w.S.model_thread.join()
    if w.S.model is None:
        sys.exit(f"Embedding model failed: {w.S.model_error}")

    out = {"model": w.MODEL, "created": dt.date.today().isoformat(),
           "note": "Real Gemini output for the example questions; shown when a participant's key fails.",
           "translations": {}, "gists": {}, "judgments": {}}
    all_cards: set[str] = set()
    for qid, forms in w.EXAMPLE_QUERIES.items():
        print(f"\n== {qid}: {forms['en']}")
        terms = w.llm_translate(forms["en"])
        out["translations"][qid] = terms
        print("   terms:", json.dumps(terms, ensure_ascii=False))
        bm25 = w.multi_query_search({k: v for k, v in terms.items() if k in ("lzh", "ar", "fa")}, k=10)
        cards: list[str] = []
        for lang in ("en", "ja"):
            w.S.bm25_llm = bm25
            w.S.emb_results = w.vector_search(w.embed_query(forms[lang]), k=10)
            w._build_cards()
            cards += [c for c in w.S.cards if c not in cards]
        print(f"   {len(cards)} distinct cards")
        judg = {}
        for part in chunks(cards, 10):
            judg.update(w.llm_judge(forms["en"], part))
        out["judgments"][qid] = judg
        all_cards |= set(cards)

    todo = sorted(all_cards)
    print(f"\n== gists for {len(todo)} passages")
    for part in chunks(todo, 10):
        out["gists"].update({k: {"en": v.get("en", ""), "ja": v.get("ja", "")}
                             for k, v in w.llm_gists(part).items()})
    missing = [p for p in todo if p not in out["gists"]]
    if missing:
        print(f"   ⚠ no gist returned for {len(missing)} passages: {missing[:5]}…")

    path = ROOT / "data" / "cached_examples.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwrote {path} ({len(out['gists'])} gists, "
          f"{sum(len(j) for j in out['judgments'].values())} judgments)")


if __name__ == "__main__":
    main()
