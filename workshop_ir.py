"""Engine for the cross-lingual IR exercise ("Finding passages you cannot (yet) read").

Both participant notebooks (EN and JA) import this one module, so the logic is identical
in both. The notebooks only call the `step*` functions. Every human-readable runtime
message comes from data/ui_strings.json, which build_notebooks.py writes from the single
string table in notebook_source/strings.py.

Participants never need to read this file. The "Look under the hood" cells print parts of
it with `show_source(...)`.
"""
from __future__ import annotations

import csv
import html
import inspect
import json
import math
import os
import random
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

# --------------------------------------------------------------------------- settings
MODEL = "google/gemini-3.8-flash"  # the workshop keys only work with Gemini models
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
EMBED_MODEL = "intfloat/multilingual-e5-small"
WORKS = ["analects", "dhammapada", "kalila", "gulistan"]
WORK_LANG = {"analects": "lzh", "dhammapada": "lzh", "kalila": "ar", "gulistan": "fa"}

# The three example questions. Both notebooks offer both language versions.
EXAMPLE_QUERIES = {
    "friend": {"en": "What makes a true friend?", "ja": "本当の友とは何か"},
    "lie": {"en": "Is a lie ever better than the truth?", "ja": "嘘が真実より良いことはあるか"},
    "people": {"en": "Should the common people be told why?", "ja": "民に理由を知らせるべきか"},
}

# Golden passages (design §3), used by the facilitator checks and FACILITATOR.md.
GOLDEN = ["analects-08-09", "analects-16-04", "analects-13-18", "gulistan-1-01",
          "kalila-07-001", "kalila-05-001"]


class _State:
    """Everything the steps share. Lives for one Colab session."""

    def __init__(self):
        self.lang = "en"
        self.T: dict[str, str] = {}
        self.data_dir = Path("data")
        self.corpus: list[dict] = []
        self.by_id: dict[str, dict] = {}
        self.emb = None
        self.char_map: dict[str, str] = {}
        self.cache: dict = {}
        self.key: str | None = None
        self.key_ok = False
        self.model = None
        self.model_error: str | None = None
        self.model_thread: threading.Thread | None = None
        self.bm25_cache: dict = {}
        # exercise state
        self.query: str | None = None
        self.guess: str | None = None
        self.step3_settings = dict(bigrams=False, normalize_arabic=False, unify_variants=False)
        self.translated: dict | None = None
        self.translated_used: dict | None = None
        self.translated_live = False
        self.bm25_llm: list[tuple[str, float]] = []
        self.emb_results: list[tuple[str, float]] = []
        self.qvec = None
        self.cards: list[str] = []
        self.card_source: dict[str, set] = {}
        self.gists: dict[str, dict] = {}
        self.my_rel: set[str] | None = None
        self.llm_judg: dict[str, dict] = {}
        self.fb_vec = None
        self.fb_rel: set[str] = set()
        self.fb_nonrel: set[str] = set()
        self.fb_list: list[tuple[str, float]] = []
        self.fb_round = 0
        self.candidates: list[tuple[str, str, int]] = []


S = _State()


# --------------------------------------------------------------------------- strings
def t(key: str, **kw) -> str:
    s = S.T.get(key)
    if s is None:
        s = f"[{key}]"
    return s.format(**kw) if kw else s


def _show(html_text: str) -> None:
    try:
        from IPython.display import HTML, display
        display(HTML(html_text))
    except ImportError:  # plain Python (tests, build scripts)
        print(re.sub(r"<[^>]+>", "", html_text))


def say(key: str, kind: str = "info", **kw) -> None:
    colors = {"info": "#1f4e79", "ok": "#1e7b34", "warn": "#9a6700", "err": "#b3261e"}
    _show(f'<div style="color:{colors[kind]};margin:4px 0">{t(key, **kw)}</div>')


def esc(s) -> str:
    return html.escape(str(s))


def show_source(*objs) -> None:
    """Print the real code of some functions (for the "Look under the hood" cells)."""
    for o in objs:
        print(inspect.getsource(o))


# --------------------------------------------------------------------------- setup
def setup(lang: str, data_dir: str = "data") -> None:
    S.lang = lang
    S.data_dir = Path(data_dir)
    strings = json.loads((S.data_dir / "ui_strings.json").read_text(encoding="utf-8"))
    S.T = strings[lang]
    with open(S.data_dir / "corpus.jsonl", encoding="utf-8") as f:
        S.corpus = [json.loads(line) for line in f]
    S.by_id = {p["id"]: p for p in S.corpus}
    S.char_map = json.loads((S.data_dir / "char_map.json").read_text(encoding="utf-8"))
    cache_file = S.data_dir / "cached_examples.json"
    S.cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    import numpy as np
    meta = json.loads((S.data_dir / "embeddings_meta.json").read_text(encoding="utf-8"))
    emb = np.load(S.data_dir / "embeddings.npy").astype("float32")
    assert meta["ids"] == [p["id"] for p in S.corpus], "embeddings do not match corpus.jsonl"
    S.emb = emb


def start_model_loading() -> None:
    """Load the embedding model in the background; it is first needed in Step 5."""
    if S.model is not None or (S.model_thread and S.model_thread.is_alive()):
        return

    def load():
        try:
            from sentence_transformers import SentenceTransformer
            S.model = SentenceTransformer(EMBED_MODEL, device="cpu")
        except Exception as e:  # noqa: BLE001 - shown to the participant
            S.model_error = f"{type(e).__name__}: {e}"

    S.model_thread = threading.Thread(target=load, daemon=True)
    S.model_thread.start()


def _wait_for_model() -> bool:
    if S.model is None and S.model_thread is None:
        start_model_loading()
    if S.model is None and S.model_thread and S.model_thread.is_alive():
        say("rt.model_wait")
        S.model_thread.join()
    if S.model is None:
        say("rt.model_failed", "err", error=S.model_error or "?")
        return False
    return True


# --------------------------------------------------------------------------- API key + LLM
class LLMError(Exception):
    def __init__(self, key: str, detail: str = ""):
        super().__init__(key)
        self.key, self.detail = key, detail


def _post(payload: dict, timeout: int = 90) -> dict:
    req = urllib.request.Request(
        OPENROUTER_URL, data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {S.key}", "Content-Type": "application/json",
                 "X-Title": "Multilingual IR workshop"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:400]
        code = {400: "rt.err_400", 401: "rt.err_401", 402: "rt.err_402", 403: "rt.err_403",
                404: "rt.err_404", 408: "rt.err_timeout", 429: "rt.err_429"}.get(e.code, "rt.err_other")
        raise LLMError(code, f"HTTP {e.code}: {body}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise LLMError("rt.err_network", str(e)) from None


def check_key(key: str | None) -> bool:
    key = (key or "").strip()
    S.key, S.key_ok = None, False
    if not key:
        say("rt.key_empty", "warn")
        return False
    if key.startswith("AIza"):
        say("rt.key_google", "err")
        return False
    if not key.startswith("sk-or-"):
        say("rt.key_prefix", "err")
        return False
    S.key = key
    try:
        body = _post({"model": MODEL, "max_tokens": 20, "temperature": 0,
                      "messages": [{"role": "user", "content": "Reply with exactly: OK"}]}, timeout=45)
        S.key_ok = True
        say("rt.key_ok", "ok", model=body.get("model", MODEL))
        return True
    except LLMError as e:
        say(e.key, "err", model=MODEL)
        _show(f'<div style="color:#888;font-size:85%">{esc(e.detail)}</div>')
        say("rt.key_fallback", "warn")
        return False


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0) if m else text)


def llm_json(system: str, user: str, max_tokens: int = 3000) -> dict:
    """One chat call that must return a JSON object. Retries once, then raises LLMError."""
    payload = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens,
               "response_format": {"type": "json_object"},
               "reasoning": {"effort": "low"},
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    last = None
    for _ in range(2):
        try:
            body = _post(payload)
            return _parse_json(body["choices"][0]["message"]["content"] or "")
        except (ValueError, KeyError, IndexError) as e:
            last = LLMError("rt.err_json", str(e))
        except LLMError as e:
            if e.key in ("rt.err_401", "rt.err_402", "rt.err_403", "rt.err_404"):
                raise
            last = e
        time.sleep(2)
    raise last  # type: ignore[misc]


def live() -> bool:
    return bool(S.key and S.key_ok)


# Prompts. Kept here so the "under the hood" cells can show them.
PROMPT_TRANSLATE = """You help scholars search a small corpus of pre-modern texts:
- the Analects (論語), Classical Chinese, traditional characters
- the Faju jing (法句經, Chinese Dharmapada), Buddhist Classical Chinese, simplified characters on this site
- Kalīla wa-Dimna (كليلة ودمنة), Classical Arabic
- Saʿdī's Gulistān (گلستان), Classical Persian

Rewrite the user's question as keyword search terms for each language: words and short phrases
that would literally appear in these texts (not modern usage). Give 3-6 terms per language,
including synonyms. Return only JSON:
{"lzh": ["..."], "ar": ["..."], "fa": ["..."], "note": "one short sentence on your choices"}"""

PROMPT_GIST = """For each passage, write a one-sentence gist (at most 25 words) in English and in
Japanese. This is a gist to help someone decide whether to read the passage, not a translation.
Each passage is numbered [1], [2], …; give that number as "n".
Return only JSON: {"gists": [{"n": 1, "en": "...", "ja": "..."}]}"""

PROMPT_JUDGE = """You judge search results. For each passage, decide whether it is relevant to the
question (it addresses the question's topic, even indirectly). Give a one-line reason in English
and in Japanese. Each passage is numbered [1], [2], …; give that number as "n". Return only JSON:
{"judgments": [{"n": 1, "relevant": true, "reason_en": "...", "reason_ja": "..."}]}"""


def _passages_block(ids: list[str]) -> str:
    # Numbered, not labelled with passage IDs: a model copying IDs can swap similar ones
    # (faju-02-07 came back as analects-02-07), which would attach a gist to the wrong card.
    return "\n\n".join(f"[{n}] ({S.by_id[i]['source_title']})\n{S.by_id[i]['text']}"
                       for n, i in enumerate(ids, 1))


def _by_number(items: list, ids: list[str]) -> dict[str, dict]:
    """Map the model's answers back to the passages asked about, by their number."""
    out = {}
    for item in items if isinstance(items, list) else []:
        try:
            n = int(str(item.get("n", "")).strip("[] "))
        except (ValueError, AttributeError):
            continue
        if 1 <= n <= len(ids) and ids[n - 1] not in out:
            out[ids[n - 1]] = {**item, "id": ids[n - 1]}
    return out


def llm_translate(query: str) -> dict:
    return llm_json(PROMPT_TRANSLATE, f"Question: {query}", max_tokens=1500)


def llm_gists(ids: list[str]) -> dict[str, dict]:
    out = llm_json(PROMPT_GIST, _passages_block(ids), max_tokens=4000)
    return _by_number(out.get("gists", []), ids)


def llm_judge(query: str, ids: list[str]) -> dict[str, dict]:
    out = llm_json(PROMPT_JUDGE, f"Question: {query}\n\nPassages:\n\n{_passages_block(ids)}", max_tokens=4000)
    return _by_number(out.get("judgments", []), ids)


def query_id(query: str | None) -> str | None:
    for qid, forms in EXAMPLE_QUERIES.items():
        if query and query.strip() in forms.values():
            return qid
    return None


# --------------------------------------------------------------------------- text processing
CJK = r"぀-ヿ㐀-䶿一-鿿豈-﫿"
CJK_RUN = re.compile(f"[{CJK}]+")
ARABIC_DIACRITICS = re.compile(r"[ً-ٰٟۖ-ۭ]")
ARABIC_TO_PERSIAN = str.maketrans({"ك": "ک", "ي": "ی", "ى": "ی"})


def strip_punct(tok: str) -> str:
    i, j = 0, len(tok)
    while i < j and unicodedata.category(tok[i])[0] in "PS":
        i += 1
    while j > i and unicodedata.category(tok[j - 1])[0] in "PS":
        j -= 1
    return tok[i:j]


def normalize(text: str, normalize_arabic: bool, unify_variants: bool) -> str:
    if normalize_arabic:
        text = text.translate(ARABIC_TO_PERSIAN)
        text = ARABIC_DIACRITICS.sub("", text)
        text = text.replace("ـ", "").replace("‌", "")  # tatweel, ZWNJ
    if unify_variants:
        text = "".join(S.char_map.get(c, c) for c in text)
    return text


def tokenize(text: str, bigrams: bool = False, normalize_arabic: bool = False,
             unify_variants: bool = False) -> list[str]:
    """Whitespace tokenizer, optionally with CJK character unigrams + bigrams."""
    text = normalize(text, normalize_arabic, unify_variants).lower()
    toks: list[str] = []
    for raw in text.split():
        if not bigrams:
            tok = strip_punct(raw)
            if tok:
                toks.append(tok)
            continue
        # split into CJK runs (-> characters and character pairs) and the rest
        pos = 0
        for m in CJK_RUN.finditer(raw):
            rest = strip_punct(raw[pos:m.start()])
            if rest:
                toks.extend(x for x in (strip_punct(r) for r in re.split(r"[^\w‌]+", rest)) if x)
            run = m.group(0)
            toks.extend(run)
            toks.extend(run[k:k + 2] for k in range(len(run) - 1))
            pos = m.end()
        rest = raw[pos:]
        if rest:
            toks.extend(x for x in (strip_punct(r) for r in re.split(r"[^\w‌]+", rest)) if x)
    return toks


# --------------------------------------------------------------------------- BM25
class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / max(len(docs), 1)
        df = Counter(term for d in self.tf for term in d)
        n = len(docs)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, d in enumerate(self.tf):
            for term in d:
                self.postings[term].append(i)

    def score(self, q: list[str]) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(q):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i in self.postings[term]:
                f = self.tf[i][term]
                norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
                scores[i] += idf * f * (self.k1 + 1) / (f + norm)
        return scores


def bm25_index(bigrams: bool, normalize_arabic: bool, unify_variants: bool) -> BM25:
    key = (bigrams, normalize_arabic, unify_variants)
    if key not in S.bm25_cache:
        S.bm25_cache[key] = BM25([tokenize(p["text"], *key) for p in S.corpus])
    return S.bm25_cache[key]


def bm25_search(query: str, k: int = 10, bigrams=False, normalize_arabic=False, unify_variants=False):
    """Returns (top-k [(id, score)], number of passages with any match, query tokens)."""
    idx = bm25_index(bigrams, normalize_arabic, unify_variants)
    q = tokenize(query, bigrams, normalize_arabic, unify_variants)
    scores = idx.score(q)
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    return [(S.corpus[i]["id"], s) for i, s in ranked[:k]], len(scores), q


def hit_counts(query: str, **settings) -> dict[str, int]:
    idx = bm25_index(settings.get("bigrams", False), settings.get("normalize_arabic", False),
                     settings.get("unify_variants", False))
    q = tokenize(query, settings.get("bigrams", False), settings.get("normalize_arabic", False),
                 settings.get("unify_variants", False))
    c = Counter(S.corpus[i]["work"] for i in idx.score(q))
    return {w: c.get(w, 0) for w in WORKS}


def matched_terms(pid: str, q_tokens: list[str], **settings) -> list[str]:
    doc = set(tokenize(S.by_id[pid]["text"], settings.get("bigrams", False),
                       settings.get("normalize_arabic", False), settings.get("unify_variants", False)))
    seen, out = set(), []
    for term in q_tokens:
        if term in doc and term not in seen:
            seen.add(term)
            out.append(term)
    # with bigrams on, hide single characters that are part of a shown pair
    pairs = [x for x in out if len(x) == 2 and CJK_RUN.fullmatch(x)]
    return [x for x in out if not (len(x) == 1 and any(x in p for p in pairs))]


def multi_query_search(terms: dict[str, list[str]], k: int = 10):
    """BM25 per language with every Step 3 fix on, then take turns: the best Chinese hit, the
    best Arabic hit, the best Persian hit, the second-best of each, and so on.

    Scores from different languages are not comparable (different vocabularies and lengths), so
    taking turns is fairer than sorting them together. The score shown is relative to the best
    hit in the same language (1.00 = best)."""
    per_lang: list[list[tuple[str, float]]] = []
    for lang in ("lzh", "ar", "fa"):
        words = terms.get(lang) or []
        if not words:
            continue
        res, _, _ = bm25_search(" ".join(words), k=60, bigrams=True, normalize_arabic=True, unify_variants=True)
        res = [(pid, s) for pid, s in res if WORK_LANG[S.by_id[pid]["work"]] == lang]
        if res:
            top = res[0][1]
            per_lang.append([(pid, s / top) for pid, s in res])
    merged: list[tuple[str, float]] = []
    for rank in range(max((len(x) for x in per_lang), default=0)):
        for lst in per_lang:
            if rank < len(lst) and len(merged) < k:
                merged.append(lst[rank])
    return merged


# --------------------------------------------------------------------------- embeddings
def embed_query(text: str):
    import numpy as np
    v = S.model.encode([f"query: {text}"], normalize_embeddings=True)[0]
    return np.asarray(v, dtype="float32")


def vector_search(qvec, k: int = 10, exclude: set[str] | None = None):
    import numpy as np
    sims = S.emb @ qvec
    order = np.argsort(-sims)
    out = []
    for i in order:
        pid = S.corpus[int(i)]["id"]
        if exclude and pid in exclude:
            continue
        out.append((pid, float(sims[int(i)])))
        if len(out) == k:
            break
    return out


def rocchio(qvec, rel: list[str], nonrel: list[str], alpha=1.0, beta=0.75, gamma=0.15):
    """Move the query vector toward relevant passages and away from the others."""
    import numpy as np
    idx = {p["id"]: i for i, p in enumerate(S.corpus)}
    v = alpha * qvec
    if rel:
        v = v + beta * S.emb[[idx[r] for r in rel]].mean(axis=0)
    if nonrel:
        v = v - gamma * S.emb[[idx[n] for n in nonrel]].mean(axis=0)
    return v / (np.linalg.norm(v) or 1.0)


# --------------------------------------------------------------------------- display helpers
def _dir(p: dict) -> str:
    return "rtl" if p["lang"] in ("ar", "fa") else "ltr"


def _lang_attr(p: dict) -> str:
    return {"lzh": "zh-Hant" if p["script"] == "Hant" else "zh-Hans", "ar": "ar", "fa": "fa"}[p["lang"]]


def _marks(p: dict, terms: list[str]) -> list[tuple[int, int]]:
    """Character spans of the original text that match the (normalized) query terms."""
    txt, spans = p["text"], []
    if p["lang"] == "lzh":  # variant unification is one character to one character
        unified = "".join(S.char_map.get(c, c) for c in txt)
        for term in terms:
            for cand in {term, "".join(S.char_map.get(c, c) for c in term)}:
                for m in re.finditer(re.escape(cand), txt):
                    spans.append((m.start(), m.end()))
                for m in re.finditer(re.escape(cand), unified):
                    spans.append((m.start(), m.end()))
    else:  # Arabic / Persian: compare whole words after normalization
        wanted = {normalize(x, True, False) for x in terms} | set(terms)
        for m in re.finditer(r"\S+", txt):
            word = strip_punct(m.group(0))
            if word and (word in wanted or normalize(word, True, False) in wanted):
                start = m.start() + m.group(0).find(word)
                spans.append((start, start + len(word)))
    spans.sort()
    merged: list[tuple[int, int]] = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def _text_cell(p: dict, full=False, highlight: list[str] | None = None) -> str:
    txt = p["text"]
    spans = _marks(p, highlight) if highlight else []
    out, pos = [], 0
    for a, b in spans:
        out.append(esc(txt[pos:a]))
        out.append(f"<mark>{esc(txt[a:b])}</mark>")
        pos = b
    out.append(esc(txt[pos:]))
    body = "".join(out)
    if not full:
        body = _cut(body, p)
    return f'<span dir="{_dir(p)}" lang="{_lang_attr(p)}" style="font-size:110%">{body}</span>'


def _cut(body: str, p: dict) -> str:
    """Shorten marked-up text for tables, keeping <mark> tags balanced."""
    limit_words, limit_chars = 18, 90
    if p["lang"] in ("ar", "fa"):
        words = body.split(" ")
        if len(words) <= limit_words:
            return body
        body = " ".join(words[:limit_words]) + " …"
    else:
        visible, i, n = 0, 0, len(body)
        while i < n and visible < limit_chars:
            if body[i] == "<":
                i = body.index(">", i) + 1
                continue
            if body[i] == "&":
                i = body.index(";", i) + 1
            else:
                i += 1
            visible += 1
        if i >= n:
            return body
        body = body[:i] + "…"
    if body.count("<mark>") > body.count("</mark>"):
        body += "</mark>"
    return body


KALILA_JA = {
    "Ibn al-Muqaffaʿ's Introduction": "イブン・アル＝ムカッファイの序", "Burzōy's Mission to India": "ブルズーヤのインド派遣",
    "Burzōy the Physician": "医師ブルズーヤ", "Preface": "序文", "The Lion and the Ox": "獅子と牡牛",
    "The Inquiry into Dimna": "ディムナの取り調べ", "The Ring-Dove": "首輪の鳩", "The Owls and the Crows": "フクロウとカラス",
    "The Monkey and the Tortoise": "猿と亀", "The Ascetic and the Weasel": "修行者とイタチ", "The Rat and the Cat": "ネズミと猫",
    "The King's Son and the Bird Fanza": "王子と鳥ファンザ", "The Lion and the Ascetic Jackal": "獅子と修行者のジャッカル",
    "The Lioness, the Horseman and the Jackal": "雌獅子と騎兵とジャッカル",
    "Īlādh, Bilādh and Īrākht": "イーラーズとビラーズとイーラークト", "The Ascetic and the Guest": "修行者と客",
    "The Traveller and the Goldsmith": "旅人と金細工師", "The King's Son and His Companions": "王子とその仲間たち",
    "The Dove, the Fox and the Heron": "鳩と狐と鷺",
}


def ref(p: dict) -> str:
    """Short reference in the notebook's language, e.g. Analects 8.9 / 論語 8.9."""
    if S.lang != "ja":
        return p["ref"]
    w = p["work"]
    if w == "kalila":
        m = re.match(r"Kalīla, (.+) §(\d+)$", p["ref"])
        if m:
            return f"カリーラとディムナ「{KALILA_JA.get(m.group(1), m.group(1))}」§{m.group(2)}"
    if w == "dhammapada" and p["ref"].endswith("(summary)"):
        return f"法句経 {p['ref'].split()[2]}（品の序）"
    return f"{t('rt.work_' + w)} {p['ref'].split()[-1]}"


def _link(p: dict, label: str | None = None) -> str:
    return f'<a href="{esc(p["source_url"])}" target="_blank">{esc(label or ref(p))}</a>'


TABLE = ('<table style="border-collapse:collapse;margin:6px 0;font-size:95%">'
         '<thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>')
TH = '<th style="border-bottom:2px solid #999;padding:4px 8px;text-align:left">{}</th>'
TD = '<td style="border-bottom:1px solid #ddd;padding:4px 8px;vertical-align:top">{}</td>'


def table(head: list[str], rows: list[list[str]]) -> str:
    return TABLE.format(head="".join(TH.format(h) for h in head),
                        rows="".join("<tr>" + "".join(TD.format(c) for c in r) + "</tr>" for r in rows))


def work_name(w: str) -> str:
    return t(f"rt.work_{w}")


def result_table(results, show_terms=None, marks: dict[str, str] | None = None) -> str:
    rows = []
    for rank, (pid, score) in enumerate(results, 1):
        p = S.by_id[pid]
        row = [str(rank), _link(p), work_name(p["work"]), _text_cell(p, highlight=(show_terms or {}).get(pid)),
               f"{score:.2f}"]
        if show_terms is not None:
            row.append(esc(" ".join((show_terms or {}).get(pid, []))))
        if marks is not None:
            row.insert(1, marks.get(pid, ""))
        rows.append(row)
    head = [t("rt.col_rank"), t("rt.col_ref"), t("rt.col_text"), t("rt.col_passage"), t("rt.col_score")]
    if show_terms is not None:
        head.append(t("rt.col_terms"))
    if marks is not None:
        head.insert(1, "")
    return table(head, rows)


def _example_banner() -> None:
    _show(f'<div style="background:#fff4ce;border-left:4px solid #9a6700;padding:6px 10px;margin:6px 0">'
          f'{t("rt.example_banner")}</div>')


# --------------------------------------------------------------------------- Step 1
def step1_overview() -> None:
    rows = []
    for w in WORKS:
        ps = [p for p in S.corpus if p["work"] == w]
        p0 = ps[0]
        page = p0["source_url"].split("&oldid=")[0].replace("/w/index.php?title=", "/wiki/")
        rows.append([work_name(w), t(f"rt.lang_{p0['lang']}"), t(f"rt.script_{p0['script']}"),
                     str(len(ps)), f'<a href="{esc(page)}" target="_blank">Wikisource</a>'])
    _show(table([t("rt.col_text"), t("rt.col_language"), t("rt.col_script"), t("rt.col_count"),
                 t("rt.col_source")], rows))
    say("rt.random_passages")
    rnd = random.Random()
    rows = []
    for w in WORKS:
        p = rnd.choice([p for p in S.corpus if p["work"] == w])
        rows.append([_link(p), _text_cell(p, full=len(p["text"]) < 300)])
    _show(table([t("rt.col_ref"), t("rt.col_passage")], rows))


def step1_codepoints(word: str) -> None:
    rows = []
    for ch in word:
        if ch == " ":
            rows.append(["␣", "U+0020", "SPACE"])
            continue
        name = unicodedata.name(ch, "—")
        shown = esc(ch) if unicodedata.category(ch)[0] != "C" else "◌"
        rows.append([f'<span style="font-size:140%">{shown}</span>', f"U+{ord(ch):04X}", name])
    _show(table([t("rt.col_char"), t("rt.col_codepoint"), t("rt.col_uname")], rows))


def step1_guess(guess: str) -> None:
    S.guess = guess
    say("rt.guess_saved", "ok", guess=esc(guess))


# --------------------------------------------------------------------------- Step 2
def step2_exact(query: str) -> None:
    S.query = query.strip()
    res, n, q = bm25_search(S.query, k=10)
    say("rt.query_tokens", tokens=esc(" | ".join(q)) or "—")
    if not res:
        say("rt.zero_hits", "warn")
        return
    say("rt.n_hits", n=n)
    _show(result_table(res, show_terms={pid: matched_terms(pid, q) for pid, _ in res}))


# --------------------------------------------------------------------------- Step 3
def step3_fix(query: str, bigrams: bool, normalize_arabic: bool, unify_variants: bool) -> None:
    settings = dict(bigrams=bigrams, normalize_arabic=normalize_arabic, unify_variants=unify_variants)
    S.step3_settings = settings
    before = hit_counts(query)
    after = hit_counts(query, **settings)
    head = [""] + [work_name(w) for w in WORKS] + [t("rt.col_total")]
    rows = [[t("rt.row_before")] + [str(before[w]) for w in WORKS] + [str(sum(before.values()))],
            [t("rt.row_after")] + [f"<b>{after[w]}</b>" for w in WORKS] + [f"<b>{sum(after.values())}</b>"]]
    _show(table(head, rows))
    res, n, q = bm25_search(query, k=10, **settings)
    say("rt.query_tokens", tokens=esc(" | ".join(q)) or "—")
    if res:
        _show(result_table(res, show_terms={pid: matched_terms(pid, q, **settings) for pid, _ in res}))
    else:
        say("rt.zero_hits_fix", "warn")


# --------------------------------------------------------------------------- Step 4
def _query_or_default(query: str | None) -> str:
    q = (query or "").strip() or S.query or EXAMPLE_QUERIES["friend"][S.lang]
    S.query = q
    return q


def step4_translate(query: str | None = None) -> None:
    q = _query_or_default(query)
    say("rt.your_question", q=esc(q))
    terms, S.translated_live = None, False
    if live():
        try:
            terms = llm_translate(q)
            S.translated_live = True
        except LLMError as e:
            say(e.key, "err", model=MODEL)
            say("rt.using_example", "warn")
    if terms is None:
        qid = query_id(q)
        terms = S.cache.get("translations", {}).get(qid or "")
        if terms is None:
            say("rt.no_example", "warn")
            S.translated = None
            return
        _example_banner()
    S.translated = {k: [str(x) for x in v] for k, v in terms.items() if k in ("lzh", "ar", "fa")}
    rows = [[t(f"rt.lang_{k}"), f'<span dir="{"rtl" if k != "lzh" else "ltr"}" style="font-size:115%">'
             f'{esc(" · ".join(v))}</span>'] for k, v in S.translated.items()]
    _show(table([t("rt.col_language"), t("rt.col_generated")], rows))
    if terms.get("note"):
        _show(f'<div style="color:#555"><i>{esc(terms["note"])}</i></div>')
    say("rt.edit_hint")


def step4_search(chinese_terms: str = "", arabic_terms: str = "", persian_terms: str = "") -> None:
    if S.translated is None:
        say("rt.run_4a_first", "warn")
        return
    terms = dict(S.translated)
    for lang, override in (("lzh", chinese_terms), ("ar", arabic_terms), ("fa", persian_terms)):
        if override.strip():
            terms[lang] = [x for x in re.split(r"[,，、\s]+", override) if x]
            say("rt.using_your_terms", lang=t(f"rt.lang_{lang}"), terms=esc(" · ".join(terms[lang])))
    S.translated_used = terms
    S.bm25_llm = multi_query_search(terms, k=10)
    if not S.bm25_llm:
        say("rt.zero_hits", "warn")
        return
    q_tokens = {}
    for pid, _ in S.bm25_llm:
        lang = WORK_LANG[S.by_id[pid]["work"]]
        q = tokenize(" ".join(terms.get(lang, [])), True, True, True)
        q_tokens[pid] = matched_terms(pid, q, bigrams=True, normalize_arabic=True, unify_variants=True)
    _show(result_table(S.bm25_llm, show_terms=q_tokens))
    _spread(S.bm25_llm)


def _spread(results) -> None:
    c = Counter(S.by_id[pid]["work"] for pid, _ in results)
    say("rt.spread", spread=" · ".join(f"{work_name(w)} {c.get(w, 0)}" for w in WORKS))


# --------------------------------------------------------------------------- Step 5
def step5_embed(query: str | None = None) -> None:
    q = _query_or_default(query)
    say("rt.your_question", q=esc(q))
    if not _wait_for_model():
        return
    S.qvec = embed_query(q)
    S.emb_results = vector_search(S.qvec, k=10)
    S.fb_vec, S.fb_round, S.fb_list = None, 0, []
    a = [pid for pid, _ in S.bm25_llm]
    b = [pid for pid, _ in S.emb_results]
    both = set(a) & set(b)
    rows = []
    for i in range(10):
        cells = [str(i + 1)]
        for lst, res in ((a, S.bm25_llm), (b, S.emb_results)):
            if i < len(lst):
                p = S.by_id[lst[i]]
                mark = "background:#e6f4ea;" if lst[i] in both else ""
                cells.append(f'<div style="{mark}padding:2px">{_link(p)}<br>{_text_cell(p)}</div>')
            else:
                cells.append("—")
        rows.append(cells)
    _show(table([t("rt.col_rank"), t("rt.col_bm25_llm"), t("rt.col_embed")], rows))
    if not a:
        say("rt.no_step4", "warn")
    say("rt.overlap", n=len(both))
    _spread(S.emb_results)


# --------------------------------------------------------------------------- Step 6
def _build_cards() -> None:
    a = [pid for pid, _ in S.bm25_llm]
    b = [pid for pid, _ in S.emb_results]
    cards, src = [], defaultdict(set)
    for pid in a[:5]:
        src[pid].add("bm25")
    for pid in b[:5]:
        src[pid].add("embed")
    ia, ib = 0, 0
    # interleave so both systems' top 5 are on the cards; fill to 10 from either list
    while len(cards) < 10 and (ia < len(a) or ib < len(b)):
        for lst, pos in ((a, "a"), (b, "b")):
            i = ia if pos == "a" else ib
            while i < len(lst) and lst[i] in cards:
                i += 1
            if i < len(lst) and len(cards) < 10:
                cards.append(lst[i])
                i += 1
            if pos == "a":
                ia = i
            else:
                ib = i
    for pid in cards:
        if pid in a:
            src[pid].add("bm25")
        if pid in b:
            src[pid].add("embed")
    S.cards, S.card_source = cards, dict(src)
    S.my_rel, S.llm_judg = None, {}


def step6_cards(show_gists: bool) -> None:
    if not S.emb_results and not S.bm25_llm:
        say("rt.run_5_first", "warn")
        return
    _build_cards()
    if show_gists:
        missing = [pid for pid in S.cards if pid not in S.gists]
        if missing and live():
            try:
                S.gists.update({k: dict(v, live=True) for k, v in llm_gists(missing).items()})
            except LLMError as e:
                say(e.key, "err", model=MODEL)
        cached = S.cache.get("gists", {})
        used_example = False
        for pid in S.cards:
            if pid not in S.gists and pid in cached:
                S.gists[pid] = dict(cached[pid], live=False)
                used_example = True
        if used_example:
            _example_banner()
    parts = []
    for n, pid in enumerate(S.cards, 1):
        p = S.by_id[pid]
        badge = " + ".join(t(f"rt.src_{s}") for s in sorted(S.card_source.get(pid, [])))
        gist = ""
        if show_gists:
            g = S.gists.get(pid)
            if g:
                label = t("rt.gist_label") + ("" if g.get("live") else " ⚠ " + t("rt.example_short"))
                gist = (f'<div style="margin-top:6px;padding:4px 8px;background:#f1f3f4;font-size:92%">'
                        f'<b>{label}</b><br>EN: {esc(g.get("en", ""))}<br>JA: {esc(g.get("ja", ""))}</div>')
            else:
                gist = f'<div style="color:#888;font-size:90%">{t("rt.no_gist")}</div>'
        parts.append(
            f'<div style="border:1px solid #ccc;border-radius:6px;padding:8px 12px;margin:8px 0">'
            f'<div><b style="font-size:120%">#{n}</b> &nbsp; {_link(p)} · {esc(p["source_title"])} '
            f'<span style="color:#666;font-size:85%">({esc(badge)})</span></div>'
            f'<div style="margin-top:6px">{_text_cell(p, full=True)}</div>{gist}</div>')
    _show("".join(parts))
    say("rt.cards_hint")


def _parse_numbers(s: str, n_max: int) -> list[int] | None:
    nums = [int(x) for x in re.findall(r"\d+", (s or "").translate(str.maketrans("０１２３４５６７８９", "0123456789")))]
    if any(x < 1 or x > n_max for x in nums):
        return None
    return sorted(set(nums))


def _precision(ids: list[str], rel: set[str]) -> str:
    if not ids:
        return "—"
    hits = sum(1 for i in ids if i in rel)
    return f"{hits}/{len(ids)} = {hits / len(ids):.0%}"


def step6_judge(relevant: str) -> None:
    if not S.cards:
        say("rt.run_6a_first", "warn")
        return
    nums = _parse_numbers(relevant, len(S.cards))
    if nums is None:
        say("rt.bad_numbers", "err", n=len(S.cards))
        return
    S.my_rel = {S.cards[i - 1] for i in nums}
    say("rt.you_marked", nums=", ".join(map(str, nums)) or "—")
    # LLM judgments
    S.llm_judg, judged_live = {}, False
    if live():
        try:
            S.llm_judg = llm_judge(S.query or "", S.cards)
            judged_live = True
        except LLMError as e:
            say(e.key, "err", model=MODEL)
    if not judged_live:
        qid = query_id(S.query)
        cached = S.cache.get("judgments", {}).get(qid or "", {})
        S.llm_judg = {pid: cached[pid] for pid in S.cards if pid in cached}
        if S.llm_judg:
            _example_banner()
    llm_rel = {pid for pid, j in S.llm_judg.items() if j.get("relevant")}
    # precision@5 per system (both systems' top 5 are always on the cards)
    top_a = [pid for pid, _ in S.bm25_llm[:5]]
    top_b = [pid for pid, _ in S.emb_results[:5]]
    rows = [[t("rt.col_bm25_llm"), _precision(top_a, S.my_rel),
             _precision(top_a, llm_rel) if S.llm_judg else "—"],
            [t("rt.col_embed"), _precision(top_b, S.my_rel),
             _precision(top_b, llm_rel) if S.llm_judg else "—"]]
    _show(f"<h4>{t('rt.p_at_5')}</h4>" + table([t("rt.col_system"), t("rt.col_by_you"), t("rt.col_by_llm")], rows))
    # agreement table
    rows, disagree = [], 0
    for n, pid in enumerate(S.cards, 1):
        p = S.by_id[pid]
        you = pid in S.my_rel
        j = S.llm_judg.get(pid)
        if j is None:
            llm_cell, reason, differ = "—", "", False
        else:
            llm_cell = "✔" if j.get("relevant") else "✘"
            reason = j.get("reason_ja" if S.lang == "ja" else "reason_en") or j.get("reason_en", "")
            differ = bool(j.get("relevant")) != you
        disagree += differ
        style = "background:#fde7e9;" if differ else ""
        rows.append([f'<span style="{style}">#{n}</span>', _link(p), "✔" if you else "✘", llm_cell, esc(reason)])
    _show(f"<h4>{t('rt.agreement')}</h4>" +
          table(["", t("rt.col_ref"), t("rt.col_you"), "LLM", t("rt.col_reason")], rows))
    if S.llm_judg:
        say("rt.n_disagree", n=disagree)
    else:
        say("rt.no_llm_judgments", "warn")


# --------------------------------------------------------------------------- Step 7
def step7_feedback(mark_more: str = "") -> None:
    if S.qvec is None or S.my_rel is None:
        say("rt.run_6b_first", "warn")
        return
    if S.fb_vec is None:  # first round: start from the Step 6 judgments
        S.fb_rel = set(S.my_rel)
        S.fb_nonrel = set(S.cards) - S.my_rel
        S.fb_vec, S.fb_round, S.fb_list = S.qvec, 0, list(S.emb_results)
    elif mark_more.strip():
        nums = _parse_numbers(mark_more, len(S.fb_list))
        if nums is None:
            say("rt.bad_numbers", "err", n=len(S.fb_list))
            return
        newly = {S.fb_list[i - 1][0] for i in nums}
        S.fb_rel |= newly
        S.fb_nonrel |= {pid for pid, _ in S.fb_list} - S.fb_rel
        S.fb_nonrel -= S.fb_rel
    else:
        say("rt.fb_repeat_hint")
        return
    if not S.fb_rel:
        say("rt.fb_need_relevant", "warn")
        S.fb_vec = None
        return
    before = [pid for pid, _ in S.fb_list]
    S.fb_vec = rocchio(S.fb_vec, sorted(S.fb_rel), sorted(S.fb_nonrel))
    S.fb_round += 1
    S.fb_list = vector_search(S.fb_vec, k=10)
    marks = {pid: ("=" if pid in before else "↑ " + t("rt.new")) for pid, _ in S.fb_list}
    say("rt.fb_round", n=S.fb_round, rel=len(S.fb_rel), nonrel=len(S.fb_nonrel))
    _show(result_table(S.fb_list, marks=marks))
    _spread(S.fb_list)
    if S.guess:
        say("rt.guess_check", guess=esc(S.guess))
    say("rt.fb_more_hint")


# --------------------------------------------------------------------------- Step 8
FIELDS = ["id", "text", "language", "script", "source_title", "source_url", "wikisource_revision",
          "license", "query", "retrieval_method", "rank", "your_judgment", "llm_judgment"]


def _candidates() -> list[tuple[str, str, int]]:
    out, seen = [], set()
    for rank, pid in enumerate(S.cards, 1):
        src = S.card_source.get(pid, set())
        method = ("bm25+llm-query-translation & embedding" if len(src) == 2 else
                  "bm25+llm-query-translation" if "bm25" in src else f"embedding ({EMBED_MODEL})")
        r = next((i for i, (x, _) in enumerate(S.bm25_llm if "bm25" in src else S.emb_results, 1) if x == pid), rank)
        out.append((pid, method, r))
        seen.add(pid)
    for rank, (pid, _) in enumerate(S.fb_list if S.fb_round else [], 1):
        if pid not in seen:
            out.append((pid, f"embedding + relevance feedback (Rocchio, round {S.fb_round})", rank))
            seen.add(pid)
    return out


def step8_basket(keep: str, save_to_drive: bool = False) -> None:
    S.candidates = _candidates()
    if not S.candidates:
        say("rt.run_6a_first", "warn")
        return
    if not keep.strip():
        rows = []
        for n, (pid, method, _) in enumerate(S.candidates, 1):
            p = S.by_id[pid]
            g = S.gists.get(pid)
            gist = esc(g.get("ja" if S.lang == "ja" else "en", "")) if g else ""
            mine = "✔" if S.my_rel and pid in S.my_rel else ""
            rows.append([str(n), _link(p), _text_cell(p), mine, gist])
        _show(table(["#", t("rt.col_ref"), t("rt.col_passage"), t("rt.col_you"), t("rt.gist_label")], rows))
        say("rt.basket_hint")
        return
    nums = _parse_numbers(keep, len(S.candidates))
    if nums is None:
        say("rt.bad_numbers", "err", n=len(S.candidates))
        return
    if len(nums) > 5:
        say("rt.basket_max", "warn")
        nums = nums[:5]
    basket = []
    for n in nums:
        pid, method, rank = S.candidates[n - 1]
        p = S.by_id[pid]
        j = S.llm_judg.get(pid)
        basket.append({
            "id": pid, "text": p["text"], "language": p["lang"], "script": p["script"],
            "source_title": p["source_title"], "source_url": p["source_url"],
            "wikisource_revision": p["revision_id"], "license": p["license"],
            "query": S.query, "retrieval_method": method, "rank": rank,
            "your_judgment": (None if S.my_rel is None or pid not in S.cards
                              else ("relevant" if pid in S.my_rel else "not relevant")),
            "llm_judgment": None if j is None else ("relevant" if j.get("relevant") else "not relevant"),
        })
    Path("reading_basket.json").write_text(json.dumps(basket, ensure_ascii=False, indent=2), encoding="utf-8")
    with open("reading_basket.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(basket)
    _show(table([t("rt.col_ref"), t("rt.col_passage")],
                [[_link(S.by_id[b["id"]]), _text_cell(S.by_id[b["id"]])] for b in basket]))
    say("rt.basket_saved", "ok", n=len(basket))
    if save_to_drive:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            target = Path("/content/drive/MyDrive/IR_workshop")
            target.mkdir(parents=True, exist_ok=True)
            for name in ("reading_basket.json", "reading_basket.csv"):
                (target / name).write_bytes(Path(name).read_bytes())
            say("rt.drive_saved", "ok", path=str(target))
        except Exception as e:  # noqa: BLE001
            say("rt.drive_failed", "err", error=esc(e))
    try:
        from google.colab import files
        files.download("reading_basket.json")
    except Exception:  # noqa: BLE001 - not in Colab, or the browser blocked it
        say("rt.download_hint")
