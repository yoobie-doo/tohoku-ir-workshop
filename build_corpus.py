#!/usr/bin/env python3
"""Build the workshop corpus from Wikisource (organizer prep, run once).

    python build_corpus.py              # fetch the latest revisions, then pin them
    python build_corpus.py --pinned     # rebuild exactly from data/revisions.json
    python build_corpus.py --no-embed   # skip the embedding step

Writes into data/:
    corpus.jsonl          one passage per line
    embeddings.npy        float16 passage vectors (multilingual-e5-small, normalized)
    embeddings_meta.json  model name, date, passage order
    revisions.json        the exact Wikisource revision of every page used
    char_map.json         traditional / Japanese character forms -> simplified (for normalization)
    SOURCES.md            attribution and licence notice

Requires: requests, beautifulsoup4, numpy, opencc-python-reimplemented,
sentence-transformers (for embeddings). See requirements-build.txt.
The participant notebooks never run this script. They download its output.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
import urllib.parse
from pathlib import Path

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

DATA = Path(__file__).resolve().parent / "data"
UA = "workshop-corpus-builder/1.0 (educational; multilingual IR exercise)"
EMBED_MODEL = "intfloat/multilingual-e5-small"
LICENSE = ("Text in the public domain; Wikisource transcription CC BY-SA 4.0 "
           "(https://creativecommons.org/licenses/by-sa/4.0/)")

CN_NUM = {c: i for i, c in enumerate("零一二三四五六七八九", 0)}


def cn_to_int(s: str) -> int:
    """Chinese numerals up to 99: 一, 十, 十六, 二十, 二十三."""
    if "十" not in s:  # 二一 = 21 (positional form used on some pages)
        return int("".join(str(CN_NUM[c]) for c in s))
    a, _, b = s.partition("十")
    return (CN_NUM[a] if a else 1) * 10 + (CN_NUM[b] if b else 0)


# ---------------------------------------------------------------- fetching
SESSION = requests.Session()
SESSION.headers["User-Agent"] = UA


def api(host: str, **params) -> dict:
    params.update(format="json", formatversion="2", maxlag="5")
    for attempt in range(8):
        r = SESSION.get(f"https://{host}/w/api.php", params=params, timeout=60)
        if r.status_code == 200 and "error" not in r.json():
            return r.json()
        if r.status_code not in (429, 500, 502, 503, 504) and "maxlag" not in r.text[:200]:
            r.raise_for_status()
            raise RuntimeError(r.text[:300])
        wait = int(r.headers.get("Retry-After", 0) or 0) or min(5 * 2 ** attempt, 120)
        print(f"  {host}: HTTP {r.status_code}, waiting {wait}s", file=sys.stderr)
        time.sleep(wait)
    r.raise_for_status()
    return {}


CACHE = Path(__file__).resolve().parent / ".cache" / "wikisource"


def fetch_page(host: str, title: str, revid: int | None = None) -> tuple[str, int, str]:
    """Rendered HTML of a page (transclusions resolved), its revision id and canonical title.

    Pinned revisions are cached in .cache/ so a rebuild does not hit Wikisource again."""
    if revid:
        cached = CACHE / f"{host}-{revid}.json"
        if cached.exists():
            d = json.loads(cached.read_text())
            return d["text"], d["revid"], d["title"]
    params = dict(action="parse", prop="text|revid", disablelimitreport="1")
    if revid:
        params["oldid"] = str(revid)
    else:
        params.update(page=title, redirects="1")
    d = api(host, **params)["parse"]
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{host}-{d['revid']}.json").write_text(json.dumps(d, ensure_ascii=False))
    time.sleep(1.5)  # be polite: well under Wikimedia's rate limits
    return d["text"], d["revid"], d["title"]


def page_links(host: str, title: str) -> list[str]:
    d = api(host, action="parse", page=title, prop="links")["parse"]
    return [l["title"] for l in d["links"] if l.get("exists")]


def page_url(host: str, title: str, revid: int) -> str:
    return f"https://{host}/w/index.php?title={urllib.parse.quote(title.replace(' ', '_'))}&oldid={revid}"


def clean_soup(html: str) -> Tag:
    soup = BeautifulSoup(html, "html.parser")
    root = soup.select_one(".mw-parser-output") or soup
    for sel in ["style", "link", "script", "sup.reference", ".reference", ".reflist",
                ".mw-editsection", "#headerContainer", ".ws-header", ".wst-header",
                ".ws-noexport", ".licenseContainer", "#section_SpokenWikisource",
                ".variant-tooltip", ".pagenum", "table.ws-header"]:
        for t in root.select(sel):
            t.decompose()
    return root


def squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------- 論語 Analects
ANALECTS_HOST = "zh.wikisource.org"


def analects_pages() -> list[str]:
    pages = []
    for t in page_links(ANALECTS_HOST, "論語"):
        m = re.fullmatch(r"論語/(.+)第([一二三四五六七八九十]+)", t)
        if m and cn_to_int(m.group(2)) <= 20:
            pages.append((cn_to_int(m.group(2)), t))
    pages.sort()
    assert len(pages) == 20, f"expected 20 Analects books, got {len(pages)}"
    return [t for _, t in pages]


def parse_analects(html: str, title: str, revid: int) -> list[dict]:
    root = clean_soup(html)
    book_name = title.split("/")[1]
    out = []
    for anchor in root.find_all("div", id=re.compile(r"^[一二三四五六七八九十]+之[一二三四五六七八九十]+$")):
        b, _, s = anchor["id"].partition("之")
        book, saying = cn_to_int(b), cn_to_int(s)
        parts = []
        for sib in anchor.find_next_siblings():
            if sib.name == "div" and (sib.get("id") or "mw-heading" in (sib.get("class") or [])):
                break
            if sib.name in ("p", "dl", "blockquote"):
                parts.append(sib.get_text())
        text = squash("".join(parts)).replace(" ", "")
        if not text:
            continue
        out.append(dict(
            id=f"analects-{book:02d}-{saying:02d}",
            ref=f"Analects {book}.{saying}", ref_native=f"論語・{book_name} {anchor['id']}",
            text=text, lang="lzh", script="Hant", work="analects",
            chapter=book_name, source_title="論語 Lunyu (Analects)",
            source_url=page_url(ANALECTS_HOST, title, revid) + f"#{urllib.parse.quote(anchor['id'])}",
            revision_id=revid, license=LICENSE))
    return out


# ---------------------------------------------------------------- 法句經 Faju jing (T210)
FAJU_HOST = "zh.wikisource.org"
FAJU_TITLE = "法句經"
PHRASES_PER_PASSAGE = 8  # two four-line gāthās


def parse_faju(html: str, title: str, revid: int) -> list[dict]:
    root = clean_soup(html)
    text = root.get_text("\n")
    lines = [l.strip(" 　\t") for l in text.splitlines()]
    out, chap_no, chap_name, buf, intro = [], 0, None, [], None

    def flush():
        nonlocal buf
        if not buf or not chap_name:
            buf = []
            return
        n = sum(1 for p in out if p["chapter"] == chap_name and not p["id"].endswith("-00")) + 1
        out.append(dict(
            id=f"faju-{chap_no:02d}-{n:02d}",
            ref=f"Faju jing {chap_no}.{n}", ref_native=f"法句經・{chap_name} {n}",
            text="，".join(buf) + "。", lang="lzh", script="Hans",
            work="dhammapada", chapter=chap_name, source_title="法句經 Faju jing (T210, Chinese Dharmapada)",
            source_url=page_url(FAJU_HOST, title, revid), revision_id=revid, license=LICENSE))
        buf = []

    for line in lines:
        if not line:
            continue
        m = re.fullmatch(r"(\S+品)第([一二三四五六七八九十]+)", line)
        if m:
            flush()
            chap_no, chap_name = cn_to_int(m.group(2)), line
            continue
        if chap_name is None:
            continue  # preface and title block
        if re.match(r"^[一二三四五六七八九十有]+章", line):
            # chapter summary, e.g. 十有六章。诫慎品者。…  -> own passage
            flush()
            out.append(dict(
                id=f"faju-{chap_no:02d}-00", ref=f"Faju jing {chap_no} (summary)",
                ref_native=f"法句經・{chap_name} 序", text=line, lang="lzh",
                script="Hans", work="dhammapada", chapter=chap_name,
                source_title="法句經 Faju jing (T210, Chinese Dharmapada)",
                source_url=page_url(FAJU_HOST, title, revid), revision_id=revid, license=LICENSE))
            continue
        if line.startswith("法句经") or line.startswith("法句經"):
            continue  # juan colophons
        for phrase in re.split(r"[　\s，。、；]+", line):
            if phrase:
                buf.append(phrase)
                if len(buf) == PHRASES_PER_PASSAGE:
                    flush()
    flush()
    # summaries were appended with index 00; keep corpus order stable by id
    out.sort(key=lambda p: p["id"])
    return out


# ---------------------------------------------------------------- كليلة ودمنة Kalīla wa-Dimna
KALILA_HOST = "ar.wikisource.org"
KALILA_INDEX = "كليلة ودمنة"
MAX_WORDS = 120
# Book order of Ibn al-Muqaffaʿ's recension, with short English names for display.
KALILA_CHAPTERS = {
    "باب عرض الكتاب ترجمة عبد الله بن المقفع": "Ibn al-Muqaffaʿ's Introduction",
    "باب بعثة برزويه إلى بلاد الهند": "Burzōy's Mission to India",
    "باب بروزيه ترجمة بزرجمهر بن البختكان": "Burzōy the Physician",
    "باب مقدمة الكتاب": "Preface",
    "باب الأسد والثور وهو أول الكتاب": "The Lion and the Ox",
    "باب الفحص عن أمر دمنة": "The Inquiry into Dimna",
    "باب الحمامة المطوقة": "The Ring-Dove",
    "باب البوم والغربان": "The Owls and the Crows",
    "باب القرد والغيلم": "The Monkey and the Tortoise",
    "الناسك وابن عرس": "The Ascetic and the Weasel",
    "باب الجرذ والسنور": "The Rat and the Cat",
    "باب ابن الملك والطائر فنزة": "The King's Son and the Bird Fanza",
    "باب الأسد والشغبر الناسك وهو ابن آوى": "The Lion and the Ascetic Jackal",
    "باب اللبوة والإسوار والشغبر": "The Lioness, the Horseman and the Jackal",
    "باب إيلاذ وبلاذ وايراخت": "Īlādh, Bilādh and Īrākht",
    "باب الناسك والضيف": "The Ascetic and the Guest",
    "باب السائح والصائغ": "The Traveller and the Goldsmith",
    "باب ابن الملك وأصحابه": "The King's Son and His Companions",
    "باب الحمامة والثعلب ومالك الحزين": "The Dove, the Fox and the Heron",
}


def kalila_pages() -> list[str]:
    found = {t.split("/", 1)[1]: t for t in page_links(KALILA_HOST, KALILA_INDEX)
             if t.startswith(KALILA_INDEX + "/")}
    order = list(KALILA_CHAPTERS) + sorted(set(found) - set(KALILA_CHAPTERS))
    return [found[c] for c in order if c in found]


def split_words(text: str, max_words: int, min_tail: int = 30) -> list[str]:
    """Split at sentence ends (. ؟ ! ؛) into chunks of at most max_words words.

    A short final chunk is merged into the one before it, so no passage is a stray fragment."""
    sents = re.split(r"(?<=[\.؟\?!؛])\s+", text)
    chunks: list[list[str]] = []
    cur: list[str] = []
    for s in sents:
        w = s.split()
        if cur and len(cur) + len(w) > max_words:
            chunks.append(cur)
            cur = []
        while len(w) > max_words:  # one very long sentence
            chunks.append(w[:max_words])
            w = w[max_words:]
        cur.extend(w)
    if cur:
        if chunks and len(cur) < min_tail:
            chunks[-1].extend(cur)
        else:
            chunks.append(cur)
    return [" ".join(c) for c in chunks]


def parse_kalila(html: str, title: str, revid: int, chap_no: int) -> list[dict]:
    root = clean_soup(html)
    chap = title.split("/", 1)[1]
    paras = [squash(p.get_text()) for p in root.find_all("p")]
    paras = [p for p in paras if len(p.split()) >= 5]
    out, n = [], 0
    for para in paras:
        for chunk in split_words(para, MAX_WORDS):
            n += 1
            en = KALILA_CHAPTERS.get(chap)
            out.append(dict(
                id=f"kalila-{chap_no:02d}-{n:03d}",
                ref=f"Kalīla, {en or chap} §{n}", ref_native=f"كليلة ودمنة، {chap} §{n}",
                text=chunk, lang="ar", script="Arab", work="kalila", chapter=chap,
                source_title="كليلة ودمنة Kalīla wa-Dimna (Ibn al-Muqaffaʿ)",
                source_url=page_url(KALILA_HOST, title, revid), revision_id=revid, license=LICENSE))
    return out


# ---------------------------------------------------------------- گلستان Gulistān
GULISTAN_HOST = "fa.wikisource.org"
GULISTAN_BABS = ["اول", "دوم", "سوم", "چهارم", "پنجم", "ششم", "هفتم", "هشتم"]
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]
FA_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
TO_FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def parse_gulistan(html: str, title: str, revid: int, bab_no: int) -> list[dict]:
    root = clean_soup(html)
    body = root.select_one(".prp-pages-output") or root
    stories: list[tuple[int, list[str]]] = []
    anchored = body.find(class_="HighlightedAnchor") is not None
    past_title = False
    for el in body.children:
        if not isinstance(el, Tag):
            continue
        anchor = el.find(class_="HighlightedAnchor") if el.name == "div" else None
        if anchor is not None and anchor.get("id", "").startswith("حکایت_"):
            num = int(anchor["id"].split("_", 1)[1].translate(FA_DIGITS))
            stories.append((num, []))
            continue
        if not anchored:
            # Bab 8 has no numbered stories: its maxims are separated by "* * *".
            if el.name == "hr":
                past_title = True
                continue
            if not past_title:
                continue
            txt = squash(el.get_text(" "))
            if not stories or (el.name == "p" and txt.startswith("* * *")):
                stories.append((len(stories) + 1, []))
            if el.name == "p":
                stories[-1][1].append(txt.lstrip("* "))
                continue
        if not stories:
            continue  # chapter title block
        if el.name == "p":
            stories[-1][1].append(squash(el.get_text(" ")))
        elif el.find(class_="beyt"):
            for row in el.find_all("tr"):
                hemis = [squash(b.get_text()) for b in row.find_all(class_="beyt")]
                if hemis:
                    stories[-1][1].append(" / ".join(hemis))
    out = []
    for num, parts in stories:
        text = " ".join(p for p in parts if p)
        text = re.sub(r"\s*\[\s*[۰-۹0-9]+\s*\]\s*", " ", text).strip()
        if not text:
            continue
        chunks = split_words(text, 260, min_tail=60)
        for k, chunk in enumerate(chunks, 1):
            suffix = f"{chr(96 + k)}" if len(chunks) > 1 else ""
            out.append(dict(
                id=f"gulistan-{bab_no}-{num:02d}{suffix}",
                ref=f"Gulistān {ROMAN[bab_no - 1]}.{num}{suffix}",
                ref_native=f"گلستان، باب {GULISTAN_BABS[bab_no - 1]}، "
                           f"{'حکایت' if anchored else 'پند'} {num}{suffix}",
                text=chunk, lang="fa", script="Arab", work="gulistan",
                chapter=f"باب {GULISTAN_BABS[bab_no - 1]}",
                source_title="گلستان Gulistān (Saʿdī, ed. Forūghī)",
                source_url=page_url(GULISTAN_HOST, title, revid)
                + (f"#{urllib.parse.quote('حکایت_' + str(num).translate(TO_FA_DIGITS))}" if anchored else ""),
                revision_id=revid, license=LICENSE))
    return out


# ---------------------------------------------------------------- driver
def build(pinned: dict | None) -> tuple[list[dict], dict]:
    revisions: dict[str, dict] = {}
    corpus: list[dict] = []

    def get(host, title):
        rev = (pinned or {}).get(f"{host}|{title}", {}).get("revid")
        html, revid, canon = fetch_page(host, title, rev)
        revisions[f"{host}|{title}"] = dict(host=host, title=title, revid=revid)
        return html, revid

    titles = [p["title"] for p in pinned.values() if p["host"] == ANALECTS_HOST and p["title"].startswith("論語/")] \
        if pinned else analects_pages()
    for t in titles:
        html, rev = get(ANALECTS_HOST, t)
        corpus += parse_analects(html, t, rev)
    print(f"analects   {sum(p['work'] == 'analects' for p in corpus):5d} passages", file=sys.stderr)

    html, rev = get(FAJU_HOST, FAJU_TITLE)
    corpus += parse_faju(html, FAJU_TITLE, rev)
    print(f"dhammapada {sum(p['work'] == 'dhammapada' for p in corpus):5d} passages", file=sys.stderr)

    if pinned:
        rank = {c: i for i, c in enumerate(KALILA_CHAPTERS)}
        titles = sorted((p["title"] for p in pinned.values() if p["host"] == KALILA_HOST),
                        key=lambda t: rank.get(t.split("/", 1)[1], len(rank)))
    else:
        titles = kalila_pages()
    for i, t in enumerate(titles, 1):
        html, rev = get(KALILA_HOST, t)
        corpus += parse_kalila(html, t, rev, i)
    print(f"kalila     {sum(p['work'] == 'kalila' for p in corpus):5d} passages", file=sys.stderr)

    for i, bab in enumerate(GULISTAN_BABS, 1):
        t = f"کلیات سعدی/گلستان/باب {bab}"
        html, rev = get(GULISTAN_HOST, t)
        corpus += parse_gulistan(html, t, rev, i)
    print(f"gulistan   {sum(p['work'] == 'gulistan' for p in corpus):5d} passages", file=sys.stderr)

    ids = [p["id"] for p in corpus]
    dupes = {i for i in ids if ids.count(i) > 1}
    assert not dupes, f"duplicate ids: {sorted(dupes)[:5]}"
    return corpus, revisions


def embed(corpus: list[dict]) -> None:
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL)
    vecs = model.encode([f"passage: {p['text']}" for p in corpus], batch_size=32,
                        normalize_embeddings=True, show_progress_bar=True)
    np.save(DATA / "embeddings.npy", vecs.astype("float16"))
    (DATA / "embeddings_meta.json").write_text(json.dumps(dict(
        model=EMBED_MODEL, prefix="passage: ", normalized=True, dtype="float16",
        dim=int(vecs.shape[1]), count=len(corpus), built=dt.date.today().isoformat(),
        ids=[p["id"] for p in corpus]), ensure_ascii=False, indent=1))


# Japanese shinjitai -> simplified, for forms OpenCC's t2s leaves alone (経 読 説 …).
JP_SHINJITAI = dict(p for p in (pr for pr in "経经 読读 対对 歳岁 楽乐 悪恶 徳德 仏佛 実实 帰归 戦战 険险 検检 剣剑 軽轻 権权 勧劝 観观 歓欢 変变 辺边 児儿 両两 満满 沢泽 浜滨 鉄铁 銭钱 稲稻 穂穗 応应 桜樱 恵惠 栄荣 営营 円圆 塩盐 価价 懐怀 拡扩 覚觉 巻卷 関关 陥陷 気气 戯戏 犠牺 拠据 挙举 暁晓 駆驱 掲揭 渓溪 蛍萤 鶏鸡 芸艺 撃击 県县 倹俭 圏圈 顕显 験验 厳严 広广 効效 鉱矿 済济 砕碎 斎斋 剤剂 雑杂 桟栈 賛赞 糸丝 歯齿 釈释 収收 従从 渋涩 獣兽 縦纵 粛肃 処处 奨奖 焼烧 乗乘 剰剩 壌壤 嬢娘 浄净 畳叠 譲让 醸酿 図图 粋粹 酔醉 髄髓 瀬濑 斉齐 摂摄 専专 繊纤 捜搜 挿插 巣巢 総总 聡聪 荘庄 騒骚 蔵藏 臓脏 続续 帯带 滝泷 択择 単单 団团 弾弹 遅迟 鋳铸 庁厅 徴征 聴听 勅敕 逓递 転转 伝传 闘斗 縄绳 弐贰 悩恼 脳脑 覇霸 廃废 拝拜 売卖 発发 髪发 抜拔 払拂 弁辩 舗铺 歩步 豊丰 毎每 黙默 訳译 薬药 揺摇 様样 頼赖 覧览 竜龙 猟猎 涙泪 塁垒 霊灵 齢龄 暦历 歴历 労劳 説说 謹谨 証证 亜亚 圧压 囲围 為为 壱壹 隠隐 駅驿 縁缘 穏稳 仮假 箇个 偽伪 郷乡 勲勋 継继 鯨鲸 呉吴 誤误 黒黑 穀谷 獄狱 殺杀 讃赞 視视 層层 鎮镇 塚冢 禎祯 併并 並并 謡谣 欄栏 虜虏 緑绿 戻戾 録录 鬪斗".split()))


def write_char_map() -> None:
    """data/char_map.json: every traditional or Japanese form -> simplified form.

    The notebook applies this map when the "unify variants" switch is on, so it needs no
    conversion library. Built once from OpenCC (t2s) over the whole CJK block."""
    import opencc

    t2s = opencc.OpenCC("t2s")
    cmap = {}
    for cp in list(range(0x3400, 0x4DC0)) + list(range(0x4E00, 0xA000)) + list(range(0xF900, 0xFB00)):
        c = chr(cp)
        s = t2s.convert(c)
        if s != c and len(s) == 1:
            cmap[c] = s
    for jp, simp in JP_SHINJITAI.items():
        cmap.setdefault(jp, simp)
    (DATA / "char_map.json").write_text(json.dumps(cmap, ensure_ascii=False, separators=(",", ":")))
    print(f"wrote char_map.json ({len(cmap)} entries)", file=sys.stderr)


def write_sources(corpus: list[dict], revisions: dict) -> None:
    lines = [
        "# Sources",
        "",
        f"Corpus built {dt.date.today().isoformat()} by `build_corpus.py` from Wikisource.",
        "",
        "The texts are in the public domain. The Wikisource transcriptions are licensed",
        "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); attribution is to the",
        "Wikisource contributors of each page below (see each page's history). The derived files",
        "(`corpus.jsonl`, `embeddings.npy`) are shared under the same licence.",
        "",
        "Every page is pinned to the revision below, so everyone works with the same text.",
        "",
        "| Work | Passages | Page | Revision |",
        "|---|---|---|---|",
    ]
    counts: dict[str, int] = {}
    for p in corpus:
        key = p["source_url"].split("&oldid=")[1].split("#")[0]
        counts[key] = counts.get(key, 0) + 1
    for r in revisions.values():
        url = page_url(r["host"], r["title"], r["revid"])
        lines.append(f"| {r['host'].split('.')[0]} | {counts.get(str(r['revid']), 0)} | "
                     f"[{r['title']}]({url}) | {r['revid']} |")
    (DATA / "SOURCES.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pinned", action="store_true", help="rebuild from data/revisions.json")
    ap.add_argument("--no-embed", action="store_true", help="skip computing embeddings")
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    pinned = json.loads((DATA / "revisions.json").read_text()) if args.pinned else None

    corpus, revisions = build(pinned)
    with open(DATA / "corpus.jsonl", "w", encoding="utf-8") as f:
        for p in corpus:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    (DATA / "revisions.json").write_text(json.dumps(revisions, ensure_ascii=False, indent=1))
    write_sources(corpus, revisions)
    write_char_map()
    print(f"wrote {len(corpus)} passages", file=sys.stderr)
    if not args.no_embed:
        embed(corpus)
        print("wrote embeddings", file=sys.stderr)


if __name__ == "__main__":
    main()
