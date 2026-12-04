"""Cell layout shared by both notebooks.

Each entry is one notebook cell:
    ("md", "<string key>")                 markdown cell, text from strings.py
    ("header", step, minutes, [loops])     step heading + loop line (built from strings)
    ("code", "<code>")                     code cell; ⟦key⟧ is replaced from strings.py

Code is written once. ⟦…⟧ placeholders are the only parts that differ between the EN and
JA notebooks: form titles, form field names (Colab shows the variable name as the label),
dropdown options and a few setup messages. Everything the engine prints comes from
data/ui_strings.json, also generated from strings.py.
"""

SETUP = r'''#@title ⟦step0.setup_title⟧ { display-mode: "form" }
# ⟦step0.setup_comment⟧
LANG = "⟦lang⟧"
REPO_RAW = "⟦cfg.repo_raw⟧"
REQUIRED = ["workshop_ir.py", "data/corpus.jsonl", "data/embeddings.npy",
            "data/embeddings_meta.json", "data/char_map.json", "data/ui_strings.json"]
OPTIONAL = ["data/cached_examples.json"]

import importlib, os, subprocess, sys, urllib.request
os.makedirs("data", exist_ok=True)
missing = []
for f in REQUIRED + OPTIONAL:
    if os.path.exists(f) and os.path.getsize(f) > 0:
        continue
    try:
        urllib.request.urlretrieve(f"{REPO_RAW}/{f}", f)
    except Exception:
        if f in REQUIRED:
            missing.append(f)
if missing:
    print("⟦step0.download_failed⟧")
    print("   " + ", ".join(missing))
else:
    try:
        import sentence_transformers  # preinstalled on Colab
    except ImportError:
        print("⟦step0.installing⟧")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"], check=True)
    sys.path.insert(0, os.getcwd())
    import workshop_ir as wir
    importlib.reload(wir)
    wir.setup(LANG)
    wir.start_model_loading()
    wir.say("rt.setup_ok", "ok", n=len(wir.S.corpus))
'''

KEY = r'''#@title ⟦step0.key_title⟧ { display-mode: "form" }
# ⟦step0.key_comment⟧
import getpass
_key = None
try:
    from google.colab import userdata
    _key = userdata.get("OPENROUTER_API_KEY")
except Exception:
    pass
if not _key:
    _key = getpass.getpass("⟦step0.key_prompt⟧")
wir.check_key(_key)
del _key
'''

STEP1_OVERVIEW = r'''#@title ⟦step1.overview_title⟧ { display-mode: "form" }
wir.step1_overview()
'''

STEP1_CODEPOINTS = r'''#@title ⟦step1.codepoints_title⟧ { display-mode: "form" }
⟦var.word⟧ = "ملك ملک"  #@param {type:"string"}
wir.step1_codepoints(⟦var.word⟧)
'''

STEP1_GUESS = r'''#@title ⟦step1.guess_title⟧ { display-mode: "form" }
⟦var.guess⟧ = "⟦opt.guess_default⟧"  #@param [⟦opt.guess_list⟧]
wir.step1_guess(⟦var.guess⟧)
'''

STEP2 = r'''#@title ⟦step2.run_title⟧ { display-mode: "form" }
⟦var.query⟧ = "⟦opt.query_default⟧"  #@param [⟦opt.query_list⟧] {allow-input: true}
wir.step2_exact(⟦var.query⟧)
'''

STEP2_HOOD = r'''#@title 🔧 ⟦hood.title⟧: ⟦hood.step2⟧ { display-mode: "form" }
print(wir.tokenize("子曰：「學而時習之，不亦說乎？」"))
print(wir.tokenize("What makes a true friend?"))
print()
wir.show_source(wir.tokenize, wir.BM25)
'''

STEP3 = r'''#@title ⟦step3.run_title⟧ { display-mode: "form" }
⟦var.test_query⟧ = "友"  #@param ["友", "朋友", "益者三友", "ملك", "صديق", "دوست", "經", "经", "学", "學"] {allow-input: true}
⟦var.bigrams⟧ = False  #@param {type:"boolean"}
⟦var.normalize_arabic⟧ = False  #@param {type:"boolean"}
⟦var.unify_variants⟧ = False  #@param {type:"boolean"}
wir.step3_fix(⟦var.test_query⟧, ⟦var.bigrams⟧, ⟦var.normalize_arabic⟧, ⟦var.unify_variants⟧)
'''

STEP3_HOOD = r'''#@title 🔧 ⟦hood.title⟧: ⟦hood.step3⟧ { display-mode: "form" }
for text in ["益者三友", "ملك", "پسندیده‌تر", "經 经 学 學 説"]:
    print(repr(text))
    print("   ⟦hood.off⟧ ", wir.tokenize(text))
    print("   ⟦hood.on⟧  ", wir.tokenize(text, bigrams=True, normalize_arabic=True, unify_variants=True))
print()
wir.show_source(wir.normalize)
'''

STEP4A = r'''#@title ⟦step4.translate_title⟧ { display-mode: "form" }
⟦var.question⟧ = ""  #@param {type:"string"}
# ⟦step4.translate_comment⟧
wir.step4_translate(⟦var.question⟧)
'''

STEP4B = r'''#@title ⟦step4.search_title⟧ { display-mode: "form" }
⟦var.zh_terms⟧ = ""  #@param {type:"string"}
⟦var.ar_terms⟧ = ""  #@param {type:"string"}
⟦var.fa_terms⟧ = ""  #@param {type:"string"}
# ⟦step4.search_comment⟧
wir.step4_search(⟦var.zh_terms⟧, ⟦var.ar_terms⟧, ⟦var.fa_terms⟧)
'''

STEP4_HOOD = r'''#@title 🔧 ⟦hood.title⟧: ⟦hood.step4⟧ { display-mode: "form" }
import json
print("POST", wir.OPENROUTER_URL)
print(json.dumps({"model": wir.MODEL, "temperature": 0, "response_format": {"type": "json_object"},
                  "messages": [{"role": "system", "content": wir.PROMPT_TRANSLATE},
                               {"role": "user", "content": f"Question: {wir.S.query}"}]},
                 ensure_ascii=False, indent=2))
print()
wir.show_source(wir.multi_query_search)
'''

STEP5 = r'''#@title ⟦step5.run_title⟧ { display-mode: "form" }
⟦var.question⟧ = ""  #@param {type:"string"}
# ⟦step5.run_comment⟧
wir.step5_embed(⟦var.question⟧)
'''

STEP5_HOOD = r'''#@title 🔧 ⟦hood.title⟧: ⟦hood.step5⟧ { display-mode: "form" }
if wir.S.qvec is not None:
    print("⟦hood.vector⟧", wir.S.qvec.shape, wir.S.qvec[:8].round(3), "…")
    print("⟦hood.matrix⟧", wir.S.emb.shape)
    print()
wir.show_source(wir.embed_query, wir.vector_search)
'''

STEP6A = r'''#@title ⟦step6.cards_title⟧ { display-mode: "form" }
⟦var.show_gists⟧ = True  #@param {type:"boolean"}
wir.step6_cards(⟦var.show_gists⟧)
'''

STEP6B = r'''#@title ⟦step6.judge_title⟧ { display-mode: "form" }
⟦var.relevant⟧ = ""  #@param {type:"string"}
# ⟦step6.judge_comment⟧
wir.step6_judge(⟦var.relevant⟧)
'''

STEP6_HOOD = r'''#@title 🔧 ⟦hood.title⟧: ⟦hood.step6⟧ { display-mode: "form" }
print(wir.PROMPT_GIST)
print("-" * 60)
print(wir.PROMPT_JUDGE)
print("-" * 60)
wir.show_source(wir._precision)
'''

STEP7 = r'''#@title ⟦step7.run_title⟧ { display-mode: "form" }
⟦var.mark_more⟧ = ""  #@param {type:"string"}
# ⟦step7.run_comment⟧
wir.step7_feedback(⟦var.mark_more⟧)
'''

STEP7_HOOD = r'''#@title 🔧 ⟦hood.title⟧: ⟦hood.step7⟧ { display-mode: "form" }
wir.show_source(wir.rocchio)
'''

STEP8 = r'''#@title ⟦step8.run_title⟧ { display-mode: "form" }
⟦var.keep⟧ = ""  #@param {type:"string"}
⟦var.save_to_drive⟧ = False  #@param {type:"boolean"}
# ⟦step8.run_comment⟧
wir.step8_basket(⟦var.keep⟧, ⟦var.save_to_drive⟧)
'''

APPENDIX_REBUILD = r'''#@title ⟦appendix.rebuild_title⟧ { display-mode: "form" }
# ⟦appendix.rebuild_comment⟧
import urllib.request, importlib, sys, os
urllib.request.urlretrieve(f"{REPO_RAW}/build_corpus.py", "build_corpus.py")
sys.path.insert(0, os.getcwd())
import build_corpus as bc
importlib.reload(bc)
title = "論語/泰伯第八"
html_text, revid, _ = bc.fetch_page(bc.ANALECTS_HOST, title)
live_passages = {p["id"]: p for p in bc.parse_analects(html_text, title, revid)}
frozen = wir.S.by_id["analects-08-09"]
print("⟦appendix.live⟧ ", live_passages["analects-08-09"]["text"], f"(rev {revid})")
print("⟦appendix.frozen⟧", frozen["text"], f"(rev {frozen['revision_id']})")
print("⟦appendix.same⟧" if live_passages["analects-08-09"]["text"] == frozen["text"] else "⟦appendix.differs⟧")
'''

APPENDIX_DRIVE = r'''#@title ⟦appendix.drive_title⟧ { display-mode: "form" }
⟦var.drive_folder⟧ = "/content/drive/MyDrive/IR_workshop_files"  #@param {type:"string"}
# ⟦appendix.drive_comment⟧
import os, shutil, sys, importlib
from google.colab import drive
drive.mount("/content/drive")
os.makedirs("data", exist_ok=True)
for f in REQUIRED + OPTIONAL:
    src = os.path.join(⟦var.drive_folder⟧, f)
    if os.path.exists(src):
        shutil.copy(src, f)
        print("✅", f)
    else:
        print("—", f)
sys.path.insert(0, os.getcwd())
import workshop_ir as wir
importlib.reload(wir)
wir.setup(LANG)
wir.start_model_loading()
wir.say("rt.setup_ok", "ok", n=len(wir.S.corpus))
'''

CELLS = [
    ("md", "md.title"),
    ("header", 0, 5, []),
    ("md", "md.step0"),
    ("code", SETUP),
    ("code", KEY),
    ("md", "md.step0_after"),

    ("header", 1, 4, []),
    ("md", "md.step1"),
    ("code", STEP1_OVERVIEW),
    ("md", "md.step1_codepoints"),
    ("code", STEP1_CODEPOINTS),
    ("md", "md.step1_loop"),
    ("code", STEP1_GUESS),

    ("header", 2, 4, [1]),
    ("md", "md.step2"),
    ("code", STEP2),
    ("code", STEP2_HOOD),
    ("md", "md.step2_loop"),

    ("header", 3, 5, [2]),
    ("md", "md.step3"),
    ("code", STEP3),
    ("code", STEP3_HOOD),
    ("md", "md.step3_loop"),

    ("header", 4, 6, [1, 6]),
    ("md", "md.step4"),
    ("code", STEP4A),
    ("md", "md.step4_audit"),
    ("code", STEP4B),
    ("code", STEP4_HOOD),
    ("md", "md.step4_loop"),

    ("header", 5, 5, [1]),
    ("md", "md.step5"),
    ("code", STEP5),
    ("code", STEP5_HOOD),
    ("md", "md.step5_loop"),

    ("header", 6, 7, [4, 6]),
    ("md", "md.step6"),
    ("code", STEP6A),
    ("md", "md.step6_judge"),
    ("code", STEP6B),
    ("code", STEP6_HOOD),
    ("md", "md.step6_loop"),

    ("header", 7, 5, [3]),
    ("md", "md.step7"),
    ("code", STEP7),
    ("code", STEP7_HOOD),
    ("md", "md.step7_loop"),

    ("header", 8, 3, [5]),
    ("md", "md.step8"),
    ("code", STEP8),
    ("md", "md.step8_after"),

    ("md", "md.debrief"),
    ("md", "md.appendix"),
    ("code", APPENDIX_REBUILD),
    ("md", "md.appendix_drive"),
    ("code", APPENDIX_DRIVE),
]
