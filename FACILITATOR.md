# Facilitator sheet: cross-lingual IR exercise (45 min)

Notebooks: `IR_exercise_EN.ipynb` and `IR_exercise_JA.ipynb`. They have the same steps, cells and passage IDs, and differ only in language. The numbers below are from the frozen corpus (1,690 passages), so they should be the same on everyone's screen.

## Before the workshop

1. **Repository.** Set `github_repo` in `notebook_source/config.json`, run `python build_notebooks.py --check`, then push the whole folder to a **public** GitHub repo. Do not push `.cache/`, which `.gitignore` already excludes.
2. **Cached examples.** With a workshop key, run `OPENROUTER_API_KEY=sk-or-… python build_cached_examples.py` and push `data/cached_examples.json`. It costs a few cents. Without this file, participants whose key fails get no gists or LLM judgments.
3. **Test the model.** Run the key cell once in Colab. It should print `✅ Key works. Model: google/gemini-3.8-flash`. If OpenRouter retires that model, change `MODEL` at the top of `workshop_ir.py`, rerun step 2, and push.
4. **Drive mirror.** Copy `workshop_ir.py`, `data/` and `build_corpus.py` into the shared Drive folder `IR_workshop_files`. This is the fallback if GitHub is blocked.
5. **Links.** Share the two Colab links. Each notebook links to the other at the top.
   - `https://colab.research.google.com/github/<repo>/blob/main/IR_exercise_EN.ipynb`
   - `…/IR_exercise_JA.ipynb`

**Cost.** One participant uses about 5–8 calls, roughly US$0.02–0.05 of the $20 five-day limit on each key.

## Run of show and what to expect

| Step | Time | What participants should see | Say / point to |
|---|---|---|---|
| 0 Setup | 0:00–0:05 | `✅ Ready: 1690 passages loaded`, then `✅ Key works` | Key failures are fine; they continue on cached output. |
| 1 Corpus | 0:05–0:09 | Table: Analects 501 · Faju jing 438 · Kalīla 448 · Gulistān 303. Code points `ك` U+0643 and `ک` U+06A9. | Same look, different numbers. Everyone picks a guess. |
| 2 Exact words | 0:09–0:13 | **0 results** for every English/Japanese question. `友` also gives 0. | Each Chinese passage is one giant "word". |
| 3 Fix the index | 0:13–0:18 | See the table below. | 子曰 occurs in 385 of the 501 Analects passages: pairs bring noise. |
| 4 LLM query translation | 0:18–0:24 | Terms in three languages, then results from all four texts | Ask: did it write classical or modern Chinese? |
| 5 Embeddings | 0:24–0:29 | Side-by-side lists, little overlap | **Have people try the Japanese question too** (see below). |
| 6 Judge | 0:29–0:36 | 10 cards, precision@5 for each method, disagreements shaded red | How did you judge the Persian cards? You read the gist. |
| 7 Feedback | 0:36–0:41 | New list with ↑ new markers; the mix of texts shifts | You get more of what you reward. |
| 8 Basket | 0:41–0:44 | `✅ Saved n passages to reading_basket.json` | This file is the input for the MT session. |

**Step 3: hit counts per text** (Analects / Faju jing / Kalīla / Gulistān)

| Query | All off | Character pairs | + Arabic normalization | + Variant unification |
|---|---|---|---|---|
| `友` | 0/0/0/0 | 17/9/0/0 | same | same |
| `ملك` | 0/0/35/0 | 0/0/37/0 | **0/0/37/59** | same |
| `صديق` | 0/0/5/0 | 0/0/6/0 | 0/0/6/2 | same |
| `學` | 0/0/0/0 | 43/0/0/0 | same | **43/55/0/0** |
| `学` (Japanese form) | 0/0/0/0 | 0/55/0/0 | same | **43/55/0/0** |
| `益者三友` | 0/0/0/0 | 180/152/0/0 | same | same: single characters such as 者 match nearly everything |

**Step 5: the query language matters for embeddings.** With the model `multilingual-e5-small`:

| Question | Golden passage | Rank, English question | Rank, Japanese question |
|---|---|---|---|
| What makes a true friend? / 本当の友とは何か | Analects 16.4 | 749 | **1** |
| Should the common people be told why? / 民に理由を知らせるべきか | Analects 8.9 | 26 | **4** |

The Japanese questions share kanji (友, 民) with the Chinese texts, and the English questions pull in Gulistān VIII, the short maxims about friends and enemies. This is worth saying aloud: the "language-independent" search is not language-independent.

## Golden passages

| ID | Passage | Found by |
|---|---|---|
| `analects-08-09` | Analects 8.9 民可使由之，不可使知之 (Eric's slide 5) | Japanese "people" question in Step 5 (rank 4) |
| `analects-16-04` | Analects 16.4 益者三友… | Step 3 (`友`), Step 4, the Japanese "friend" question in Step 5 |
| `analects-13-18` | Analects 13.18 其父攘羊 | Step 4 with good Chinese terms (直, 隱, 證) |
| `gulistan-1-01` | Gulistān I.1 دروغی مصلحت‌آمیز… | Step 4 with the "lie" question (دروغ, راستی) |
| `kalila-07-001` | Kalīla, The Ring-Dove §1 (إخوان الصفاء) | Step 4 with the "friend" question |
| `kalila-05-001` | Kalīla, The Lion and the Ox §1 | Step 4 with the "lie" question (الكذوب) |

## Common problems

| Symptom | Fix |
|---|---|
| `❌ Some files could not be downloaded` | Run the setup cell again. If it still fails, use the Appendix cell **Load the files from Google Drive** (it needs the shared folder added to My Drive as a shortcut). |
| `NameError: name 'wir' is not defined` | The setup cell was not run, or the runtime restarted. Run Step 0 again. |
| `HTTP 401` | The key was mistyped or cut short. Paste it again. |
| `HTTP 402` | The key's $20 limit is used up. Continue on cached output and check the key on OpenRouter afterwards. |
| `HTTP 403/404` | The key is not allowed to use `MODEL`, or the model was retired. Check the model name in `workshop_ir.py`. |
| Step 5 shows ⏳ for a long time | The first model download takes 1–2 minutes. It began in Step 0. |
| Numbers not accepted in Step 6/7/8 | Use plain numbers in the range shown. Full-width digits (１, ２) also work. |
| A participant asks for their own question in Step 4 without a key | Cached output exists only for the three example questions. They can skip to Step 5. |

**Short on time.** Merge Steps 2 and 3 (demonstrate Step 2 on the projector), skip the second round in Step 7, and skip every 🔧 cell.
