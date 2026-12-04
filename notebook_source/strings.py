"""Every human-readable text in the two notebooks, in English and Japanese.

Keys:
    md.*    markdown cells
    step*.* form titles, comments and prompts inside code cells
    var.*   form field names (Colab shows the variable name as the field label; must be
            valid Python identifiers)
    opt.*   dropdown options (lists)
    hood.*  "Look under the hood" cells
    rt.*    runtime messages printed by workshop_ir.py (written to data/ui_strings.json;
            may contain {placeholders})

The Japanese is written as Japanese, not translated sentence by sentence: same content and
the same step structure, natural phrasing. A Japanese colleague reviews it before release.
EN glosses key terms in Japanese on first use; JA gives the English term in parentheses.
"""

STEP_TITLES = {
    0: {"en": "Setup", "ja": "準備"},
    1: {"en": "Meet the corpus", "ja": "コーパスを見てみる"},
    2: {"en": "Search the way computers first did: exact words", "ja": "昔ながらの検索：文字列の完全一致"},
    3: {"en": "Fix the index: tokenization and normalization", "ja": "索引を直す：トークン化と正規化"},
    4: {"en": "Let the LLM translate the query", "ja": "LLM に検索語を翻訳させる"},
    5: {"en": "Search by meaning: multilingual embeddings", "ja": "意味で探す：多言語埋め込み"},
    6: {"en": "Judge the results", "ja": "検索結果を判定する"},
    7: {"en": "Relevance feedback: let your judgments steer", "ja": "適合性フィードバック：判定で検索を導く"},
    8: {"en": "Build the reading basket", "ja": "精読リストをつくる"},
}

LOOPS = {
    1: {"en": "① reformulate", "ja": "① 検索語を言い換える"},
    2: {"en": "② fix the index", "ja": "② 索引を直す"},
    3: {"en": "③ relevance feedback", "ja": "③ 適合性フィードバック"},
    4: {"en": "④ measure", "ja": "④ 評価する"},
    5: {"en": "⑤ new questions", "ja": "⑤ 新たな問い"},
    6: {"en": "⑥ audit the LLM", "ja": "⑥ LLM を検証する"},
}

MINUTES = {"en": "min", "ja": "分"}
STEP_WORD = {"en": "Step", "ja": "ステップ"}
LOOP_WORD = {"en": "Loops", "ja": "ループ"}

EXAMPLE_QUERIES = [  # (en, ja); both are offered in both notebooks
    ("What makes a true friend?", "本当の友とは何か"),
    ("Is a lie ever better than the truth?", "嘘が真実より良いことはあるか"),
    ("Should the common people be told why?", "民に理由を知らせるべきか"),
]

S = {
    # ================================================================== title
    "md.title": {
        "en": """# Finding passages you cannot (yet) read
### A 45-minute exercise in cross-lingual search · Multilingual IR workshop

**日本語版はこちら → [IR_exercise_JA]({colab_ja})**

You will search four pre-modern texts in **Classical Chinese, Arabic and Persian** with questions written in **English or Japanese**. Along the way you will see where search breaks, and how each failure is fixed by closing a **feedback loop**. You finish with a **reading basket**: a few passages, with their sources, that you take into the machine-translation session.

**How this notebook works**
- Each step has one grey cell with a form. Click **▶** at its left edge to run it. You never need to edit code.
- Change a form field (a text box, a dropdown or a tick box), then run the cell again.
- Cells marked **🔧 Look under the hood** are optional. They show the real code for anyone curious.
- 🔁 boxes are short discussion questions for you and your neighbour.

**Key terms** (Japanese in brackets): query (検索語・クエリ) · index (索引) · tokenization (トークン化) · normalization (正規化) · relevance (適合性) · precision (適合率) · embedding (埋め込み) · relevance feedback (適合性フィードバック)

*Corpus: Wikisource (public-domain texts, transcriptions CC BY-SA 4.0). LLM: Gemini via OpenRouter.*""",
        "ja": """# まだ読めないテキストを探す
### 言語をまたぐ検索の演習（45分）· 多言語情報検索ワークショップ

**English version → [IR_exercise_EN]({colab_en})**

この演習では、**漢文・アラビア語・ペルシア語**で書かれた四つの古典テキストを、**日本語か英語**の問いで検索します。どこで検索がうまくいかなくなるのか、そしてその失敗が**フィードバック・ループ**によってどう改善されるのかを、実際に手を動かして確かめます。最後に、出典つきの数節を集めた**精読リスト**をつくり、次の機械翻訳のセッションに持っていきます。

**このノートブックの使い方**
- 各ステップには、フォームのついた灰色のセルが一つあります。左端の **▶** をクリックすると実行されます。コードを書き換える必要はありません。
- フォームの入力欄・プルダウン・チェックボックスを変えたら、もう一度セルを実行してください。
- **🔧 しくみをのぞく** と書かれたセルは任意です。興味のある方向けに、実際のコードを表示します。
- 🔁 の囲みは、隣の人と話し合うための短い問いです。

**主な用語**（括弧内は英語）：検索語・クエリ (query)・索引 (index)・トークン化 (tokenization)・正規化 (normalization)・適合性 (relevance)・適合率 (precision)・埋め込み (embedding)・適合性フィードバック (relevance feedback)

*コーパス：ウィキソース（本文はパブリックドメイン、翻刻は CC BY-SA 4.0）。LLM：OpenRouter 経由の Gemini。*""",
    },

    # ================================================================== step 0
    "md.step0": {
        "en": """**What is Colab?** This notebook runs on one of Google's computers, not on yours. Nothing is installed on your laptop.

1. Run **Set up the exercise** below. It downloads the texts and prepares the search engine (about 1 minute). A language model for Step 5 keeps downloading in the background.
2. Run **Enter your API key**. A box appears: paste the OpenRouter key from the workshop email (it starts with `sk-or-`) and press Enter. The key is used only while this notebook is open. It is never saved in the notebook or in your Drive.

*Advanced: if you have stored the key as a Colab secret named `OPENROUTER_API_KEY` (🔑 icon on the left), it is used automatically.*""",
        "ja": """**Colab とは？** このノートブックは、皆さんのパソコンではなく Google のコンピューター上で動きます。手元のパソコンには何もインストールされません。

1. 下の **演習の準備** を実行してください。テキストをダウンロードし、検索エンジンを準備します（1分ほど）。ステップ5で使う言語モデルは、その後も裏で読み込みを続けます。
2. 次に **API キーの入力** を実行します。入力欄が表示されたら、ワークショップのメールで届いた OpenRouter のキー（`sk-or-` で始まるもの）を貼りつけて Enter を押してください。キーはこのノートブックを開いている間だけ使われ、ノートブックやドライブに保存されることはありません。

*上級者向け：キーを `OPENROUTER_API_KEY` という名前で Colab のシークレット（左側の🔑アイコン）に登録してあれば、自動的に使われます。*""",
    },
    "step0.setup_title": {"en": "Set up the exercise", "ja": "演習の準備"},
    "step0.setup_comment": {"en": "Downloads the corpus and the search engine, then loads them.",
                            "ja": "コーパスと検索エンジンをダウンロードして読み込みます。"},
    "step0.download_failed": {
        "en": "❌ Some files could not be downloaded. Check the internet connection and run this cell again. "
              "If it still fails, use the Appendix cell 'Load the files from Google Drive' at the end, or ask a facilitator:",
        "ja": "❌ 一部のファイルをダウンロードできませんでした。接続を確認して、このセルをもう一度実行してください。"
              "それでも失敗する場合は、最後の付録にある「Google ドライブからファイルを読み込む」を使うか、スタッフに声をかけてください。",
    },
    "step0.installing": {"en": "Installing sentence-transformers (one time)…", "ja": "sentence-transformers をインストールしています（初回のみ）…"},
    "step0.key_title": {"en": "Enter your API key", "ja": "API キーの入力"},
    "step0.key_comment": {"en": "The key is kept in memory only, never written into the notebook.",
                          "ja": "キーはメモリ上にだけ置かれ、ノートブックには書き込まれません。"},
    "step0.key_prompt": {"en": "Paste your OpenRouter key (sk-or-…) and press Enter: ",
                         "ja": "OpenRouter のキー（sk-or-…）を貼りつけて Enter を押してください："},
    "md.step0_after": {
        "en": """**If the key does not work, keep going.** Steps 1–3 and 5 need no key. Steps 4 and 6 then show saved example output, marked **⚠ example, not live**.""",
        "ja": """**キーがうまく動かなくても、そのまま先に進んでください。** ステップ1〜3と5はキーなしで動きます。ステップ4と6では、保存済みの出力例が **⚠ 出力例（ライブではありません）** という表示つきで出てきます。""",
    },

    # ================================================================== step 1
    "md.step1": {
        "en": """Four texts on one theme: **rulers, advisors, friendship and truthfulness**. They are also connected historically. *Kalīla wa-Dimna* is the Arabic version (through Middle Persian) of the Sanskrit *Pañcatantra*. The *Faju jing* is the Chinese translation of the Indian Buddhist *Dharmapada*. Saʿdī's *Gulistān* quotes Arabic inside Persian.

Run the cell to see how many passages each text has, and one random passage from each.""",
        "ja": """テーマを共有する四つのテキストです。共通するのは**君主・臣下・友情・誠実さ**。歴史的にもつながりがあります。『カリーラとディムナ』はサンスクリットの『パンチャタントラ』が中世ペルシア語を経てアラビア語になったもの、『法句経』はインド仏教の『ダンマパダ』の漢訳です。サアディーの『ゴレスターン（薔薇園）』では、ペルシア語の文中にアラビア語が引用されます。

セルを実行すると、各テキストの節（パッセージ）の数と、それぞれからランダムに選んだ一節が表示されます。""",
    },
    "step1.overview_title": {"en": "Show the corpus", "ja": "コーパスを表示"},
    "md.step1_codepoints": {
        "en": """**What the computer sees.** To a computer, text is a sequence of numbered characters (Unicode code points). Type a word and compare the numbers. The example contains `ملك` (king) typed twice, first with the Arabic letter kāf and then with the Persian one. They look almost the same on screen.""",
        "ja": """**コンピューターには何が見えているか。** コンピューターにとって文章は、番号のついた文字（Unicode のコードポイント）の並びにすぎません。単語を入力して番号を比べてみましょう。例には「王」を意味する `ملك` が二回入っています。一つめはアラビア語のカーフ、二つめはペルシア語のカーフで書かれています。画面上ではほとんど同じに見えます。""",
    },
    "step1.codepoints_title": {"en": "What the computer sees", "ja": "コンピューターに見えているもの"},
    "md.step1_loop": {
        "en": """> 🔁 **Before you search:** which of the four texts do you expect to answer *"What makes a true friend?"* Pick your guess. We check it in Step 7.""",
        "ja": """> 🔁 **検索の前に：**「本当の友とは何か」という問いに答えてくれそうなのは、四つのうちどのテキストだと思いますか。予想を選んでおいてください。ステップ7で答え合わせをします。""",
    },
    "step1.guess_title": {"en": "My guess", "ja": "私の予想"},
    "opt.guess_list": {
        "en": ["Analects", "Faju jing", "Kalīla wa-Dimna", "Gulistān", "several of them", "none of them"],
        "ja": ["論語", "法句経", "カリーラとディムナ", "ゴレスターン", "複数のテキスト", "どれも答えない"],
    },

    # ================================================================== step 2
    "md.step2": {
        "en": """Pick a question, or type your own in the same box. The search engine is **BM25**, the classic keyword ranking. It splits text at spaces and looks for passages that contain the same words.

**Look for:** how many results do you get for an English or Japanese question? Then try a single Chinese character such as `友`.""",
        "ja": """問いを選ぶか、同じ欄に自分で入力してください。検索エンジンは、キーワード検索の定番である **BM25** です。文章を空白で区切り、同じ語を含む節を探します。

**注目点：** 日本語や英語の問いでは、何件ヒットするでしょうか。次に `友` のような漢字一字で試してみてください。""",
    },
    "step2.run_title": {"en": "Search with exact words", "ja": "完全一致で検索"},
    "md.step2_loop": {
        "en": """**Why:** keyword search only finds strings that are actually in the text. A different language means no shared strings. And because Chinese has no spaces, each Chinese sentence becomes one giant "word", so even `友` finds almost nothing.

> 🔁 **Loop ①:** what would you change, the **query** or the **index**?""",
        "ja": """**なぜ：** キーワード検索は、テキストに実際に含まれている文字列しか見つけられません。言語が違えば、共通する文字列はありません。しかも漢文には空白がないため、一文がまるごと一つの巨大な「単語」になってしまい、`友` でもほとんど見つかりません。

> 🔁 **ループ①：** 変えるべきなのは**検索語**でしょうか、それとも**索引**でしょうか。""",
    },

    # ================================================================== step 3
    "md.step3": {
        "en": """Now play the developer. Each tick box changes how the **index** "sees" the text. Run the cell after every change and compare the hit counts (before = all boxes off).

- **Split Chinese into characters and character pairs** (bigrams): 益者三友 → 益, 者, 三, 友, 益者, 者三, 三友
- **Normalize Arabic/Persian letters**: Arabic ك/ي → Persian ک/ی, and remove vowel marks, tatweel (ـ) and the invisible ZWNJ
- **Unify character variants**: 經 = 经 = 経, 學 = 学 (traditional, simplified and Japanese forms)

**Try:**
- `友` with character pairs off, then on.
- `ملك` with normalization off, then on. (The Gulistān writes ملک with the Persian kāf.)
- `学` or `學` with character pairs on, then also unify the variants. (Here the Analects is in traditional characters and the Faju jing in simplified ones, and Japanese 学 is the simplified form.)""",
        "ja": """今度は開発者の立場に立ってみましょう。チェックボックスはそれぞれ、**索引**がテキストをどう「見る」かを変えます。チェックを変えるたびにセルを実行して、ヒット件数を比べてください（「変更前」はすべてオフの状態です）。

- **漢字を一字ずつ・二字ずつに分ける**（バイグラム）：益者三友 → 益、者、三、友、益者、者三、三友
- **アラビア文字を正規化する**：アラビア語の ك・ي をペルシア語の ک・ی にそろえ、母音記号・タトウィール（ـ）・目に見えない ZWNJ を取り除く
- **字体を統一する**：經＝经＝経、學＝学（繁体字・簡体字・日本の新字体）

**試してみましょう：**
- `友` を、一字・二字の分割をオフにして、次にオンにして。
- `ملك` を、正規化をオフにして、次にオンにして。（『ゴレスターン』ではペルシア語のカーフで ملک と書かれています。）
- `学` や `學` を、一字・二字の分割をオンにしたうえで、字体の統一もオンにして。（ここでの『論語』は繁体字、『法句経』は簡体字です。日本の「学」は簡体字と同じ形です。）""",
    },
    "step3.run_title": {"en": "Search with a better index", "ja": "索引を直して検索"},
    "md.step3_loop": {
        "en": """**Why:** before meaning even comes in, retrieval depends on decisions about what counts as "the same character" and what counts as "a word". Editors make the same decisions about variant readings and orthography.

> 🔁 **Loop ②:** turning these on found more. Did it also find anything **wrong**? (Look at pairs like 子曰, which occurs in almost every saying of the Analects.)""",
        "ja": """**なぜ：** 意味を考える以前の段階で、検索は「何を同じ文字とみなすか」「何を一語とみなすか」という判断に左右されます。これは、校訂者が異読や表記の統一について下している判断と同じ種類のものです。

> 🔁 **ループ②：** オンにすると見つかる件数は増えました。では、**関係のないもの**まで拾っていませんか。（たとえば『論語』のほぼすべての章に出てくる「子曰」のような二字に注目してみてください。）""",
    },

    # ================================================================== step 4
    "md.step4": {
        "en": """*Needs the API key.* Run the first cell with your question from Step 2 (or type a new one). Gemini rewrites it as search terms in **Classical Chinese, Classical Arabic and Persian**. You see the terms **before** anything is searched.""",
        "ja": """*API キーが必要です。* 最初のセルを、ステップ2の問いのまま（または新しい問いを入れて）実行してください。Gemini が問いを**漢文・古典アラビア語・ペルシア語**の検索語に書き換えます。検索を始める**前に**、その検索語が表示されます。""",
    },
    "step4.translate_title": {"en": "Translate the question into search terms", "ja": "問いを検索語に翻訳"},
    "step4.translate_comment": {"en": "Leave empty to reuse your question from Step 2.",
                                "ja": "空欄のままにすると、ステップ2の問いをそのまま使います。"},
    "md.step4_audit": {
        "en": """**Audit before you search (Loop ⑥).**
- Did it write *modern* Chinese (朋友, 真正) instead of classical (友, 信)?
- Did it use Arabic letters for Persian (ك instead of ک)?

If you read kanbun, you can **replace the Chinese terms** with your own in the field below (separate them with spaces or commas). Leave a field empty to keep the generated terms. Then run the search. It uses every fix from Step 3.""",
        "ja": """**検索する前に検証しましょう（ループ⑥）。**
- 古典の語（友、信）ではなく、*現代*中国語（朋友、真正）になっていませんか。
- ペルシア語なのにアラビア語の文字（ک ではなく ك）が使われていませんか。

漢文が読める方は、下の欄で**漢文の検索語を自分の言葉に差し替える**ことができます（空白か読点で区切ってください）。空欄のままなら、生成された検索語がそのまま使われます。そのうえで検索を実行してください。ステップ3の修正はすべてオンになっています。""",
    },
    "step4.search_title": {"en": "Search with the translated terms", "ja": "翻訳した検索語で検索"},
    "step4.search_comment": {"en": "Empty fields keep the generated terms.",
                             "ja": "空欄の言語は、生成された検索語をそのまま使います。"},
    "md.step4_loop": {
        "en": """**Why:** translating the query turns a cross-lingual search back into a same-language search. Its quality depends on the LLM knowing a *historical* register, which is exactly the low-resource problem from the MT slides.

> 🔁 **Loop ① + ⑥:** did your edits to the Chinese terms change the results? Who was the better query writer, you or the LLM?""",
        "ja": """**なぜ：** 検索語を翻訳すれば、言語をまたぐ検索は同じ言語どうしの検索に戻ります。ただし、その質は LLM が*歴史的な*文体をどれだけ知っているかにかかっています。これはまさに、機械翻訳のスライドで扱う「資料の少ない言語」の問題です。

> 🔁 **ループ①＋⑥：** 漢文の検索語を書き換えたら、結果は変わりましたか。よい検索語を書けたのは、あなたと LLM のどちらでしょう。""",
    },

    # ================================================================== step 5
    "md.step5": {
        "en": """*No key needed.* Same question, **no translation**. A multilingual model (`multilingual-e5-small`, running here in Colab) turns your question and every passage into a list of numbers (an **embedding**, 埋め込み), and finds the passages whose numbers are closest. The table puts this list next to the Step 4 list. Passages found by both are shaded green.""",
        "ja": """*キーは不要です。* 同じ問いを、**翻訳せずに**そのまま使います。多言語モデル（`multilingual-e5-small`。この Colab 上で動いています）が、問いとすべての節を数値の列（**埋め込み** (embedding)）に変換し、数値が最も近い節を探します。表では、この結果がステップ4の結果と並べて示されます。両方で見つかった節は緑色になっています。""",
    },
    "step5.run_title": {"en": "Search by meaning", "ja": "意味で検索"},
    "step5.run_comment": {"en": "Leave empty to reuse your question. Try it in both English and Japanese.",
                          "ja": "空欄なら同じ問いを使います。日本語と英語の両方で試してみてください。"},
    "md.step5_loop": {
        "en": """**Why:** embeddings match meaning across languages with no shared words. **But** the model was trained mostly on modern languages. Are the Classical Chinese results really about your question, or do they just share a surface topic? And unlike BM25, an embedding cannot tell you *why* something matched.

> 🔁 **Loop ④ (preview):** which list would you rather read, and why?""",
        "ja": """**なぜ：** 埋め込みを使えば、共通する語がなくても、言語をまたいで意味の近いものが見つかります。**ただし**、このモデルが学習したのは主に現代語です。漢文の結果は本当に問いに答えていますか。それとも話題が表面的に似ているだけでしょうか。また BM25 と違って、埋め込みは*なぜ*その節が選ばれたのかを示してくれません。

> 🔁 **ループ④（予告）：** 二つのリストのうち、どちらを読みたいですか。それはなぜですか。""",
    },

    # ================================================================== step 6
    "md.step6": {
        "en": """The top 5 from each system become ten numbered cards (the source of each card is shown in brackets). With **Show gists** ticked, each card gets a one-line **machine gist** in English and Japanese. A gist is not a translation: it is just enough to decide whether to read on.""",
        "ja": """二つの検索方法の上位5件ずつを、番号つきの10枚のカードにまとめます（カードの括弧内は、どちらの方法で見つかったかを示します）。**要旨を表示** にチェックを入れると、各カードに日本語と英語の一行の**機械による要旨**がつきます。要旨は翻訳ではありません。読む価値があるかどうかを判断するための手がかりです。""",
    },
    "step6.cards_title": {"en": "Show the result cards", "ja": "結果カードを表示"},
    "md.step6_judge": {
        "en": """**Your turn to judge.** Type the numbers of the cards that are **relevant** (適合する) to your question, e.g. `1, 4, 7`, then run. Leave it empty if none are. Gemini then judges the same ten cards, and you see:
- **precision@5** (適合率) for each system: how many of its top 5 were relevant
- where you and the LLM **disagree** (shaded red)""",
        "ja": """**今度はあなたが判定する番です。** 問いに**適合する** (relevant) カードの番号を `1, 4, 7` のように入力して実行してください。一つもなければ空欄のままで構いません。続いて Gemini が同じ10枚を判定し、次のものが表示されます。
- 二つの方法それぞれの **適合率@5** (precision@5)：上位5件のうち、いくつが適合していたか
- あなたと LLM の判定が**食い違った**カード（赤色）""",
    },
    "step6.judge_title": {"en": "Judge the cards", "ja": "カードを判定"},
    "step6.judge_comment": {"en": "Card numbers, separated by commas or spaces.",
                            "ja": "カードの番号を、読点か空白で区切って入力します。"},
    "md.step6_loop": {
        "en": """**Why:** relevance is a human judgment that a system can only approximate. Notice also how you judged the Arabic and Persian cards: most of us had to rely on the machine gist. We were already trusting machine translation to decide what to read. Keep that in mind for the next session.

> 🔁 **Loop ⑥:** where did you and the LLM disagree? Who was right, and how would you know?""",
        "ja": """**なぜ：** 適合しているかどうかは人間の判断であり、システムはそれを近似することしかできません。アラビア語やペルシア語のカードを、どうやって判定したかも振り返ってみてください。多くの人は機械の要旨に頼るしかなかったはずです。つまり私たちはすでに、何を読むかの判断を機械翻訳に任せていたことになります。このことは次のセッションでも意識しておいてください。

> 🔁 **ループ⑥：** あなたと LLM の判定はどこで食い違いましたか。正しかったのはどちらでしょう。それはどうすればわかりますか。""",
    },

    # ================================================================== step 7
    "md.step7": {
        "en": """Run the cell. The search moves your question **toward** the cards you marked relevant and **away from** the others (the Rocchio method), then searches again by meaning. **↑ new** marks passages that were not in the Step 5 list.

To go one round further, type the numbers of more relevant passages **from the new list** and run again.""",
        "ja": """セルを実行してください。問いを、適合とした節の**方へ**寄せ、それ以外の節**から**遠ざけたうえで（ロッキオ法）、もう一度意味で検索します。**↑ 新規** は、ステップ5のリストになかった節です。

もう一巡したい場合は、**新しいリストの中から**適合する節の番号を入力して、もう一度実行してください。""",
    },
    "step7.run_title": {"en": "Search again using your judgments", "ja": "判定を使って再検索"},
    "step7.run_comment": {"en": "First run: leave empty. Next rounds: numbers from the new list.",
                          "ja": "1回目は空欄のまま。2回目以降は新しいリストの番号を入力します。"},
    "md.step7_loop": {
        "en": """**Why:** this is the loop behind "more like this" buttons and recommender systems. It amplifies whatever you reward, including your biases. If you mark only Chinese passages relevant, you get more Chinese passages. Compare the texts in the new list with your guess from Step 1.

> 🔁 **Loop ③:** what would happen if you marked a wrong passage as relevant?""",
        "ja": """**なぜ：** これは「似たものを表示」ボタンや推薦システムの背後で回っているループです。評価したものは何でも増幅されます。あなたの偏りも例外ではありません。漢文の節だけを適合とすれば、漢文の節ばかりが返ってきます。新しいリストに出てきたテキストを、ステップ1の予想と比べてみましょう。

> 🔁 **ループ③：** 関係のない節を誤って適合としたら、どうなるでしょうか。""",
    },

    # ================================================================== step 8
    "md.step8": {
        "en": """Run the cell once with the field empty to see every passage you have met in Steps 6 and 7, numbered. Then type the numbers of **up to 5** passages you want to read properly, and run again. The notebook saves `reading_basket.json` (and a `.csv` copy) and offers it as a download. Tick **save to Drive** to also keep a copy in *My Drive / IR_workshop*.""",
        "ja": """まず欄を空にしたまま一度実行すると、ステップ6と7で出会った節が番号つきで一覧になります。そのなかから、きちんと読みたい節を**最大5つ**選んで番号を入力し、もう一度実行してください。`reading_basket.json`（と `.csv` 形式のコピー）が保存され、ダウンロードできます。**ドライブにも保存** にチェックを入れると、「マイドライブ / IR_workshop」にもコピーが残ります。""",
    },
    "step8.run_title": {"en": "Build the reading basket", "ja": "精読リストをつくる"},
    "step8.run_comment": {"en": "Empty: show the list. Numbers: save those passages.",
                          "ja": "空欄なら一覧を表示し、番号を入れるとその節を保存します。"},
    "md.step8_after": {
        "en": """Each passage in the basket carries its **provenance**: edition and page, the exact Wikisource revision, the licence, your query, the method that found it, its rank, and both judgments (yours and the LLM's). The machine-translation session starts from **these exact passages**, so every translation can be traced back to its source and to the search that surfaced it.""",
        "ja": """精読リストの各節には**出典情報**がついています。底本とページ、ウィキソースの版番号、ライセンス、使った検索語、見つけた方法、順位、そしてあなたと LLM の両方の判定です。機械翻訳のセッションは**まさにこれらの節**から始まります。ですから、どの翻訳も、もとのテキストと、それを見つけた検索までさかのぼることができます。""",
    },

    # ================================================================== debrief + appendix
    "md.debrief": {
        "en": """## Debrief

> 🔁 **Which loop changed your results the most: rewriting the query, fixing the index, or marking relevance?**

You picked these passages partly by reading machine gists. **Next session: how far can we trust the full translation?**""",
        "ja": """## ふりかえり

> 🔁 **結果をいちばん大きく変えたのは、どのループでしたか。検索語の言い換えでしょうか、索引の修正でしょうか、それとも適合性の判定でしょうか。**

精読リストの節は、ある程度は機械の要旨を頼りに選んだものです。**次のセッションでは、全文の翻訳をどこまで信頼できるのかを考えます。**""",
    },
    "md.appendix": {
        "en": """---
## Appendix (optional)

**Rebuild a passage from Wikisource yourself.** The corpus was prepared in advance with `build_corpus.py`, pinned to fixed page revisions so that everyone sees the same text. This cell fetches Analects book 8 live from Wikisource with the same code and compares saying 8.9 with your copy.""",
        "ja": """---
## 付録（任意）

**ウィキソースから自分で一節を取り出してみる。** このコーパスは `build_corpus.py` で事前に作成したもので、全員が同じ本文を見られるよう、ページの版を固定してあります。このセルは同じコードで『論語』泰伯第八をウィキソースからその場で取得し、第8篇第9章をお手元のコピーと比べます。""",
    },
    "appendix.rebuild_title": {"en": "Fetch Analects 8.9 live from Wikisource", "ja": "論語 8.9 をウィキソースから取得"},
    "appendix.rebuild_comment": {"en": "Uses the same code that built the corpus.",
                                 "ja": "コーパスの作成に使ったものと同じコードを使います。"},
    "appendix.live": {"en": "Live from Wikisource:", "ja": "ウィキソース（現在）："},
    "appendix.frozen": {"en": "Your corpus copy:   ", "ja": "お手元のコーパス：  "},
    "appendix.same": {"en": "✅ Identical.", "ja": "✅ 一致しています。"},
    "appendix.differs": {"en": "ℹ️ The page has been edited since the corpus was built. That is why the corpus is pinned to a revision.",
                         "ja": "ℹ️ コーパスの作成後にページが編集されています。コーパスの版を固定しているのはこのためです。"},
    "md.appendix_drive": {
        "en": """**Load the files from Google Drive** (only if the setup cell could not download them). Open the shared workshop folder, choose *Organize → Add shortcut → My Drive*, then run this cell. Change the path if your shortcut has a different name.""",
        "ja": """**Google ドライブからファイルを読み込む**（準備のセルでダウンロードできなかった場合のみ）。ワークショップの共有フォルダを開き、「整理 → ショートカットを追加 → マイドライブ」を選んでから、このセルを実行してください。ショートカットの名前が違う場合は、パスを書き換えてください。""",
    },
    "appendix.drive_title": {"en": "Load the files from Google Drive", "ja": "Google ドライブからファイルを読み込む"},
    "appendix.drive_comment": {"en": "Asks for permission to read your Drive.",
                               "ja": "ドライブを読み取る許可を求められます。"},

    # ================================================================== form field names
    "var.word": {"en": "word", "ja": "調べる文字列"},
    "var.guess": {"en": "my_guess", "ja": "私の予想"},
    "var.query": {"en": "query", "ja": "検索語"},
    "var.test_query": {"en": "test_query", "ja": "検索語"},
    "var.bigrams": {"en": "split_chinese_into_character_pairs", "ja": "漢字を一字ずつ二字ずつに分ける"},
    "var.normalize_arabic": {"en": "normalize_arabic_persian_letters", "ja": "アラビア文字を正規化する"},
    "var.unify_variants": {"en": "unify_character_variants", "ja": "字体を統一する"},
    "var.question": {"en": "question", "ja": "問い"},
    "var.zh_terms": {"en": "my_chinese_terms", "ja": "漢文の検索語"},
    "var.ar_terms": {"en": "my_arabic_terms", "ja": "アラビア語の検索語"},
    "var.fa_terms": {"en": "my_persian_terms", "ja": "ペルシア語の検索語"},
    "var.show_gists": {"en": "show_gists", "ja": "要旨を表示"},
    "var.relevant": {"en": "relevant_cards", "ja": "適合するカード"},
    "var.mark_more": {"en": "more_relevant_from_new_list", "ja": "新しいリストで適合する番号"},
    "var.keep": {"en": "keep", "ja": "残す番号"},
    "var.save_to_drive": {"en": "save_to_drive", "ja": "ドライブにも保存"},
    "var.drive_folder": {"en": "drive_folder", "ja": "ドライブのフォルダ"},

    # ================================================================== under the hood
    "hood.title": {"en": "Look under the hood", "ja": "しくみをのぞく"},
    "hood.step2": {"en": "the tokenizer and BM25", "ja": "トークン化と BM25"},
    "hood.step3": {"en": "tokens before and after the fixes", "ja": "修正前後のトークン"},
    "hood.step4": {"en": "the request sent to Gemini", "ja": "Gemini に送るリクエスト"},
    "hood.step5": {"en": "vectors and similarity", "ja": "ベクトルと類似度"},
    "hood.step6": {"en": "the gist and judging prompts", "ja": "要旨と判定のプロンプト"},
    "hood.step7": {"en": "the Rocchio formula", "ja": "ロッキオ法の式"},
    "hood.off": {"en": "fixes off:", "ja": "修正なし："},
    "hood.on": {"en": "fixes on: ", "ja": "修正あり："},
    "hood.vector": {"en": "Your question as a vector:", "ja": "問いのベクトル："},
    "hood.matrix": {"en": "All passages (rows × dimensions):", "ja": "全節の行列（節数 × 次元数）："},

    # ================================================================== runtime messages (rt.*)
    "rt.setup_ok": {"en": "✅ Ready: {n} passages loaded. The embedding model keeps loading in the background.",
                    "ja": "✅ 準備完了：{n} 節を読み込みました。埋め込みモデルは裏で読み込みを続けています。"},
    "rt.model_wait": {"en": "⏳ Waiting for the embedding model to finish loading (first time only)…",
                      "ja": "⏳ 埋め込みモデルの読み込みが終わるのを待っています（初回のみ）…"},
    "rt.model_failed": {"en": "❌ The embedding model could not be loaded: {error}. Run the setup cell again, or ask a facilitator.",
                        "ja": "❌ 埋め込みモデルを読み込めませんでした：{error}。準備のセルをもう一度実行するか、スタッフに声をかけてください。"},
    "rt.key_empty": {"en": "⚠ No key entered. You can continue: Steps 4 and 6 will show example output.",
                     "ja": "⚠ キーが入力されていません。このまま進めて大丈夫です。ステップ4と6では出力例が表示されます。"},
    "rt.key_google": {"en": "❌ This looks like a Google AI Studio key (AIza…). This notebook needs the OpenRouter key from the workshop email (sk-or-…).",
                      "ja": "❌ これは Google AI Studio のキー（AIza…）のようです。このノートブックでは、ワークショップのメールで届いた OpenRouter のキー（sk-or-…）を使います。"},
    "rt.key_prefix": {"en": "❌ This does not look like an OpenRouter key. It should start with sk-or-. Check for extra spaces or a missing part.",
                      "ja": "❌ OpenRouter のキーではないようです。キーは sk-or- で始まります。余分な空白や、コピーし損ねた部分がないか確認してください。"},
    "rt.key_ok": {"en": "✅ Key works. Model: {model}", "ja": "✅ キーは有効です。モデル：{model}"},
    "rt.key_fallback": {"en": "You can continue without a working key: Steps 4 and 6 will show example output.",
                        "ja": "キーが使えなくても先に進めます。ステップ4と6では出力例が表示されます。"},
    "rt.err_400": {"en": "❌ The request was rejected (HTTP 400). Please tell a facilitator.",
                   "ja": "❌ リクエストが受けつけられませんでした（HTTP 400）。スタッフに知らせてください。"},
    "rt.err_401": {"en": "❌ The key is not valid (HTTP 401). Copy it again from the workshop email.",
                   "ja": "❌ キーが無効です（HTTP 401）。ワークショップのメールからもう一度コピーしてください。"},
    "rt.err_402": {"en": "❌ This key has used up its workshop spending limit (HTTP 402). Please tell a facilitator. You can continue with example output.",
                   "ja": "❌ このキーはワークショップの利用上限に達しています（HTTP 402）。スタッフに知らせてください。出力例を使ってそのまま進められます。"},
    "rt.err_403": {"en": "❌ The key is not allowed to use {model} (HTTP 403). Workshop keys only work with Gemini models. Please tell a facilitator.",
                   "ja": "❌ このキーでは {model} を使えません（HTTP 403）。ワークショップのキーは Gemini のモデル専用です。スタッフに知らせてください。"},
    "rt.err_404": {"en": "❌ The model {model} is not available (HTTP 404). Please tell a facilitator.",
                   "ja": "❌ モデル {model} が利用できません（HTTP 404）。スタッフに知らせてください。"},
    "rt.err_429": {"en": "⚠ Too many requests right now (HTTP 429). Wait a few seconds and run the cell again.",
                   "ja": "⚠ 現在リクエストが集中しています（HTTP 429）。数秒待ってから、もう一度セルを実行してください。"},
    "rt.err_timeout": {"en": "⚠ Gemini took too long to answer. Run the cell again.",
                       "ja": "⚠ Gemini の応答に時間がかかりすぎました。もう一度セルを実行してください。"},
    "rt.err_network": {"en": "❌ Could not reach OpenRouter. Check the internet connection and run the cell again.",
                       "ja": "❌ OpenRouter に接続できませんでした。インターネット接続を確認して、もう一度実行してください。"},
    "rt.err_json": {"en": "⚠ Gemini's answer could not be read. Run the cell again.",
                    "ja": "⚠ Gemini の回答を読み取れませんでした。もう一度セルを実行してください。"},
    "rt.err_other": {"en": "❌ Something went wrong with the request. Run the cell again, or tell a facilitator.",
                     "ja": "❌ リクエスト中に問題が起きました。もう一度実行するか、スタッフに知らせてください。"},
    "rt.example_banner": {"en": "⚠ <b>Example, not live.</b> This output was saved earlier with the same model, for this example question. Your own key was not used.",
                          "ja": "⚠ <b>出力例（ライブではありません）。</b>この例の問いについて、同じモデルで事前に保存しておいた出力です。あなたのキーは使われていません。"},
    "rt.example_short": {"en": "example", "ja": "出力例"},
    "rt.using_example": {"en": "Showing the saved example instead.", "ja": "代わりに保存済みの出力例を表示します。"},
    "rt.no_example": {"en": "⚠ Without a working key, example output exists only for the three example questions. Pick one of them in the dropdown, or skip to Step 5.",
                      "ja": "⚠ キーが使えない場合、出力例があるのはプルダウンの三つの例題だけです。例題を選ぶか、ステップ5に進んでください。"},
    "rt.query_tokens": {"en": "The search engine looks for these tokens: <code>{tokens}</code>",
                        "ja": "検索エンジンが探すトークン：<code>{tokens}</code>"},
    "rt.zero_hits": {"en": "🔍 <b>0 results.</b> No passage contains these exact strings.",
                     "ja": "🔍 <b>0件。</b>この文字列をそのまま含む節はありません。"},
    "rt.zero_hits_fix": {"en": "🔍 <b>0 results</b> with these settings. Try another tick box.",
                         "ja": "🔍 この設定では<b>0件</b>です。別のチェックボックスを試してみてください。"},
    "rt.n_hits": {"en": "🔍 {n} passages match. The top 10:", "ja": "🔍 {n} 節が一致しました。上位10件："},
    "rt.row_before": {"en": "before (all off)", "ja": "変更前（すべてオフ）"},
    "rt.row_after": {"en": "your settings", "ja": "現在の設定"},
    "rt.your_question": {"en": "Question: <b>{q}</b>", "ja": "問い：<b>{q}</b>"},
    "rt.edit_hint": {"en": "Check the terms, then run the next cell. You can replace any language's terms there.",
                     "ja": "検索語を確かめてから、次のセルを実行してください。そこで各言語の検索語を差し替えることもできます。"},
    "rt.run_4a_first": {"en": "⚠ Run the first cell of Step 4 first.", "ja": "⚠ 先にステップ4の最初のセルを実行してください。"},
    "rt.using_your_terms": {"en": "✏️ Using your {lang} terms: {terms}", "ja": "✏️ あなたの{lang}の検索語を使います：{terms}"},
    "rt.spread": {"en": "Where the results come from: {spread}", "ja": "結果の内訳：{spread}"},
    "rt.no_step4": {"en": "The Step 4 column is empty because Step 4 has not been run. That is fine: the cards in Step 6 will then come from this search only.",
                    "ja": "ステップ4を実行していないため、左の列は空です。問題ありません。その場合、ステップ6のカードはこの検索の結果だけでつくられます。"},
    "rt.overlap": {"en": "{n} passages appear in both lists (green).", "ja": "両方のリストに出てきた節：{n} 件（緑色）"},
    "rt.run_5_first": {"en": "⚠ Run Step 5 (and Step 4 if you can) first.", "ja": "⚠ 先にステップ5を（できればステップ4も）実行してください。"},
    "rt.gist_label": {"en": "Machine gist, not a translation", "ja": "機械による要旨（翻訳ではありません）"},
    "rt.no_gist": {"en": "No gist available for this passage.", "ja": "この節の要旨はありません。"},
    "rt.cards_hint": {"en": "Read the cards, decide which are relevant, then run the next cell.",
                      "ja": "カードを読んで、どれが適合するかを決めたら、次のセルを実行してください。"},
    "rt.run_6a_first": {"en": "⚠ Run 'Show the result cards' in Step 6 first.", "ja": "⚠ 先にステップ6の「結果カードを表示」を実行してください。"},
    "rt.bad_numbers": {"en": "❌ Please type numbers between 1 and {n}, e.g. 1, 4, 7.",
                       "ja": "❌ 1 から {n} までの番号を、1, 4, 7 のように入力してください。"},
    "rt.you_marked": {"en": "You marked as relevant: {nums}", "ja": "あなたが適合としたカード：{nums}"},
    "rt.p_at_5": {"en": "Precision@5: how many of each system's top 5 were relevant",
                  "ja": "適合率@5：各方法の上位5件のうち、適合していた数"},
    "rt.agreement": {"en": "You vs the LLM (disagreements in red)", "ja": "あなたと LLM の判定（食い違いは赤色）"},
    "rt.n_disagree": {"en": "You and the LLM disagree on {n} of the 10 cards.", "ja": "10枚のうち {n} 枚で、あなたと LLM の判定が食い違いました。"},
    "rt.no_llm_judgments": {"en": "No LLM judgments are available (no working key, and no saved example for this question).",
                            "ja": "LLM の判定はありません（キーが使えず、この問いの出力例もないため）。"},
    "rt.run_6b_first": {"en": "⚠ Judge the cards in Step 6 first.", "ja": "⚠ 先にステップ6でカードを判定してください。"},
    "rt.fb_need_relevant": {"en": "⚠ Relevance feedback needs at least one passage marked relevant. Go back to Step 6 and mark one.",
                            "ja": "⚠ 適合性フィードバックには、適合とした節が少なくとも一つ必要です。ステップ6に戻って選んでください。"},
    "rt.fb_round": {"en": "Round {n}: moved toward {rel} relevant and away from {nonrel} other passages.",
                    "ja": "{n} 回目：適合とした {rel} 節に近づけ、それ以外の {nonrel} 節から遠ざけました。"},
    "rt.fb_more_hint": {"en": "For another round, type the numbers of relevant passages from this list above and run again.",
                        "ja": "もう一巡するには、このリストで適合する節の番号を上の欄に入力して、もう一度実行してください。"},
    "rt.fb_repeat_hint": {"en": "Type numbers from the list above to run another round.",
                          "ja": "もう一巡するには、上のリストの番号を入力してください。"},
    "rt.new": {"en": "new", "ja": "新規"},
    "rt.guess_check": {"en": "Your guess in Step 1 was: <b>{guess}</b>. Does the new list agree?",
                       "ja": "ステップ1でのあなたの予想：<b>{guess}</b>。新しいリストと合っていますか。"},
    "rt.guess_saved": {"en": "Saved your guess: {guess}", "ja": "予想を記録しました：{guess}"},
    "rt.basket_hint": {"en": "Type the numbers of up to 5 passages in the field above and run the cell again.",
                       "ja": "上の欄に、残したい節の番号を最大5つ入力して、もう一度実行してください。"},
    "rt.basket_max": {"en": "⚠ Only the first 5 are kept.", "ja": "⚠ 最初の5つだけを残します。"},
    "rt.basket_saved": {"en": "✅ Saved {n} passages to reading_basket.json and reading_basket.csv. Bring them to the machine-translation session.",
                        "ja": "✅ {n} 節を reading_basket.json と reading_basket.csv に保存しました。機械翻訳のセッションで使います。"},
    "rt.drive_saved": {"en": "✅ Also saved to Google Drive: {path}", "ja": "✅ Google ドライブにも保存しました：{path}"},
    "rt.drive_failed": {"en": "❌ Could not save to Drive: {error}", "ja": "❌ ドライブに保存できませんでした：{error}"},
    "rt.download_hint": {"en": "If no download started, open the 📁 Files panel on the left and download reading_basket.json from there.",
                         "ja": "ダウンロードが始まらない場合は、左側の 📁（ファイル）パネルから reading_basket.json をダウンロードしてください。"},
    "rt.random_passages": {"en": "One random passage from each text (run again for others):",
                           "ja": "各テキストからランダムに選んだ一節（もう一度実行すると別の節が出ます）："},
    # table columns and names
    "rt.col_rank": {"en": "Rank", "ja": "順位"},
    "rt.col_ref": {"en": "Passage", "ja": "節"},
    "rt.col_text": {"en": "Text", "ja": "テキスト"},
    "rt.col_passage": {"en": "Original", "ja": "原文"},
    "rt.col_score": {"en": "Score", "ja": "スコア"},
    "rt.col_terms": {"en": "Matched", "ja": "一致した語"},
    "rt.col_language": {"en": "Language", "ja": "言語"},
    "rt.col_script": {"en": "Script", "ja": "文字"},
    "rt.col_count": {"en": "Passages", "ja": "節数"},
    "rt.col_source": {"en": "Source", "ja": "出典"},
    "rt.col_total": {"en": "Total", "ja": "合計"},
    "rt.col_char": {"en": "Character", "ja": "文字"},
    "rt.col_codepoint": {"en": "Code point", "ja": "コードポイント"},
    "rt.col_uname": {"en": "Unicode name", "ja": "Unicode の名前"},
    "rt.col_generated": {"en": "Search terms from Gemini", "ja": "Gemini が出した検索語"},
    "rt.col_bm25_llm": {"en": "Keywords + LLM translation (Step 4)", "ja": "キーワード＋LLM 翻訳（ステップ4）"},
    "rt.col_embed": {"en": "Embeddings (Step 5)", "ja": "埋め込み（ステップ5）"},
    "rt.col_system": {"en": "Method", "ja": "方法"},
    "rt.col_by_you": {"en": "judged by you", "ja": "あなたの判定"},
    "rt.col_by_llm": {"en": "judged by the LLM", "ja": "LLM の判定"},
    "rt.col_you": {"en": "You", "ja": "あなた"},
    "rt.col_reason": {"en": "LLM's reason", "ja": "LLM の理由"},
    "rt.src_bm25": {"en": "keywords + LLM", "ja": "キーワード＋LLM"},
    "rt.src_embed": {"en": "embeddings", "ja": "埋め込み"},
    "rt.work_analects": {"en": "Analects 論語", "ja": "論語"},
    "rt.work_dhammapada": {"en": "Faju jing 法句經", "ja": "法句経"},
    "rt.work_kalila": {"en": "Kalīla wa-Dimna", "ja": "カリーラとディムナ"},
    "rt.work_gulistan": {"en": "Gulistān", "ja": "ゴレスターン"},
    "rt.lang_lzh": {"en": "Classical Chinese", "ja": "漢文"},
    "rt.lang_ar": {"en": "Classical Arabic", "ja": "古典アラビア語"},
    "rt.lang_fa": {"en": "Classical Persian", "ja": "古典ペルシア語"},
    "rt.script_Hant": {"en": "Traditional characters", "ja": "繁体字"},
    "rt.script_Hans": {"en": "Simplified characters", "ja": "簡体字"},
    "rt.script_Arab": {"en": "Arabic script", "ja": "アラビア文字"},
}
