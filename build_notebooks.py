#!/usr/bin/env python3
"""Write IR_exercise_EN.ipynb, IR_exercise_JA.ipynb and data/ui_strings.json from one source.

    python build_notebooks.py           # build both notebooks
    python build_notebooks.py --check   # also fail on any unfilled placeholder or missing string

Source of truth:
    notebook_source/cells.py     cell order and code (written once, with ⟦key⟧ placeholders)
    notebook_source/strings.py   every human-readable text, in en and ja
    notebook_source/config.json  GitHub repository the notebooks download their files from

The generated notebooks are never edited by hand: fix the source, then rebuild.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "notebook_source"))
import cells as C  # noqa: E402
import strings as ST  # noqa: E402

LANGS = ("en", "ja")
PLACEHOLDER = re.compile(r"⟦([^⟧]+)⟧")


def config() -> dict:
    cfg = json.loads((ROOT / "notebook_source" / "config.json").read_text())
    repo, branch = cfg["github_repo"], cfg.get("branch", "main")
    cfg["repo_raw"] = f"https://raw.githubusercontent.com/{repo}/{branch}"
    for lang in LANGS:
        cfg[f"colab_{lang}"] = (f"https://colab.research.google.com/github/{repo}/blob/{branch}/"
                                f"IR_exercise_{lang.upper()}.ipynb")
    return cfg


def strings_for(lang: str, cfg: dict) -> dict[str, str]:
    out = {k: v[lang] for k, v in ST.S.items()}
    out["lang"] = lang
    for k, v in cfg.items():
        out[f"cfg.{k}"] = v
    # dropdowns: example questions in both languages, the notebook's own language first
    queries = [q for pair in ST.EXAMPLE_QUERIES for q in (pair if lang == "en" else pair[::-1])]
    out["opt.query_list"] = ", ".join(json.dumps(q, ensure_ascii=False) for q in queries)
    out["opt.query_default"] = queries[0]
    guesses = ST.S["opt.guess_list"][lang]
    out["opt.guess_list"] = ", ".join(json.dumps(g, ensure_ascii=False) for g in guesses)
    out["opt.guess_default"] = guesses[0]
    return out


def fill(text: str, table: dict[str, str], where: str) -> str:
    def sub(m):
        key = m.group(1)
        if key not in table:
            raise KeyError(f"{where}: no string for ⟦{key}⟧")
        val = table[key]
        if isinstance(val, list):
            raise TypeError(f"{where}: ⟦{key}⟧ is a list")
        return val
    return PLACEHOLDER.sub(sub, text)


def header(step: int, minutes: int, loops: list[int], lang: str) -> str:
    title = ST.STEP_TITLES[step][lang]
    line = f"## {ST.STEP_WORD[lang]} {step} · {title} · ⏱ {minutes} {ST.MINUTES[lang]}"
    if not loops:
        return line
    parts = [f"**{ST.LOOPS[n][lang]}**" if n in loops else ST.LOOPS[n][lang] for n in sorted(ST.LOOPS)]
    return f"{line}\n\n🔁 {ST.LOOP_WORD[lang]}: " + " · ".join(parts)


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(code: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {"cellView": "form"},
            "outputs": [], "source": code.rstrip("\n").splitlines(keepends=True)}


def build(lang: str, cfg: dict) -> dict:
    table = strings_for(lang, cfg)
    nb_cells = []
    for i, cell in enumerate(C.CELLS):
        kind = cell[0]
        where = f"{lang} cell {i}"
        if kind == "md":
            text = table[cell[1]]
            text = text.replace("{colab_en}", cfg["colab_en"]).replace("{colab_ja}", cfg["colab_ja"])
            nb_cells.append(md_cell(text))
        elif kind == "header":
            nb_cells.append(md_cell(header(cell[1], cell[2], cell[3], lang)))
        elif kind == "code":
            code = fill(cell[1], table, where)
            ast.parse(code.replace("#@", "# @"), filename=where)  # must be valid Python
            nb_cells.append(code_cell(code))
        else:
            raise ValueError(kind)
    return {
        "cells": nb_cells,
        "metadata": {
            "colab": {"provenance": [], "toc_visible": True,
                      "name": f"IR_exercise_{lang.upper()}.ipynb"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 0,
    }


def ui_strings() -> dict:
    return {lang: {k: v[lang] for k, v in ST.S.items() if k.startswith("rt.")} for lang in LANGS}


def check(cfg: dict) -> list[str]:
    problems = []
    for k, v in ST.S.items():
        for lang in LANGS:
            if not v.get(lang):
                problems.append(f"missing {lang} string: {k}")
        if k.startswith("var."):
            for lang in LANGS:
                if not v[lang].isidentifier():
                    problems.append(f"{k} ({lang}) is not a valid Python name: {v[lang]!r}")
    # every rt.* key the engine uses must exist
    engine = (ROOT / "workshop_ir.py").read_text()
    used = set(re.findall(r'["\'](rt\.[a-z0-9_]*[a-z0-9])["\']', engine))
    used |= {f"rt.work_{w}" for w in ("analects", "dhammapada", "kalila", "gulistan")}
    used |= {f"rt.lang_{x}" for x in ("lzh", "ar", "fa")} | {f"rt.src_{x}" for x in ("bm25", "embed")}
    used |= {f"rt.script_{x}" for x in ("Hant", "Hans", "Arab")}
    problems += [f"engine uses undefined string {k}" for k in sorted(used - set(ST.S))]
    # placeholders in rt strings must match between languages
    for k, v in ST.S.items():
        if k.startswith("rt."):
            a, b = set(re.findall(r"\{(\w+)\}", v["en"])), set(re.findall(r"\{(\w+)\}", v["ja"]))
            if a != b:
                problems.append(f"{k}: placeholders differ en={a} ja={b}")
    if "YOUR-GITHUB-USER" in cfg["github_repo"]:
        problems.append("notebook_source/config.json: set github_repo to the real repository")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail on unfilled config or missing strings")
    args = ap.parse_args()
    cfg = config()
    problems = check(cfg)
    for lang in LANGS:
        nb = build(lang, cfg)
        path = ROOT / f"IR_exercise_{lang.upper()}.ipynb"
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {path.name} ({len(nb['cells'])} cells)")
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "ui_strings.json").write_text(
        json.dumps(ui_strings(), ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote data/ui_strings.json")
    for p in problems:
        print(f"⚠ {p}", file=sys.stderr)
    if args.check and problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
