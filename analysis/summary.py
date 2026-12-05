"""Raw run JSON -> results/*.tsv -> the AUTO tables in docs/results.md. Nothing is typed by hand.

    python analysis/summary.py results/raw/<RUN_TAG> [results/raw/<RUN_TAG2> ...]

Each table is a function in TABLES that reads the raw files and returns (header, rows). The rows
carry a ``source`` column (run tag and file) so every number traces to a run. docs/results.md
holds each table between ``<!-- AUTO:<name> -->`` and ``<!-- /AUTO:<name> -->``; a rerun replaces
exactly that block and leaves the hand-written text around it.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
DOC = os.path.join(ROOT, "docs", "results.md")


def runs(dirs):
    """Yield (run_tag, relative file, data) for every JSON file under the given run folders."""
    for d in dirs:
        tag = os.path.basename(os.path.normpath(d))
        for p in sorted(glob.glob(os.path.join(d, "**", "*.json"), recursive=True)):
            with open(p) as f:
                yield tag, os.path.relpath(p, d), json.load(f)


# ------------------------------------------------------------------------- tables (edit these)
def example(dirs):
    header = ["size", "first_ms", "ms", "ms_min", "ms_max", "n", "source"]
    rows = []
    for tag, rel, d in runs(dirs):
        if d.get("failed") or "size" not in d.get("_run", {}):
            continue
        rows.append([d["_run"]["size"], round(d["first_ms"], 3), round(d["ms"], 3),
                     round(d["ms_min"], 3), round(d["ms_max"], 3), d["n"], f"{tag}/{rel}"])  # fmt: skip
    return header, sorted(rows)


def failures(dirs):
    rows = [[f"{t}/{r}", d.get("error", "")[:120]] for t, r, d in runs(dirs) if d.get("failed")]
    return ["source", "error"], rows


TABLES = {"example": example, "failures": failures}  # name -> function; name is the TSV and AUTO key


# ------------------------------------------------------------------------------------ plumbing
def env(dirs):
    """results/env.tsv: provenance of every result file, from its _meta."""
    header = ["source", "git_sha", "time", "platform", "python", "versions", "env"]
    rows = []
    for tag, rel, d in runs(dirs):
        m = d.get("_meta", {})
        rows.append([f"{tag}/{rel}", m.get("git_sha", ""), m.get("time", ""), m.get("platform", ""),
                     m.get("python", ""), " ".join(f"{k}={v}" for k, v in m.get("versions", {}).items()),
                     " ".join(f"{k}={v}" for k, v in m.get("env", {}).items())])  # fmt: skip
    return header, rows


def write_tsv(name, header, rows):
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, f"{name}.tsv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    return path


def md_table(header, rows):
    def cell(v):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return f"{v:,}"  # thousands with commas, ints and floats alike
        return " ".join(str(v).split()).replace("|", "\\|")  # one line, no stray column breaks
    num = [bool(rows) and all(isinstance(r[i], (int, float)) for r in rows) for i in range(len(header))]
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---:" if n else "---" for n in num) + "|"]  # fmt: skip
    out += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def refresh_docs(tables):
    if not os.path.exists(DOC):
        return []
    text = open(DOC).read()
    done = []
    for name, (header, rows) in tables.items():
        pat = re.compile(rf"(<!-- AUTO:{re.escape(name)} -->).*?(<!-- /AUTO:{re.escape(name)} -->)", re.S)
        if pat.search(text):
            table = md_table(header, rows) if rows else "(no rows)"
            text = pat.sub(lambda m: f"{m.group(1)}\n{table}\n{m.group(2)}", text)
            done.append(name)
    open(DOC, "w").write(text)
    return done


def main(dirs):
    if not dirs:
        sys.exit("usage: python analysis/summary.py results/raw/<RUN_TAG> [...]")
    tables = {name: fn(dirs) for name, fn in TABLES.items()}
    for name, (header, rows) in {**tables, "env": env(dirs)}.items():
        print("wrote", write_tsv(name, header, rows), f"({len(rows)} rows)")
    print("refreshed AUTO blocks:", ", ".join(refresh_docs(tables)) or "none")


if __name__ == "__main__":
    main(sys.argv[1:])
