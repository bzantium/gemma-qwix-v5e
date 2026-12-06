"""Calibration vs evaluation overlap check (Part 2): does the C4 calibration text share any text with
the KL chat windows or the MMLU-Pro items?

  python -m q.overlap_check CALIB_WINDOWS.npy KL_WINDOWS.npy MMLU.json OUT.json [N=13]

Two tests, both with hashed n-grams:
  tokens  every N-token n-gram of the calibration windows against every N-token n-gram of the KL
          windows (the token ids the model sees);
  words   lowercased word N-grams of the decoded calibration text against the decoded KL windows and
          against each MMLU-Pro question plus its options.
Writes counts, the number of KL windows / MMLU items with any hit, and up to 5 example n-grams.
CPU only, about 1 GB.
"""
import json, re, sys
import numpy as np
from transformers import AutoTokenizer

calib_p, kl_p, mmlu_p, out_p = sys.argv[1:5]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 13
tok = AutoTokenizer.from_pretrained("google/gemma-4-12B-it")
SPECIAL = set(tok.all_special_ids)


def tok_ngrams(row):
    row = [int(t) for t in row if int(t) not in SPECIAL]
    return {hash(tuple(row[i:i + N])) for i in range(len(row) - N + 1)}


def word_ngrams(text):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {hash(" ".join(w[i:i + N])): " ".join(w[i:i + N]) for i in range(len(w) - N + 1)}


calib = np.load(calib_p); kl = np.load(kl_p)
items = json.load(open(mmlu_p))

cal_tok = set().union(*(tok_ngrams(r) for r in calib))
kl_tok_hits = [len(tok_ngrams(r) & cal_tok) for r in kl]

cal_text = [tok.decode([int(t) for t in r if int(t) not in SPECIAL]) for r in calib]
cal_w = {}
for t in cal_text:
    cal_w.update(word_ngrams(t))
kl_w_hits, ex_kl = [], []
for r in kl:
    g = word_ngrams(tok.decode([int(t) for t in r if int(t) not in SPECIAL]))
    h = set(g) & set(cal_w); kl_w_hits.append(len(h)); ex_kl += [g[k] for k in list(h)[:2]]
mm_hits, ex_mm = [], []
for it in items:
    g = word_ngrams(it["question"] + " " + " ".join(it["options"]))
    h = set(g) & set(cal_w); mm_hits.append(len(h)); ex_mm += [g[k] for k in list(h)[:2]]

res = dict(n=N, calib_shape=list(calib.shape), kl_shape=list(kl.shape), mmlu_items=len(items),
           calib_token_ngrams=len(cal_tok), calib_word_ngrams=len(cal_w),
           kl_token_hits_total=int(sum(kl_tok_hits)), kl_windows_with_token_hit=int(sum(h > 0 for h in kl_tok_hits)),
           kl_word_hits_total=int(sum(kl_w_hits)), kl_windows_with_word_hit=int(sum(h > 0 for h in kl_w_hits)),
           mmlu_word_hits_total=int(sum(mm_hits)), mmlu_items_with_word_hit=int(sum(h > 0 for h in mm_hits)),
           examples_kl=ex_kl[:5], examples_mmlu=ex_mm[:5])
json.dump(res, open(out_p, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if not k.startswith("examples")}))
print("examples kl:", ex_kl[:5]); print("examples mmlu:", ex_mm[:5])
