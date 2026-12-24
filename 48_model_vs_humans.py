"""Model (Claude Sonnet 5.5) vs the two human annotators on the 150-task validation sample (Section III-C).

Model labels: validation/model_labels.csv (sealed until both annotators had finished).
Labels are compared as analysed: who human/both -> human-involved; plan_note other -> none except a
"not needed" cue -> deferred (same rule as 50_analysis.py). `unclear` excluded per dimension.
Reports, per dimension: model vs annotator A, model vs annotator B, and model vs the tasks where A and B agree.

Usage: python 48_model_vs_humans.py <annotator_A.csv> <annotator_B.csv>
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("ana", Path(__file__).parent / "50_analysis.py")
ana = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ana)
DIMS = ["who", "purpose", "production", "plan_note", "note_presence"]


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po


def prep(d, model=False):
    d = d.copy()
    for c in ["who", "purpose", "production", "plan_note"]:
        d[c] = d[c].astype("string").str.strip().str.lower()
    d["who"] = d.who.replace({"both": "human"})
    if model:
        na = (d.plan_note == "other") & d.cue.fillna("").str.contains(ana.NOT_NEEDED, regex=True)
        d["plan_note"] = d.plan_note.where(~na, "deferred")
    d["plan_note"] = d.plan_note.replace({"other": "none"})
    d["note_presence"] = d.plan_note.where(d.plan_note.isna(), (d.plan_note != "none").map({True: "yes", False: "no"}))
    return d[["review_id"] + DIMS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    x = ap.parse_args()
    mo = prep(pd.read_csv("validation/model_labels.csv", dtype=str), model=True)
    A, B = prep(pd.read_csv(x.a, dtype=str)), prep(pd.read_csv(x.b, dtype=str))
    m = mo.merge(A, on="review_id", suffixes=("", "_A")).merge(B.add_suffix("_B").rename(columns={"review_id_B": "review_id"}), on="review_id")
    print(f"{'dimension':<15}{'vs A: n  acc  k':>22}{'vs B: n  acc  k':>22}{'vs A=B: n  acc  k':>24}")
    for c in DIMS:
        out = []
        for ref in ["A", "B", "AB"]:
            if ref == "AB":
                g = m[m[f"{c}_A"].notna() & (m[f"{c}_A"] == m[f"{c}_B"])]
                h = g[f"{c}_A"]
            else:
                g = m[m[f"{c}_{ref}"].notna()]
                h = g[f"{c}_{ref}"]
            keep = (g[c] != "unclear") & (h != "unclear")
            k, po = kappa(g[c][keep], h[keep])
            out.append(f"{keep.sum():>5} {100 * po:>5.1f}% {k:>5.2f}")
        print(f"{c:<15}{out[0]:>22}{out[1]:>22}{out[2]:>24}")
    g = m[m.note_presence_A.notna() & (m.note_presence_A == m.note_presence_B)]
    tp = ((g.note_presence == "yes") & (g.note_presence_A == "yes")).sum()
    print(f"\nplan-note presence vs agreed: model yes {(g.note_presence == 'yes').sum()}, humans yes "
          f"{(g.note_presence_A == 'yes').sum()}, both yes {tp} -> precision {tp / max((g.note_presence == 'yes').sum(), 1):.2f}, "
          f"recall {tp / max((g.note_presence_A == 'yes').sum(), 1):.2f}")


if __name__ == "__main__":
    main()
