"""Inter-rater agreement between the two human annotators on the validation sample (Section III-D).

Joins the two annotation CSVs on review_id and keeps only tasks BOTH annotators labelled (so it also works on a
partial sheet). Reports Cohen's kappa and raw agreement per dimension, plus plan-note type and presence after
`other` -> `none` (as in the analysis). `unclear` is excluded per dimension. Does NOT read the model key.

Usage: python 47_validation_kappa.py <annotator_A.csv> <annotator_B.csv> [--out disagreements.csv]
"""
import argparse

import pandas as pd

DIMS = ["who", "purpose", "production", "plan_note"]


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan"), float("nan")
    po = (a == b).mean()
    cats = set(a) | set(b)
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po


def load(path):
    d = pd.read_csv(path, dtype=str)
    d = d[["review_id"] + DIMS].copy()
    for c in DIMS:
        d[c] = d[c].str.strip().str.lower().replace("", pd.NA)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", default="validation/disagreements_partial.csv")
    x = ap.parse_args()
    m = load(x.a).merge(load(x.b), on="review_id", suffixes=("_A", "_B"))
    done = m[[f"{c}_{s}" for c in DIMS for s in "AB"]].notna().all(axis=1)
    m = m[done]
    print(f"tasks labelled by both annotators: {len(m)}\n")
    print(f"{'dimension':<26}{'n':>5}{'agree':>8}{'kappa':>8}")
    rows = {}
    for c in DIMS:
        rows[c] = (m[f"{c}_A"], m[f"{c}_B"])
    rows["plan_note (other->none)"] = tuple(m[f"plan_note_{s}"].replace({"other": "none"}) for s in "AB")
    rows["note presence"] = tuple((v != "none").map({True: "yes", False: "no"}) for v in rows["plan_note (other->none)"])
    for name, (a, b) in rows.items():
        keep = (a != "unclear") & (b != "unclear")
        k, po = kappa(a[keep].values, b[keep].values)
        print(f"{name:<26}{keep.sum():>5}{100 * po:>7.1f}%{k:>8.2f}")
    dis = m[pd.concat([m[f"{c}_A"] != m[f"{c}_B"] for c in DIMS], axis=1).any(axis=1)]
    dis.to_csv(x.out, index=False)
    print(f"\n{len(dis)} tasks with at least one disagreement -> {x.out}")
    for c in DIMS:
        t = m[m[f"{c}_A"] != m[f"{c}_B"]]
        if len(t):
            print(f"\n{c} disagreements (A -> B):")
            print(t.groupby([f"{c}_A", f"{c}_B"]).size().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
