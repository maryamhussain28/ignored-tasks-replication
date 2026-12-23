"""Agreement between classifiers on a set of plans (dev set or evaluation set).

C1 = keyword rules (T1/T2), plus any number of LLM runs (e.g. Sonnet, Opus) made by 40_classify.py
on the SAME plan file. Labels have separate dimensions (classify_prompt.py): v3 who, purpose,
environment; v4 who, purpose, production, plan_note. The dimensions compared are those every run has. Since prompt v3 the model reads whole plans, so the sample unit is the plan: the
bootstrap resamples whole plans (tasks of one plan are not independent).

What it reports, for every pair of LLM runs:
  - Cohen's kappa on each dimension and on "human verification" (who=human AND purpose=verification),
    SEPARATELY for each pilot stratum. The keyword_positive and borderline strata are oversampled on
    purpose, so a pooled kappa does not describe the dataset; the `random` stratum is the honest one.
  - a 95% bootstrap confidence interval for each kappa (plans resampled, 1,000 times, seed 2027).
    With few positive cases (the random stratum has only a handful of human tasks) the interval is wide:
    that is the signal to read the counts, not just kappa.
For every LLM run vs C1: "human involved" (who = human or both) vs keyword tiers T1 and T2. T3 is not
compared: it flags deploy/monitor wording, which the v2 definition (explicit person only) does not
treat as human, so disagreement there is built in.
`unclear` in a dimension (either run) leaves that task out of that kappa; it is counted separately.

Also (v4): kappa on "any plan note" (plan_note != none), and a PREVIEW of label shares among ignored
vs completed tasks in the random stratum (pilot only: too small to report).

Usage: python 41_agreement.py --runs eval_sonnet eval_opus
Writes out/llm_runs/agreement_<runs>.json and disagreements_<runs>.csv (for reading).
"""
import argparse
import itertools
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from classify_prompt import DIMENSIONS

RUNS = Path("out/llm_runs")
N_ALL_TASKS = 1_606_422
N_BOOT, SEED = 1000, 2027


def kappa_codes(a, b, k):
    """Cohen's kappa for integer-coded label arrays a, b with k categories."""
    if len(a) == 0:
        return np.nan
    po = (a == b).mean()
    pe = (np.bincount(a, minlength=k) * np.bincount(b, minlength=k)).sum() / len(a) ** 2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def compare(a, b, plan, boot=True):
    """Agreement between two label Series (aligned), leaving out tasks `unclear` in either.
    `plan` (aligned) says which plan each task is in; the bootstrap resamples whole plans."""
    keep = ((a != "unclear") & (b != "unclear")).to_numpy()
    a, b, plan = a.to_numpy()[keep], b.to_numpy()[keep], plan.to_numpy()[keep]
    cats = {c: i for i, c in enumerate(sorted(set(a) | set(b)))}
    ac, bc = np.array([cats[x] for x in a], dtype=int), np.array([cats[x] for x in b], dtype=int)
    res = {"n": int(len(a)), "unclear_either": int((~keep).sum()),
           "agree_pct": round(100 * float((ac == bc).mean()), 1) if len(a) else None,
           "kappa": None, "kappa_ci95": None,
           "counts_a": pd.Series(a).value_counts().to_dict(), "counts_b": pd.Series(b).value_counts().to_dict()}
    k = kappa_codes(ac, bc, len(cats))
    res["kappa"] = None if np.isnan(k) else round(float(k), 3)
    if boot and len(a) > 1 and len(cats) > 1:
        rng = np.random.default_rng(SEED)
        by_plan = list(pd.Series(np.arange(len(a))).groupby(plan).apply(np.array))
        ks = []
        for _ in range(N_BOOT):
            i = np.concatenate([by_plan[j] for j in rng.integers(0, len(by_plan), len(by_plan))])
            ks.append(kappa_codes(ac[i], bc[i], len(cats)))
        ks = np.array(ks)[~np.isnan(ks)]
        if len(ks):
            res["kappa_ci95"] = [round(float(np.percentile(ks, 2.5)), 3), round(float(np.percentile(ks, 97.5)), 3)]
    return res


def human_involved(who):
    return who.map(lambda w: "unclear" if w == "unclear" else ("yes" if w in ("human", "both") else "no"))


def any_note(df, r):
    return (df[f"{r}_plan_note"] != "none").map({True: "yes", False: "no"})


def human_verification(df, r):
    """yes/no/unclear: who=human AND purpose=verification; unclear if either part is unclear."""
    who, purpose = df[f"{r}_who"], df[f"{r}_purpose"]
    out = ((who == "human") & (purpose == "verification")).map({True: "yes", False: "no"})
    return out.where((who != "unclear") & (purpose != "unclear"), "unclear")


def cost(run):
    us = pd.read_csv(RUNS / run / "usage.csv")
    lab = pd.read_parquet(RUNS / run / "labels.parquet")
    p = import_module("40_classify").PRICES[lab.model.iloc[0]]
    disc = us["batched"].map({True: 0.5, False: 1.0})
    usd = (disc * (us.input * p["in"] + us.cache_write * p["in"] * 1.25
                   + us.cache_read * p["cache_read"] + us.output * p["out"]) / 1e6).sum()
    n = len(lab)
    return {"model": lab.model.iloc[0], "usd": round(usd, 2), "tasks": n,
            "usd_per_1k_tasks": round(1000 * usd / n, 3),
            "projected_all_tasks_usd": round(N_ALL_TASKS * usd / n),
            "output_tokens_per_task": round(us.output.sum() / n, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="run names in out/llm_runs/ (one run: only compared with the keyword rules)")
    a = ap.parse_args()

    # ---- consistency checks: same input file, same prompt, same tasks ----------------------------
    metas = {r: json.loads((RUNS / r / "groups.json").read_text()) for r in a.runs}
    if len({m["input"] for m in metas.values()}) > 1:
        sys.exit(f"runs use different input files: { {r: m['input'] for r, m in metas.items()} }")
    if len({m["prompt_version"] for m in metas.values()}) > 1:
        print("WARNING: runs use different prompt versions:",
              {r: m["prompt_version"] for r, m in metas.items()})

    plans = pd.read_parquet(next(iter(metas.values()))["input"], columns=["spec_id", "stratum"])
    base = pd.read_parquet("out/llm_input.parquet",
                           columns=["task_id", "spec_id", "order", "change", "section", "text_llm",
                                    "status", "T1", "T2", "T3"]).merge(plans, on="spec_id")
    df = base
    labs = {}
    for r in a.runs:
        if not (RUNS / r / "labels.parquet").exists():
            sys.exit(f"Run '{r}' has no labels yet. First check `python 40_classify.py status --run {r}`; "
                     f"when it says 'ended', run `python 40_classify.py collect --run {r}`.")
        labs[r] = pd.read_parquet(RUNS / r / "labels.parquet")
    DIMS = [d for d in ["who", "purpose", "environment", "production", "plan_note"]
            if all(d in lab.columns for lab in labs.values())]
    for r in a.runs:
        lab = labs[r][["task_id", *DIMS, "cue"]]
        missing = len(base) - lab.task_id.isin(base.task_id).sum()
        if missing:
            print(f"WARNING: {missing} tasks have no label in run '{r}' (failed requests?). "
                  f"Run `python 40_classify.py retry --run {r}`. They are left out of the comparison.")
        df = df.merge(lab.rename(columns={c: f"{r}_{c}" for c in [*DIMS, "cue"]}), on="task_id")
    print(f"tasks labelled by every run: {len(df):,} of {len(base):,}")

    strata = sorted(df.stratum.unique(), key=lambda s: s != "random")  # random first
    out = {"runs": a.runs, "n_tasks_compared": len(df),
           "note": "Use the `random` stratum for statements about the dataset; other strata are oversampled."}

    # ---- LLM vs LLM ------------------------------------------------------------------------------
    out["pairs"] = {}
    for r1, r2 in itertools.combinations(a.runs, 2):
        pair = {}
        for s in strata + ["pooled"]:
            g = df if s == "pooled" else df[df.stratum == s]
            res = {d: compare(g[f"{r1}_{d}"], g[f"{r2}_{d}"], g.spec_id) for d in DIMS}
            res["human_verification"] = compare(human_verification(g, r1), human_verification(g, r2),
                                                g.spec_id)
            if "plan_note" in DIMS:
                res["any_plan_note"] = compare(any_note(g, r1), any_note(g, r2), g.spec_id)
            pair[s] = res
        out["pairs"][f"{r1} vs {r2}"] = pair

    # ---- LLM vs keyword rules (who, collapsed to human involved yes/no) ---------------------------
    out["vs_keywords"] = {}
    for r in a.runs:
        out["vs_keywords"][r] = {
            f"{s} vs {t}": compare(human_involved(g[f"{r}_who"]), g[t].map({True: "yes", False: "no"}),
                                   g.spec_id)
            for s in strata for t in ["T1", "T2"] for g in [df[df.stratum == s]]}

    # ---- shares in the random stratum (unbiased) --------------------------------------------------
    rnd = df[df.stratum == "random"]
    out["random_stratum"] = {"n": len(rnd), "keyword_T2_pct": round(100 * rnd.T2.mean(), 2)}
    for r in a.runs:
        out["random_stratum"][r] = {
            "human_n": int((rnd[f"{r}_who"] == "human").sum()),
            "human_or_both_n": int(rnd[f"{r}_who"].isin(["human", "both"]).sum()),
            "human_verification_n": int((human_verification(rnd, r) == "yes").sum()),
            "unclear_who_n": int((rnd[f"{r}_who"] == "unclear").sum())}
    out["cost"] = {r: cost(r) for r in a.runs}

    # ---- preview: label shares (%) among ignored vs completed tasks, random stratum -----------------
    out["preview_random_ignored_vs_completed_pct"] = {
        r: {d: (pd.crosstab(rnd[f"{r}_{d}"], rnd.status.map({"open": "ignored", "done": "completed"}),
                            normalize="columns") * 100).round(1).to_dict()
            for d in DIMS} for r in a.runs}

    # ---- print a readable summary -----------------------------------------------------------------
    print("\nKappa [95% CI] (n compared) per stratum. Read `random` first.")
    for pair, res in out["pairs"].items():
        print(f"\n{pair}")
        for s in strata + ["pooled"]:
            cells = [f"{d}={res[s][d]['kappa']} {res[s][d]['kappa_ci95']} (n={res[s][d]['n']})"
                     for d in [*DIMS, "human_verification", "any_plan_note"] if d in res[s]]
            print(f"  {s:17}" + " | ".join(cells))
    print("\nRandom stratum counts:", json.dumps(out["random_stratum"], indent=1))
    print("\nCost:", json.dumps(out["cost"], indent=1))
    r0 = a.runs[0]
    print(f"\nPREVIEW ({r0}, random stratum; % of ignored vs % of completed tasks, not for reporting):")
    for d in DIMS:
        tab = pd.crosstab(rnd[f"{r0}_{d}"], rnd.status.map({"open": "ignored", "done": "completed"}),
                          normalize="columns") * 100
        print(f"  {d}:\n" + tab.round(1).to_string().replace("\n", "\n    ").join(["    ", ""]))

    tag = "_".join(a.runs)
    (RUNS / f"agreement_{tag}.json").write_text(json.dumps(out, indent=2, default=str))
    differs = pd.Series(False, index=df.index)
    for r1, r2 in itertools.combinations(a.runs, 2):
        for d in DIMS:
            differs |= df[f"{r1}_{d}"] != df[f"{r2}_{d}"]
    for r in a.runs:
        differs |= (human_involved(df[f"{r}_who"]) == "yes") != df.T2
    df[differs].to_csv(RUNS / f"disagreements_{tag}.csv", index=False)
    print(f"\n{int(differs.sum())} tasks with any disagreement -> {RUNS / f'disagreements_{tag}.csv'}")


if __name__ == "__main__":
    main()
