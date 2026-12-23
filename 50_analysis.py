"""RQ1-RQ3 analysis, as fixed in STUDY_DESIGN_FINAL.md (2026-12-12), before the full-run labels were seen.

RQ1 (no labels): prevalence of ignored tasks in all archived plans; plans with every task unchecked, separately.
RQ2 / RQ3 (labels from one run, partly ticked plans only):
  - ignore rate per label value, 95% CI from a bootstrap over plans (1,000 resamples, seed 2027)
  - odds ratio of being ignored vs a reference category, Mantel-Haenszel, stratified
      (a) by plan                       -> same plan                          [MAIN, reported in the paper]
      (b) by plan x position fifth      -> same plan, same part of the plan   [supplementary, not reported]
    95% CI Robins-Breslow-Greenland
  - robustness: (a) and (b) with at most 5 plans per repository (random, seed 2027)
  Note: STUDY_DESIGN_FINAL.md (2026-12-12) named (b) as main; on 2026-12-17 the paper switched to (a) for
  simplicity. The compared pairs (M1-M5) are unchanged; (b) is still computed and written to odds_ratios.csv.
  - RQ3: share of ignored tasks with no reason; typical cues per plan_note category
Label rules: who human/both = "person"; plan_note other -> none, except an `other` whose cue says N/A /
not needed / not applicable -> deferred (postponed or dropped); `unclear` left out of that label.

Usage: python 50_analysis.py --run full_sonnet [--input out/plan_ignored_partial.parquet]
Writes out/analysis_<run>/ : results.json, rq2_rq3_table.csv, odds_ratios.csv, cues_by_category.csv
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import StratifiedTable

warnings.filterwarnings("ignore", category=RuntimeWarning)
SEED, N_BOOT = 2027, 1000
NOT_NEEDED = r"(?i)\bn/a\b|not applicable|not needed|not required|not necessary|no longer needed|unnecessary"

# (label, value, reference) for odds ratios; first block = main comparisons M2-M5
COMPARISONS = [("purpose", "verification", "code"), ("person", "yes", "no"), ("purpose", "workflow", "code"),
               ("purpose", "operation", "code"), ("reason", "yes", "no"),
               ("purpose", "tests", "code"), ("purpose", "docs", "code"),
               ("plan_note", "optional", "none"), ("plan_note", "deferred", "none"), ("plan_note", "blocked", "none"),
               ("production", "yes", "no")]
MAIN = {("purpose", "verification"): "M2", ("person", "yes"): "M3", ("purpose", "workflow"): "M4",
        ("purpose", "operation"): "M4", ("reason", "yes"): "M5"}


def rq1():
    t = pd.read_parquet("out/llm_input.parquet", columns=["spec_id", "repo_name", "status"])
    p = t.assign(o=t.status == "open", d=t.status == "done").groupby(["spec_id", "repo_name"]).agg(
        n=("o", "size"), ignored=("o", "sum"), done=("d", "sum")).reset_index()
    any_ign, all_ign = p[p.ignored > 0], p[p.ignored == p.n]
    partial = p[(p.ignored > 0) & (p.done > 0)]
    repo = p.groupby("repo_name").agg(plans=("spec_id", "size"), with_ign=("ignored", lambda s: (s > 0).sum()))
    zero_repos = set(all_ign.repo_name)
    ticks_elsewhere = p[p.repo_name.isin(zero_repos) & (p.done > 0)].repo_name.nunique()
    return {
        "archived_plans": len(p), "repos": p.repo_name.nunique(), "tasks": int(p.n.sum()),
        "tasks_ignored": int(p.ignored.sum()), "tasks_ignored_pct": round(100 * p.ignored.sum() / p.n.sum(), 1),
        "plans_with_ignored": len(any_ign), "plans_with_ignored_pct": round(100 * len(any_ign) / len(p), 1),
        "repos_with_ignored": int((repo.with_ign > 0).sum()),
        "repos_with_ignored_pct": round(100 * (repo.with_ign > 0).mean(), 1),
        "plans_partly_ticked": len(partial),
        "plans_all_unchecked": len(all_ign), "plans_all_unchecked_pct": round(100 * len(all_ign) / len(p), 1),
        "all_unchecked_repos": len(zero_repos), "all_unchecked_tasks": int(all_ign.n.sum()),
        "all_unchecked_share_of_ignored_tasks_pct": round(100 * all_ign.ignored.sum() / p.ignored.sum(), 1),
        "all_unchecked_repos_that_tick_elsewhere": ticks_elsewhere,
        "all_unchecked_repos_that_tick_elsewhere_pct": round(100 * ticks_elsewhere / len(zero_repos), 1),
        "top10_repos_share_of_ignored_tasks_pct": round(
            100 * p.groupby("repo_name").ignored.sum().nlargest(10).sum() / p.ignored.sum(), 1)}


def load(run, inp):
    plans = pd.read_parquet(inp, columns=["spec_id", "repo_name"])
    t = pd.read_parquet("out/llm_input.parquet", columns=["task_id", "spec_id", "status", "rel_pos"])
    lab = pd.read_parquet(f"out/llm_runs/{run}/labels.parquet",
                          columns=["task_id", "who", "purpose", "production", "plan_note", "cue"])
    d = t.merge(plans, on="spec_id")
    n_expected = len(d)
    d = d.merge(lab, on="task_id")
    d = d[d.spec_id.isin(lab.merge(t[["task_id", "spec_id"]], on="task_id").spec_id.unique())]
    d = d[d.status.isin(["open", "done"])].copy()
    d["y"] = d.status == "open"
    d["pos5"] = np.minimum((d.rel_pos * 5).astype(int), 4)
    d["cue"] = d.cue.fillna("")
    na = (d.plan_note == "other") & d.cue.str.contains(NOT_NEEDED, regex=True)
    d["plan_note"] = d.plan_note.where(~na, "deferred").replace({"other": "none"})
    d["reason"] = np.where(d.plan_note != "none", "yes", "no")
    d["person"] = np.where(d.who == "unclear", "unclear", np.where(d.who.isin(["human", "both"]), "yes", "no"))
    return d, {"tasks_expected": n_expected, "tasks_labelled": len(d), "plans": d.spec_id.nunique(),
               "other_not_needed_reassigned": int(na.sum())}


def rate_table(d):
    rng = np.random.default_rng(SEED)
    plans = d.spec_id.unique()
    pidx = {s: i for i, s in enumerate(plans)}
    d = d.assign(pi=d.spec_id.map(pidx))
    boot = rng.integers(0, len(plans), (N_BOOT, len(plans)))
    w = np.stack([np.bincount(b, minlength=len(plans)) for b in boot])  # times each plan is drawn
    rows = []
    for lab in ["who", "person", "purpose", "production", "plan_note", "reason"]:
        for v, g in d[d[lab] != "unclear"].groupby(lab):
            ig = np.bincount(g.pi, weights=g.y.astype(float), minlength=len(plans))
            al = np.bincount(g.pi, minlength=len(plans)).astype(float)
            br = (w @ ig) / np.maximum(w @ al, 1)
            rows.append({"label": lab, "value": v, "tasks": len(g), "ignored": int(g.y.sum()),
                         "completed": int((~g.y).sum()), "ignore_rate_pct": round(100 * g.y.mean(), 1),
                         "ci_low": round(100 * np.percentile(br, 2.5), 1),
                         "ci_high": round(100 * np.percentile(br, 97.5), 1),
                         "pct_of_ignored": round(100 * g.y.sum() / d[d[lab] != "unclear"].y.sum(), 1),
                         "pct_of_completed": round(100 * (~g.y).sum() / (~d[d[lab] != "unclear"].y).sum(), 1)})
    return pd.DataFrame(rows)


def mh(d, lab, val, ref, strata):
    g = d[d[lab].isin([val, ref])]
    x, y = (g[lab] == val).to_numpy(), g.y.to_numpy()
    key = g[strata].astype(str).agg("|".join, axis=1) if isinstance(strata, list) else g[strata]
    codes = pd.factorize(key)[0]
    k = codes.max() + 1
    cnt = lambda m: np.bincount(codes[m], minlength=k)
    a, b, c, e = cnt(x & y), cnt(x & ~y), cnt(~x & y), cnt(~x & ~y)
    keep = (a + b > 0) & (c + e > 0) & (a + c > 0) & (b + e > 0)  # strata that can show a difference
    if keep.sum() == 0:
        return {"or": None, "ci": None, "strata": 0, "tasks": 0}
    tabs = np.stack([np.stack([a, b], 1), np.stack([c, e], 1)], 1)[keep].transpose(1, 2, 0).astype(float)
    st = StratifiedTable(tabs)
    lo, hi = st.oddsratio_pooled_confint()
    return {"or": round(float(st.oddsratio_pooled), 2), "ci": [round(float(lo), 2), round(float(hi), 2)],
            "strata": int(keep.sum()), "tasks": int((a + b + c + e)[keep].sum())}


def odds_ratios(d):
    rng = np.random.default_rng(SEED)
    capped_plans = (d[["spec_id", "repo_name"]].drop_duplicates().sample(frac=1, random_state=SEED)
                    .groupby("repo_name").head(5).spec_id)
    dc = d[d.spec_id.isin(capped_plans)]
    rows = []
    for lab, val, ref in COMPARISONS:
        crude_g = d[d[lab].isin([val, ref])]
        x = crude_g[lab] == val
        crude = ((x & crude_g.y).sum() * (~x & ~crude_g.y).sum()) / max(1, (x & ~crude_g.y).sum() * (~x & crude_g.y).sum())
        r1, r2 = mh(d, lab, val, ref, "spec_id"), mh(d, lab, val, ref, ["spec_id", "pos5"])
        r3 = mh(dc, lab, val, ref, "spec_id")
        r4 = mh(dc, lab, val, ref, ["spec_id", "pos5"])
        # Main result (paper): Mantel-Haenszel within the same plan, and its robustness check.
        # Plan + position-fifth columns are supplementary only (not reported in the paper; kept for rebuttal).
        rows.append({"main": MAIN.get((lab, val), ""), "comparison": f"{lab}={val} vs {ref}",
                     "or_same_plan": r1["or"], "ci_same_plan": r1["ci"],
                     "plans_used": r1["strata"], "tasks_used": r1["tasks"],
                     "or_robust_max5_per_repo": r3["or"], "ci_robust_max5_per_repo": r3["ci"],
                     "crude_or": round(float(crude), 2),
                     "suppl_or_same_plan_position": r2["or"], "suppl_ci_same_plan_position": r2["ci"],
                     "suppl_or_robust_position": r4["or"], "suppl_ci_robust_position": r4["ci"]})
    return pd.DataFrame(rows)


def cues(d, n=8):
    rows = []
    for cat in ["optional", "deferred", "blocked"]:
        g = d[(d.plan_note == cat) & d.y & (d.cue != "")]
        top = g.cue.str.lower().str.strip().value_counts().head(n)
        for cue, k in top.items():
            rows.append({"category": cat, "cue": cue, "count": int(k), "of_category": len(g)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--input", default="out/plan_ignored_partial.parquet")
    a = ap.parse_args()
    out = Path(f"out/analysis_{a.run}")
    out.mkdir(exist_ok=True)

    res = {"run": a.run, "rq1": rq1()}
    d, res["coverage"] = load(a.run, a.input)
    rt, ors, cu = rate_table(d), odds_ratios(d), cues(d)
    ig = d[d.y]
    res["rq3"] = {"ignored_with_reason_pct": round(100 * (ig.reason == "yes").mean(), 1),
                  "ignored_without_reason_pct": round(100 * (ig.reason == "no").mean(), 1),
                  "completed_with_reason_pct": round(100 * (d[~d.y].reason == "yes").mean(), 1)}
    res["overall_ignore_rate_pct"] = round(100 * d.y.mean(), 1)
    rt.to_csv(out / "rq2_rq3_table.csv", index=False)
    ors.to_csv(out / "odds_ratios.csv", index=False)
    cu.to_csv(out / "cues_by_category.csv", index=False)
    (out / "results.json").write_text(json.dumps(res, indent=2))

    pd.set_option("display.width", 250)
    print("RQ1:", json.dumps(res["rq1"], indent=1))
    print("\ncoverage:", res["coverage"], "| overall ignore rate", res["overall_ignore_rate_pct"], "%")
    print("\nIgnore rate per label (95% CI, bootstrap over plans):")
    print(rt[["label", "value", "tasks", "ignored", "ignore_rate_pct", "ci_low", "ci_high",
              "pct_of_ignored", "pct_of_completed"]].to_string(index=False))
    print("\nOdds ratios (MAIN = Mantel-Haenszel within the same plan):")
    print(ors[["main", "comparison", "or_same_plan", "ci_same_plan", "plans_used", "or_robust_max5_per_repo",
               "crude_or", "suppl_or_same_plan_position"]].to_string(index=False))
    print("\nRQ3:", res["rq3"])
    print(f"\nwritten to {out}/")


if __name__ == "__main__":
    main()
