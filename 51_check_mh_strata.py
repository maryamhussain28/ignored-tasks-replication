"""Check the plan-stratified Mantel-Haenszel ORs used in the paper.

For each comparison: how many plans contain each group, how many contain both, how many are informative
(both groups AND both outcomes), and why the others drop out. Recomputes the MH OR and the
Robins-Breslow-Greenland (RBG) 95% CI by hand and compares them with statsmodels / odds_ratios.csv.

Usage: python 51_check_mh_strata.py --run full_sonnet
Writes out/analysis_<run>/mh_strata_check.csv
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("ana", Path(__file__).parent / "50_analysis.py")
ana = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ana)


def check(d, lab, val, ref):
    g = d[d[lab].isin([val, ref])]
    x, y = g[lab] == val, g.y
    t = pd.DataFrame({"spec_id": g.spec_id, "a": x & y, "b": x & ~y, "c": ~x & y, "e": ~x & ~y}).groupby(
        "spec_id").sum()
    has_val, has_ref = (t.a + t.b) > 0, (t.c + t.e) > 0
    both = has_val & has_ref
    all_ign = both & ((t.b + t.e) == 0)
    all_done = both & ((t.a + t.c) == 0)
    inf = both & ~all_ign & ~all_done
    s = t[inf].astype(float)
    n = s.a + s.b + s.c + s.e
    # Mantel-Haenszel OR
    R, S = s.a * s.e / n, s.b * s.c / n
    or_mh = R.sum() / S.sum()
    # Robins-Breslow-Greenland variance of log(OR_MH)
    P, Q = (s.a + s.e) / n, (s.b + s.c) / n
    var = ((P * R).sum() / (2 * R.sum() ** 2) + ((P * S) + (Q * R)).sum() / (2 * R.sum() * S.sum())
           + (Q * S).sum() / (2 * S.sum() ** 2))
    se = np.sqrt(var)
    lo, hi = np.exp(np.log(or_mh) - 1.96 * se), np.exp(np.log(or_mh) + 1.96 * se)
    sm = ana.mh(d, lab, val, ref, "spec_id")
    return {"comparison": f"{lab}={val} vs {ref}",
            "plans_in_data": len(d.spec_id.unique()),
            "plans_with_group": int(has_val.sum()), "plans_with_reference": int(has_ref.sum()),
            "plans_with_both": int(both.sum()),
            "dropped_only_one_group": int((~both).sum()),
            "dropped_both_groups_all_ignored": int(all_ign.sum()),
            "dropped_both_groups_all_completed": int(all_done.sum()),
            "plans_informative": int(inf.sum()),
            "tasks_informative": int(n.sum()),
            "group_tasks_in_informative": int((s.a + s.b).sum()),
            "group_tasks_total": int(x.sum()),
            "or_by_hand": round(or_mh, 2), "ci_by_hand": f"[{lo:.2f}, {hi:.2f}]", "se_log_or": round(se, 4),
            "or_statsmodels": sm["or"], "ci_statsmodels": sm["ci"], "plans_statsmodels": sm["strata"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--input", default="out/plan_ignored_partial.parquet")
    a = ap.parse_args()
    d, _ = ana.load(a.run, a.input)
    r = pd.DataFrame([check(d, *c) for c in ana.COMPARISONS])
    out = Path(f"out/analysis_{a.run}/mh_strata_check.csv")
    r.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(r.drop(columns=["plans_in_data"]).to_string(index=False))
    print(f"\nplans in data: {r.plans_in_data.iloc[0]}   -> {out}")


if __name__ == "__main__":
    main()
