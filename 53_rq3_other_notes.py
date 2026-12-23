"""RQ3 check: how many ignored tasks carry a plan note outside the categories (raw label `other`), and the share
of ignored tasks with no reason if every `other` note were counted as a reason (worst case).

Uses the same task set as 50_analysis.py (9,222 partly completed plans, [x] and [ ] tasks only).
Usage: python 53_rq3_other_notes.py [--run full_sonnet]
"""
import argparse
import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location("ana", Path(__file__).parent / "50_analysis.py")
ana = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ana)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="full_sonnet")
    ap.add_argument("--input", default="out/plan_ignored_partial.parquet")
    a = ap.parse_args()
    d, _ = ana.load(a.run, a.input)  # plan_note already mapped as in the analysis
    raw = pd.read_parquet(f"out/llm_runs/{a.run}/labels.parquet", columns=["task_id", "plan_note"])
    d = d.drop(columns="plan_note").merge(raw, on="task_id")
    ign = d[d.y]
    other = (ign.plan_note == "other").sum()
    no_reason = (ign.reason == "no").sum()
    print(f"ignored tasks: {len(ign):,}")
    print(f"raw `other` note: {other:,} ({100 * other / len(ign):.1f}%); completed tasks with `other`: "
          f"{(d[~d.y].plan_note == 'other').sum():,}")
    print(f"no reason as analysed: {100 * no_reason / len(ign):.1f}%")
    # `other` notes saying "not needed" are already counted as deferred, so only subtract those still at none
    other_as_none = ((ign.plan_note == "other") & (ign.reason == "no")).sum()
    print(f"no reason if every `other` counted as a reason: {100 * (no_reason - other_as_none) / len(ign):.1f}%")


if __name__ == "__main__":
    main()
