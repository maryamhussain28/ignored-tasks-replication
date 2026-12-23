"""Reference sample of 250 ignored tasks for readers who want to re-check the label categories.

This is NOT the sample read during label design; it is a new, reproducible random draw (seed 2027) offered so
that others can inspect how the categories apply to ignored tasks.

Population: ignored tasks in the 9,222 partly completed plans (the RQ2/RQ3 sample), excluding plans used for
prompt development, evaluation or the pilot. Simple random sample of tasks.
Output: reference_sample_250.csv with task and plan identifiers and the model's labels (no task text; the text
can be rebuilt from SpecMine v1.0 with 01_build_tasks.py and 30_build_llm_input.py; pass --with-text to add it).

Usage: python 35_reference_sample_250.py [--run full_sonnet] [--with-text]
"""
import argparse
from pathlib import Path

import pandas as pd

SEED, N = 2027, 250
OUT = Path("out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="full_sonnet")
    ap.add_argument("--with-text", action="store_true")
    a = ap.parse_args()

    plans = pd.read_parquet(OUT / "plan_ignored_partial.parquet", columns=["spec_id"])
    seen = set()
    for f in ["plan_dev_100", "plan_eval_200", "plan_ignored_pilot_100"]:
        seen |= set(pd.read_parquet(OUT / f"{f}.parquet", columns=["spec_id"]).spec_id)
    plans = plans[~plans.spec_id.isin(seen)]

    cols = ["task_id", "spec_id", "order", "status"] + (["change", "section", "parent", "text_llm"] if a.with_text else [])
    t = pd.read_parquet(OUT / "llm_input.parquet", columns=cols)
    t = t[(t.status == "open") & t.spec_id.isin(plans.spec_id)]
    s = t.sample(N, random_state=SEED).sort_values("task_id")

    lab = pd.read_parquet(OUT / "llm_runs" / a.run / "labels.parquet",
                          columns=["task_id", "who", "purpose", "production", "plan_note"])
    s = s.drop(columns="status").merge(lab, on="task_id", how="left")
    s.to_csv("reference_sample_250.csv", index=False)
    print(f"{len(s)} tasks from {s.spec_id.nunique()} plans -> reference_sample_250.csv")
    print(s.purpose.value_counts().to_string())


if __name__ == "__main__":
    main()
