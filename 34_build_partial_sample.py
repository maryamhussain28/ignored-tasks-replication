"""Input for the full run: archived plans with at least one ignored AND at least one completed task.

Decision 2026-12-09: plans in which every task is unchecked (2,858) are reported in RQ1 only (counts, no labels);
RQ2/RQ3 compare ignored with completed tasks of the same plans, which only partly ticked plans allow.
Labelling only these plans saves about 20% of the cost.

Reads out/plan_ignored.parquet (33_build_ignored_sample.py) and out/llm_input.parquet (status).
Writes out/plan_ignored_partial.parquet (same columns, plus n_completed).
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent / "out"


def main():
    t = pd.read_parquet(OUT / "llm_input.parquet", columns=["spec_id", "status"])
    n_done = (t.status == "done").groupby(t.spec_id).sum().rename("n_completed")
    p = pd.read_parquet(OUT / "plan_ignored.parquet").merge(n_done, on="spec_id")
    sub = p[p.n_completed > 0].reset_index(drop=True)
    sub.to_parquet(OUT / "plan_ignored_partial.parquet")
    print(f"partly ticked plans {len(sub):,} of {len(p):,} | repos {sub.repo_name.nunique():,} | "
          f"tasks {sub.n_tasks.sum():,} (ignored {sub.n_ignored.sum():,}, completed {sub.n_completed.sum():,})")


if __name__ == "__main__":
    main()
