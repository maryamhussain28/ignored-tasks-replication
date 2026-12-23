"""Build the classification input for the current study scope (2026-12-07).

Scope: archived plans with at least one IGNORED task, i.e. a task whose checkbox was still open ([ ])
when the change was archived. All tasks of these plans are labelled (ignored and completed), so ignored
tasks can be compared with completed tasks of the same plans.

Reads  out/plan_input.parquet (32_build_plan_input.py) and out/llm_input.parquet (task status).
Writes out/plan_ignored.parquet: one row per plan, same columns as plan_input + n_ignored, stratum="ignored".
Also writes out/plan_ignored_pilot_100.parquet: 80 random + 20 large (>100 tasks) plans, not in dev/eval.
Can be expanded later (e.g. a random sample of fully completed archived plans).

Usage: python 33_build_ignored_sample.py
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent / "out"
SEED = 2027


def main():
    t = pd.read_parquet(OUT / "llm_input.parquet", columns=["spec_id", "status"])
    n_ignored = (t.status == "open").groupby(t.spec_id).sum().rename("n_ignored")
    plans = pd.read_parquet(OUT / "plan_input.parquet").merge(n_ignored, on="spec_id")
    sub = plans[plans.n_ignored > 0].assign(stratum="ignored").reset_index(drop=True)
    sub.to_parquet(OUT / "plan_ignored.parquet")

    print(f"archived plans {len(plans):,} | with >=1 ignored task {len(sub):,} ({len(sub) / len(plans):.1%})")
    print(f"repos {sub.repo_name.nunique():,} | tasks {sub.n_tasks.sum():,} "
          f"(ignored {sub.n_ignored.sum():,}, completed or other {sub.n_tasks.sum() - sub.n_ignored.sum():,})")
    print(f"plans over 100 tasks (sent in chunks): {(sub.n_tasks > 100).sum():,}")

    # ---- pilot: check the frozen setup on this population before the full run ----------------------
    # 80 random plans + 20 large plans (>100 tasks, sent in chunks: never in the dev/eval sets),
    # none of them in the dev or eval sets. Labelled by Sonnet and Opus, compared with 41_agreement.py.
    seen = set(pd.read_parquet(OUT / "plan_dev_100.parquet").spec_id) | set(
        pd.read_parquet(OUT / "plan_eval_200.parquet").spec_id)
    pool = sub[~sub.spec_id.isin(seen)]
    large = pool[pool.n_tasks > 100].sample(20, random_state=SEED)
    rand = pool.drop(large.index).sample(80, random_state=SEED)
    pilot = pd.concat([rand.assign(stratum="random"), large.assign(stratum="large")])
    pilot.to_parquet(OUT / "plan_ignored_pilot_100.parquet")
    print(f"pilot: {len(pilot)} plans, {pilot.n_tasks.sum():,} tasks ({pilot.n_ignored.sum():,} ignored) | "
          + ", ".join(f"{k}={v}" for k, v in pilot.stratum.value_counts().items()))


if __name__ == "__main__":
    main()
