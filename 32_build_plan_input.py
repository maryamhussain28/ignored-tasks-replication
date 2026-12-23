"""Build the WHOLE-PLAN input for LLM classification (prompt v3, 2026-12-06).

One row per archived plan (tasks.md) in the analysis sample. The model reads the entire file, so it
sees headings, notes, continuation lines and neighbouring tasks, exactly as a human reader would.

Before sending, every task checkbox is replaced by an ID:  "- [x] 2.1 Add tests"  ->  "- [T5] 2.1 Add tests"
  * the IDs let us map each answer back to one task (T1 = first task in the file, as in tasks.parquet);
  * the checkbox state (done / open) is HIDDEN from the model, so labels cannot depend on it. This
    matters because RQ3 compares open rates between label groups.
Checkboxes inside code fences are not tasks (same rule as 01_build_tasks.py) and are left unchanged.

Outputs (out/):
  plan_input.parquet     all 69,860 plans
  plan_dev_100.parquet   prompt-development set: 70 random plans + 30 plans with a keyword (T2) task
  plan_eval_200.parquet  evaluation set, disjoint from dev: 150 random + 50 keyword plans.
                         NOT looked at until the prompt is frozen.
Strata: `random` plans describe the dataset; `keyword` plans are oversampled so that enough human
tasks are present to measure agreement on them.

Usage: python 32_build_plan_input.py <specmine-zenodo/data>
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "../specmine-zenodo/data")
OUT = Path(__file__).parent / "out"
SEED = 2027

BOX = re.compile(r"^(?P<indent>[ \t]*)[-*+]\s*\[(?P<state>.)\]\s*(?P<text>.*)$")  # as in 01_build_tasks.py
FENCE = re.compile(r"^\s*(```|~~~)")


def mark(content):
    """Replace each task checkbox with [T1], [T2], ... Returns (marked text, list of task texts)."""
    in_fence, lines, texts = False, [], []
    for line in content.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            m = BOX.match(line)
            if m:
                texts.append(m["text"].strip())
                s, e = m.start("state") - 1, m.end("state") + 1  # the "[x]" brackets
                line = f"{line[:s]}[T{len(texts)}]{line[e:]}"
        lines.append(line)
    return "\n".join(lines), texts


def main():
    tasks = pd.read_parquet(OUT / "llm_input.parquet",
                            columns=["task_id", "repo_name", "spec_id", "change", "order", "text_llm", "T2"])
    per_plan = tasks.groupby("spec_id").agg(repo_name=("repo_name", "first"), change=("change", "first"),
                                            n_tasks=("order", "size"), n_keyword=("T2", "sum"))

    specs = pd.read_parquet(OUT / "specs.parquet", columns=["spec_id", "repo_name", "spec_path"])
    af = pd.read_parquet(DATA / "openspec_artifact_files.parquet",
                         columns=["repo_name", "file_path", "kind", "content", "fetch_status"],
                         filters=[("kind", "==", "tasks.md"), ("fetch_status", "==", "done")])
    af = af.merge(specs, left_on=["repo_name", "file_path"], right_on=["repo_name", "spec_path"])
    assert af.spec_id.is_unique and len(af) == len(per_plan), "one tasks.md per plan expected"

    # ---- mark every file and check it lines up with the task table ---------------------------------
    first_text = tasks.sort_values("order").groupby("spec_id").text_llm.apply(list)
    rows, bad = [], 0
    for r in af.itertuples(index=False):
        marked, texts = mark(r.content)
        expected = first_text[r.spec_id]
        if len(texts) != len(expected) or any(t[:600] != e for t, e in zip(texts, expected)):
            bad += 1
        rows.append((r.spec_id, marked))
    print(f"plans {len(rows):,} | not lining up with llm_input: {bad}")
    assert bad == 0, "task IDs would not map to the right tasks"

    plans = pd.DataFrame(rows, columns=["spec_id", "plan"]).merge(per_plan, on="spec_id")
    plans["chars"] = plans.plan.str.len()
    plans["has_keyword"] = plans.n_keyword > 0
    plans = plans.sort_values("spec_id").reset_index(drop=True)
    plans.to_parquet(OUT / "plan_input.parquet")

    # ---- dev and eval sets (disjoint) ---------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(plans))          # one random order of all plans
    kw = plans.has_keyword.to_numpy()
    rand_idx = order[:220]                       # first 220 in the random order
    kw_idx = [i for i in order[220:] if kw[i]][:80]  # next 80 plans that contain a keyword task
    dev = pd.concat([plans.iloc[rand_idx[:70]].assign(stratum="random"),
                     plans.iloc[kw_idx[:30]].assign(stratum="keyword")])
    ev = pd.concat([plans.iloc[rand_idx[70:]].assign(stratum="random"),
                    plans.iloc[kw_idx[30:]].assign(stratum="keyword")])
    assert not set(dev.spec_id) & set(ev.spec_id)
    dev.to_parquet(OUT / "plan_dev_100.parquet")
    ev.to_parquet(OUT / "plan_eval_200.parquet")

    # ---- summary -----------------------------------------------------------------------------------
    print(f"chars per plan: median {plans.chars.median():.0f}, max {plans.chars.max():,}, "
          f"total {plans.chars.sum() / 1e6:.0f}M | plans with a keyword task {plans.has_keyword.mean():.1%}")
    for name, s in [("dev", dev), ("eval", ev)]:
        print(f"{name}: {len(s)} plans, {s.n_tasks.sum():,} tasks, {s.n_keyword.sum()} keyword tasks | "
              + ", ".join(f"{k}={v}" for k, v in s.stratum.value_counts().items()))


if __name__ == "__main__":
    main()
