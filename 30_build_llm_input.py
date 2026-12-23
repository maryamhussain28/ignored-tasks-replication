"""Build the input for LLM-assisted task classification (DESIGN_v2.md).

One row per task in the analysis sample (archived, non-template, deduplicated OpenSpec plans), with the
context the classifier sees:
  change      – change name, made readable ("add-dark-mode" -> "add dark mode")
  section     – text of the nearest markdown heading above the task ("5. Manual QA")
  parent      – text of the parent task, for sub-tasks (nearest earlier task with smaller depth)
  text        – the task itself
plus analysis fields (status, position) and the C1 keyword labels (T1/T2/T3).

Re-parses tasks.md with the SAME rules as 01_build_tasks.py and checks that every task lines up with
out/tasks.parquet (same spec, order and text).

Outputs (out/):
  llm_input.parquet         all tasks
  llm_pilot_2000.parquet    1,998 pilot tasks: 1,000 random + 500 keyword-positive + 498 borderline (seed 2027).
                            2,000 are drawn; 2 borderline tasks were also drawn in `random` and keep that label.
  llm_sample_50k.parquet    50,000 random tasks for the Opus agreement run (seed 2027, disjoint from pilot)
Usage: python 30_build_llm_input.py <specmine-zenodo/data>
"""
import re
import sys
from pathlib import Path

import pandas as pd

from keyword_rules import add_tiers

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "../specmine-zenodo/data")
OUT = Path(__file__).parent / "out"
SEED = 2027
MAX_CHARS = 600  # longer task texts are cut for the LLM (flagged in `truncated`)
# borderline pilot stratum: verification/deploy wording that the keyword rules did NOT flag
VERBISH = re.compile(r"\b(verify|confirm|check|test|smoke|qa|ensure|validate|deploy|release|monitor|review|"
                     r"approve|demo|try)\w*|验证|测试|確認|確かめ", re.I)

BOX = re.compile(r"^(?P<indent>[ \t]*)[-*+]\s*\[(?P<state>.)\]\s*(?P<text>.*)$")
HEADING = re.compile(r"^(#{1,6})\s+(?P<h>.*?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


def parse(content):
    """Same walk as 01_build_tasks.parse, also keeping heading text and parent task text."""
    in_fence, heading, rows = False, "", []
    for line in content.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        h = HEADING.match(line)
        if h:
            heading = h["h"].strip("*_ ").strip()
            continue
        m = BOX.match(line)
        if m:
            rows.append([len(m["indent"].expandtabs(2)), m["text"].strip(), heading])
    if not rows:
        return []
    base = min(r[0] for r in rows)
    out, stack = [], []  # stack of (depth, text) for parent lookup
    for i, (ind, text, heading) in enumerate(rows):
        depth = (ind - base) // 2
        while stack and stack[-1][0] >= depth:
            stack.pop()
        out.append((i, text, heading, stack[-1][1] if stack else ""))
        stack.append((depth, text))
    return out


def main():
    specs = pd.read_parquet(OUT / "specs.parquet", columns=["spec_id", "repo_name", "spec_path", "change_name"])
    af = pd.read_parquet(DATA / "openspec_artifact_files.parquet",
                         columns=["repo_name", "file_path", "kind", "content", "fetch_status"],
                         filters=[("kind", "==", "tasks.md"), ("fetch_status", "==", "done")])
    af = af.merge(specs, left_on=["repo_name", "file_path"], right_on=["repo_name", "spec_path"])
    assert af.spec_id.is_unique, "one content row per spec expected"

    rows = [(r.spec_id, o, tx, hd, pa) for r in af.itertuples(index=False) for o, tx, hd, pa in parse(r.content)]
    ctx = pd.DataFrame(rows, columns=["spec_id", "order", "text_reparsed", "section", "parent"])

    t = pd.read_parquet(OUT / "tasks.parquet",
                        columns=["repo_name", "spec_id", "order", "n_items", "rel_pos", "depth", "text", "status"])
    t = t.merge(ctx, on=["spec_id", "order"], how="left", validate="one_to_one")
    mismatch = (t.text != t.text_reparsed).sum()
    print(f"tasks {len(t):,} | context mismatches {mismatch}")
    assert mismatch == 0, "re-parse does not line up with tasks.parquet"
    t = t.drop(columns="text_reparsed")

    t = t.merge(specs[["spec_id", "change_name"]], on="spec_id", how="left")
    # 01_build_tasks.py's ARCHIVE pattern misses undated archive folders ("archive/add-x/tasks.md") and
    # nested ones ("archive/2025-12-24-x/x/tasks.md"): 1,481 changes. Take the name from the folder that
    # holds tasks.md instead. Fixed here, not in 01, so the dedup order (which uses archive dates) and the
    # analysis sample stay exactly the same.
    from_path = (t.spec_id.str.extract(r"(?i)/([^/]+)/tasks\.md$")[0]
                 .str.replace(r"^\d{4}-\d{2}-\d{2}-", "", regex=True))
    t["change_name"] = t.change_name.fillna(from_path)
    t["change"] = t.change_name.fillna("").str.replace(r"[-_]+", " ", regex=True)
    t["truncated"] = t.text.str.len() > MAX_CHARS
    t["text_llm"] = t.text.str.slice(0, MAX_CHARS)
    t = t.sort_values(["spec_id", "order"]).reset_index(drop=True)
    t.insert(0, "task_id", [f"t{i:07d}" for i in range(len(t))])
    add_tiers(t)  # C1 labels on the full text

    cols = ["task_id", "repo_name", "spec_id", "change", "section", "parent", "text_llm", "truncated",
            "status", "order", "n_items", "rel_pos", "depth", "T1", "T2", "T3"]
    t = t[cols]
    t.to_parquet(OUT / "llm_input.parquet")

    # pilot: random tasks alone hold ~1% keyword positives, too few to judge agreement on the cases that
    # matter, so the pilot has three labelled strata. Prevalence estimates use the `random` stratum only.
    verbish = t.text_llm.str.contains(VERBISH) & ~t.T3
    pilot = pd.concat([
        t.sample(1000, random_state=SEED).assign(stratum="random"),
        t[t.T3].sample(500, random_state=SEED).assign(stratum="keyword_positive"),
        t[verbish].sample(500, random_state=SEED).assign(stratum="borderline"),
    ])
    pilot = pilot[~pilot.index.duplicated()]
    rest = t.drop(pilot.index)
    big = rest.sample(50000, random_state=SEED)
    pilot.to_parquet(OUT / "llm_pilot_2000.parquet")
    big.to_parquet(OUT / "llm_sample_50k.parquet")

    # ---- summary -------------------------------------------------------------------------------------
    approx_chars = (t.change.str.len() + t.section.str.len() + t.parent.str.len().clip(upper=MAX_CHARS)
                    + t.text_llm.str.len())
    print(f"specs {t.spec_id.nunique():,} | repos {t.repo_name.nunique():,}")
    print("status:", t.status.value_counts().to_dict())
    print(f"with section heading {(t.section != '').mean():.1%} | sub-tasks with parent {(t.parent != '').mean():.1%}"
          f" | truncated {t.truncated.sum():,}")
    print(f"context+text chars per task: mean {approx_chars.mean():.0f}, total {approx_chars.sum()/1e6:.0f}M")
    print(f"keyword C1: T1 {t.T1.sum():,}  T2 {t.T2.sum():,}  T3 {t.T3.sum():,}")
    print("pilot strata:", pilot.stratum.value_counts().to_dict(),
          f"| keyword T3 positives {int(pilot.T3.sum())}, open {int((pilot.status=='open').sum())}")
    print(f"sample 50k : T2 positives {big.T2.sum():,}")


if __name__ == "__main__":
    main()
