"""Step 1: parse every archived OpenSpec tasks.md into one row per checklist item.

Input : SpecMine v1.0 (July 2026 snapshot), data/openspec_artifact_files.parquet, data/spec_files.parquet
Output: out/tasks.parquet (one row per task), out/specs.parquet (one row per archived spec)

Usage : python 01_build_tasks.py <path-to-specmine-zenodo/data>
"""
import re
import sys
from pathlib import Path

import pandas as pd

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "../specmine-zenodo/data")
OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

BOX = re.compile(r"^(?P<indent>[ \t]*)[-*+]\s*\[(?P<state>.)\]\s*(?P<text>.*)$")
HEADING = re.compile(r"^#{1,6}\s")
FENCE = re.compile(r"^\s*(```|~~~)")
ARCHIVE = re.compile(r"/archive/(?P<date>\d{4}-\d{2}-\d{2})-(?P<name>[^/]+)/tasks\.md$")
ACTIVE = re.compile(r"openspec/changes/(?P<name>[^/]+)/tasks\.md$")

DONE_STATES = {"x", "X"}
OPEN_STATES = {" "}
# anything else ([~] [-] [/] ...) is an explicit, non-standard status the developer typed


def parse(content):
    """Yield (order, depth, state, text, section) for each checkbox line outside code fences."""
    in_fence, section, rows = False, 0, []
    for line in content.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if HEADING.match(line):
            section += 1
            continue
        m = BOX.match(line)
        if m:
            indent = len(m["indent"].expandtabs(2))
            rows.append((indent, m["state"], m["text"].strip(), section))
    if not rows:
        return []
    base = min(r[0] for r in rows)
    return [(i, (ind - base) // 2, st, tx, sec) for i, (ind, st, tx, sec) in enumerate(rows)]


def main():
    af = pd.read_parquet(DATA / "openspec_artifact_files.parquet",
                         columns=["repo_name", "file_path", "kind", "content", "content_sha", "fetch_status"])
    tf = af[(af.kind == "tasks.md") & (af.fetch_status == "done") & af.content.notna()].copy()

    # repo metadata for exclusions / controls
    sf = pd.read_parquet(DATA / "spec_files.parquet",
                         columns=["repo_name", "repo_is_template", "repo_stars", "repo_fork", "owner_type"])
    repo = sf.groupby("repo_name").agg(is_template=("repo_is_template", "max"), stars=("repo_stars", "max"),
                                       is_fork=("repo_fork", "max"), owner_type=("owner_type", "first"))
    repo.to_parquet(OUT / "repos.parquet")

    tf["archived"] = tf.file_path.str.contains("/archive/")
    arch = tf.file_path.str.extract(ARCHIVE)
    act = tf.file_path.str.extract(ACTIVE)
    tf["archive_date"] = pd.to_datetime(arch["date"], errors="coerce")
    tf["change_name"] = arch["name"].fillna(act["name"])

    # funnel bookkeeping
    funnel = {"tasks.md fetched": len(tf), "archived": int(tf.archived.sum())}

    rows = []
    for r in tf.itertuples(index=False):
        for order, depth, st, text, sec in parse(r.content):
            rows.append((r.repo_name, r.file_path, r.content_sha, r.archived, order, depth, st, text, sec))
    tasks = pd.DataFrame(rows, columns=["repo_name", "spec_path", "content_sha", "archived", "order", "depth",
                                        "state", "text", "section"])
    tasks["status"] = tasks.state.map(lambda s: "done" if s in DONE_STATES else "open" if s in OPEN_STATES
                                      else "other_marker")
    tasks.to_parquet(OUT / "tasks_all.parquet")  # active + archived (needed for re-planning check)

    # ---- analysis sample: archived, deduplicated, non-template --------------------------------
    a = tf[tf.archived].copy()
    a = a.merge(repo[["is_template"]], left_on="repo_name", right_index=True, how="left")
    funnel["archived, non-template"] = int((a.is_template != 1).sum())
    a = a[a.is_template != 1]
    a = a.sort_values(["content_sha", "archive_date"]).drop_duplicates("content_sha", keep="first")
    funnel["…, deduplicated by content"] = len(a)

    at = tasks[tasks.spec_path.isin(a.file_path) & tasks.content_sha.isin(a.content_sha) & tasks.archived]
    at = at.merge(a[["repo_name", "file_path"]], left_on=["repo_name", "spec_path"],
                  right_on=["repo_name", "file_path"]).drop(columns="file_path")
    at["spec_id"] = at.repo_name + "::" + at.spec_path
    n = at.groupby("spec_id").order.transform("size")
    funnel["…, with >=1 checkbox"] = len(at[["repo_name", "spec_path"]].drop_duplicates())

    at = at.assign(n_items=n, rel_pos=at.order / (n - 1).clip(lower=1), is_last=at.order == n - 1,
                   is_first=at.order == 0)
    at["ignored"] = at.status == "open"

    specs = at.groupby(["repo_name", "spec_path"]).agg(
        n_items=("order", "size"), n_done=("status", lambda s: (s == "done").sum()),
        n_open=("status", lambda s: (s == "open").sum()),
        n_other=("status", lambda s: (s == "other_marker").sum())).reset_index()
    specs = specs.merge(a[["repo_name", "file_path", "archive_date", "change_name"]],
                        left_on=["repo_name", "spec_path"], right_on=["repo_name", "file_path"]).drop(columns="file_path")
    specs["spec_id"] = specs.repo_name + "::" + specs.spec_path
    specs["completion"] = specs.n_done / specs.n_items
    specs["outcome"] = pd.cut(specs.n_open / specs.n_items, [-1, 0, 0.999999, 1],
                              labels=["complete", "partial", "fully_open"])
    # a spec with zero done and only non-standard markers is not "fully open"
    at.to_parquet(OUT / "tasks.parquet")
    specs.to_parquet(OUT / "specs.parquet")
    pd.Series(funnel).to_csv(OUT / "funnel.csv", header=["n"])
    print(pd.Series(funnel))
    print(at.status.value_counts())


if __name__ == "__main__":
    main()
