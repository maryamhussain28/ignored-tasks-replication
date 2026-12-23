"""Build the two-annotator validation (two authors) from the full-run labels.

Sample (seed 2027), 150 tasks, from full-run plans NOT used in the dev, eval or pilot sets, at most 2 tasks per plan:
  Part A, representative: 50 ignored + 50 completed tasks   -> accuracy, agreement
  Part B, targeted: 15 person involved (human/both), 10 operation, 10 workflow,
          15 with a reason note (optional/deferred/blocked)  -> precision of rare labels used in M3-M5
Both annotators label the SAME 150 tasks, independently, blind to the model labels, the checkbox status and
the sample part (order shuffled).

Writes validation/annotate.html (one self-contained page: plan + task + buttons + guide; autosaves in the browser;
exports a CSV) and validation/_key_DO_NOT_OPEN.csv (model labels, status, part).

Usage: python 45_build_validation.py --run full_sonnet
       python 45_build_validation.py --run pilot_ign_sonnet --input out/plan_ignored_pilot_100.parquet --test --out <dir>
"""
import argparse
import html
import json
import re
from pathlib import Path

import pandas as pd

SEED = 2027
DIMS = ["who", "purpose", "production", "plan_note"]
PER_PLAN = 2


def md_to_html(md):
    """Tiny converter for the guide: headings, tables, bullet lists, bold, italics, code, paragraphs."""
    def inline(s):
        s = html.escape(s, quote=False)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
        return re.sub(r"\*([^*]+)\*", r"<i>\1</i>", s)
    out, lines, i = [], md.strip().split("\n"), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("## "):
            out.append(f"<h3>{inline(ln[3:])}</h3>")
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[\s\-|]+\|$", lines[i]):
                    rows.append([inline(c.strip()) for c in lines[i].strip("|").split("|")])
                i += 1
            i -= 1
            head = "".join(f"<th>{c}</th>" for c in rows[0])
            body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows[1:])
            out.append(f"<table><tr>{head}</tr>{body}</table>")
        elif ln.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{inline(lines[i][2:])}</li>")
                i += 1
            i -= 1
            out.append("<ul>" + "".join(items) + "</ul>")
        elif ln.strip():
            para = [ln]
            while i + 1 < len(lines) and lines[i + 1].strip() and not lines[i + 1][:2] in ("##", "| ", "- ") \
                    and not lines[i + 1].startswith("|"):
                i += 1
                para.append(lines[i])
            out.append(f"<p>{inline(' '.join(para))}</p>")
        i += 1
    return "\n".join(out)


def take(df, n, used, per_plan):
    rows = []
    for _, r in df.sample(frac=1, random_state=SEED).iterrows():
        if len(rows) == n:
            break
        if r.task_id in used or per_plan.get(r.spec_id, 0) >= PER_PLAN:
            continue
        rows.append(r)
        used.add(r.task_id)
        per_plan[r.spec_id] = per_plan.get(r.spec_id, 0) + 1
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--input", default="out/plan_ignored_partial.parquet")
    ap.add_argument("--out", default="validation")
    ap.add_argument("--test", action="store_true", help="do not exclude dev/eval/pilot plans (for testing only)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    plans = pd.read_parquet(a.input, columns=["spec_id", "change", "plan", "n_tasks", "n_ignored"])
    plans = plans[(plans.n_ignored > 0) & (plans.n_ignored < plans.n_tasks)]
    if not a.test:
        seen = set()
        for f in ["plan_dev_100", "plan_eval_200", "plan_ignored_pilot_100"]:
            seen |= set(pd.read_parquet(f"out/{f}.parquet", columns=["spec_id"]).spec_id)
        plans = plans[~plans.spec_id.isin(seen)]
    t = pd.read_parquet("out/llm_input.parquet", columns=["task_id", "spec_id", "order", "status"])
    lab = pd.read_parquet(f"out/llm_runs/{a.run}/labels.parquet", columns=["task_id", *DIMS, "cue"])
    d = t.merge(plans[["spec_id"]], on="spec_id").merge(lab, on="task_id")
    d = d[d.status.isin(["open", "done"])]

    used, per_plan = set(), {}
    parts = [take(d[d.status == "open"], 50, used, per_plan).assign(part="A_ignored"),
             take(d[d.status == "done"], 50, used, per_plan).assign(part="A_completed"),
             take(d[d.who.isin(["human", "both"])], 15, used, per_plan).assign(part="B_person"),
             take(d[d.purpose == "operation"], 10, used, per_plan).assign(part="B_operation"),
             take(d[d.purpose == "workflow"], 10, used, per_plan).assign(part="B_workflow"),
             take(d[d.plan_note.isin(["optional", "deferred", "blocked"])], 15, used, per_plan).assign(
                 part="B_reason")]
    s = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    s["review_id"] = [f"V{i + 1:03d}" for i in range(len(s))]
    s["tid"] = "T" + (s.order.astype(int) + 1).astype(str)

    pl = plans.set_index("spec_id")
    pkeys = {sid: f"P{i + 1:03d}" for i, sid in enumerate(s.spec_id.drop_duplicates())}
    data = {"plans": {pkeys[sid]: {"change": pl.at[sid, "change"], "text": pl.at[sid, "plan"]} for sid in pkeys},
            "tasks": []}
    for _, r in s.iterrows():
        text = pl.at[r.spec_id, "plan"]
        line = next(i for i, ln in enumerate(text.split("\n")) if f"[{r.tid}]" in ln)
        data["tasks"].append({"id": r.review_id, "plan": pkeys[r.spec_id], "tid": r.tid, "line": line})

    guide_md = Path("review/ANNOTATION_GUIDE.md").read_text()
    guide_md = guide_md[guide_md.index("## who"):guide_md.index("## When you are done")]
    page = (Path(__file__).parent / "validation_template.html").read_text()
    page = page.replace("__DATA__", json.dumps(data).replace("</", "<\\/")).replace("__GUIDE__", md_to_html(guide_md))
    (out / "annotate.html").write_text(page)
    s[["review_id", "task_id", "spec_id", "tid", "status", "part", *DIMS, "cue"]].to_csv(
        out / "_key_DO_NOT_OPEN.csv", index=False)
    print(f"{len(s)} tasks from {len(pkeys)} plans -> {out / 'annotate.html'} "
          f"({(out / 'annotate.html').stat().st_size / 1e6:.1f} MB)")
    print(s.part.value_counts().to_string())


if __name__ == "__main__":
    main()
