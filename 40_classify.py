"""LLM classification of plan tasks, one request per WHOLE PLAN (prompt v3 and later).

Input: a plan file from 32_build_plan_input.py (one row per tasks.md, checkboxes replaced by [T1], [T2] ...).
Each request holds one entire plan and asks for labels for every task ID in it. Plans with more than
CHUNK tasks are sent several times (full plan each time), each request asking for the next CHUNK IDs,
so the answer never gets too long. Requests go to the Message Batches API (50% price); the system
prompt (classify_prompt.py) is the same for every request and is cached.

Usage (from this folder, with ANTHROPIC_API_KEY set in the terminal):
  python 40_classify.py dry-run  --input out/plan_dev_100.parquet            # no API call, shows cost
  python 40_classify.py submit   --input out/plan_dev_100.parquet --model sonnet --run dev_sonnet
  python 40_classify.py status   --run dev_sonnet
  python 40_classify.py collect  --run dev_sonnet      # writes out/llm_runs/dev_sonnet/labels.parquet
  python 40_classify.py retry    --run dev_sonnet      # re-runs failed requests one by one (not batched)

Each run lives in out/llm_runs/<run>/ : groups.json (settings + which task IDs each request covers),
batches.json (batch IDs), labels.parquet (one row per task), usage.csv (tokens per request),
failed.json (requests still without labels), observations.csv (prompt v4+: the model's free-text
observation per request, read and grouped by hand).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from classify_prompt import DIMENSIONS, OUTPUT_SCHEMA, PROMPT_VERSION, SYSTEM_PROMPT

MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5"}
# USD per million tokens, standard API (batch = half). Cache write = 1.25x input.
PRICES = {
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50, "cache_read": 0.01},
    "claude-sonnet-5-5": {"in": 2.0, "out": 10.0, "cache_read": 0.10},
    "claude-opus-5-5": {"in": 4.0, "out": 20.0, "cache_read": 0.20},
}
CHUNK = 100                # at most this many task IDs labelled per request
MAX_TOKENS = 16000         # 100 labels need ~4K tokens; the rest is room for thinking
EFFORT = "low"             # simple classification
REQUESTS_PER_BATCH = 5_000  # whole plans are larger than single tasks; stays well under 256 MB
TASKS_FILE = Path("out/llm_input.parquet")  # maps (plan, position) -> task_id
RUNS = Path("out/llm_runs")
N_ALL_PLANS = 69_860


def make_requests(plans):
    """[[spec_id, first_id, last_id], ...] with IDs 1-based and at most CHUNK per request."""
    return [[p.spec_id, s, min(s + CHUNK - 1, p.n_tasks)]
            for p in plans.itertuples() for s in range(1, p.n_tasks + 1, CHUNK)]


def user_message(plan, first, last):
    return (f"Change: {plan.change}\n"
            f"Label tasks T{first} to T{last} ({last - first + 1} tasks).\n\n"
            f"<plan>\n{plan.plan}\n</plan>")


def request_params(model, plan, first, last):
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": user_message(plan, first, last)}],
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
    }


def load_plans(path):
    return pd.read_parquet(path).set_index("spec_id", drop=False)


def run_dir(run):
    d = RUNS / run
    d.mkdir(parents=True, exist_ok=True)
    return d


def client():
    import anthropic
    return anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment


# ---------------------------------------------------------------- commands
def cmd_dry_run(a):
    """No API call: show what the model will see and estimate the cost."""
    plans = load_plans(a.input)
    reqs = make_requests(plans)
    sid, f, l = reqs[0]
    msg = user_message(plans.loc[sid], f, l)
    print("Request 1, as the model sees it (first 1,500 characters):\n")
    print(msg[:1500] + ("\n..." if len(msg) > 1500 else ""))
    n_tasks = int(plans.n_tasks.sum())
    in_chars = sum(len(user_message(plans.loc[s], f, l)) for s, f, l in reqs)
    in_tok, out_tok, sys_tok = in_chars / 3.2, n_tasks * 38 + len(reqs) * 50, len(SYSTEM_PROMPT) / 4
    print(f"\n{len(plans):,} plans, {n_tasks:,} tasks -> {len(reqs):,} requests")
    print(f"system prompt ~{sys_tok:,.0f} tokens (cached) | plan input ~{in_tok:,.0f} tokens | "
          f"output ~{out_tok:,.0f} tokens (rough guess: 38 per task + 50 per request for the observation; thinking not counted)")
    for name in ["sonnet", "opus"]:
        p = PRICES[MODELS[name]]
        usd = 0.5 * (in_tok * p["in"] + len(reqs) * sys_tok * p["cache_read"] + out_tok * p["out"]) / 1e6
        print(f"  {name}: ~${usd:.2f} for this input (batch price); "
              f"x{N_ALL_PLANS / len(plans):.0f} for all plans ~${usd * N_ALL_PLANS / len(plans):,.0f}")
    print("The real cost is measured from the API's token counts after `collect`.")


def cmd_submit(a):
    model = MODELS[a.model]
    plans = load_plans(a.input)
    d = run_dir(a.run)
    reqs = make_requests(plans)
    meta = {"model": model, "input": a.input, "prompt_version": PROMPT_VERSION,
            "chunk": CHUNK, "effort": EFFORT, "requests": reqs}
    batch_ids = []
    if (d / "batches.json").exists():
        # Resume a submission that stopped halfway, but only if nothing about the run has changed.
        if json.loads((d / "groups.json").read_text()) != meta:
            sys.exit(f"{d} holds a different run (model, input, prompt or chunking changed). Use a new --run name.")
        batch_ids = json.loads((d / "batches.json").read_text())
        if len(batch_ids) * REQUESTS_PER_BATCH >= len(reqs):
            sys.exit(f"run '{a.run}' was already fully submitted ({len(batch_ids)} batches). Use `status`.")
        print(f"resuming: {len(batch_ids)} batch(es) already submitted")
    else:
        (d / "groups.json").write_text(json.dumps(meta))

    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    c = client()
    for start in range(len(batch_ids) * REQUESTS_PER_BATCH, len(reqs), REQUESTS_PER_BATCH):
        batch = [Request(custom_id=f"r{i:06d}",
                         params=MessageCreateParamsNonStreaming(
                             **request_params(model, plans.loc[reqs[i][0]], reqs[i][1], reqs[i][2])))
                 for i in range(start, min(start + REQUESTS_PER_BATCH, len(reqs)))]
        b = c.messages.batches.create(requests=batch)
        batch_ids.append(b.id)
        print(f"submitted {b.id}: {len(batch):,} requests")
        (d / "batches.json").write_text(json.dumps(batch_ids))
    print(f"run '{a.run}': {len(plans):,} plans, {int(plans.n_tasks.sum()):,} tasks, "
          f"{len(reqs):,} requests, model {model}")


def cmd_status(a):
    c = client()
    for bid in json.loads((run_dir(a.run) / "batches.json").read_text()):
        b = c.messages.batches.retrieve(bid)
        rc = b.request_counts
        print(f"{bid}: {b.processing_status}  processing={rc.processing} succeeded={rc.succeeded} "
              f"errored={rc.errored} expired={rc.expired} canceled={rc.canceled}")


def parse_answer(text, spec_id, first, last):
    """Check the model's answer covers exactly T{first}..T{last} with valid labels.
    Returns (rows, problem or None, observation). Rows carry spec_id and order (0-based position in the plan)."""
    try:
        ans = json.loads(text)
        res, obs = ans["results"], (ans.get("observation") or "").strip()
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as e:
        return [], f"bad json: {e}", ""
    expected = [f"T{i}" for i in range(first, last + 1)]
    got = [r.get("id") for r in res]
    if sorted(got, key=str) != sorted(expected, key=str):
        missing, extra = set(expected) - set(got), set(got) - set(expected)
        return [], f"ids mismatch: {len(missing)} missing, {len(extra)} extra, {len(got)} returned", obs
    rows = [{"spec_id": spec_id, "order": int(r["id"][1:]) - 1, **{k: r[k] for k in [*DIMENSIONS, "cue"]}}
            for r in res]
    if any(r[dim] not in vals for r in rows for dim, vals in DIMENSIONS.items()):
        return [], "invalid label", obs
    return rows, None, obs


def usage_row(rid, msg):
    u = msg.usage
    return {"request": rid, "input": u.input_tokens, "output": u.output_tokens,
            "cache_write": u.cache_creation_input_tokens or 0,
            "cache_read": u.cache_read_input_tokens or 0, "stop_reason": msg.stop_reason}


def text_of(msg):
    return next((b.text for b in msg.content if b.type == "text"), "")


def save_observations(d, obs, batched):
    """observations.csv: one row per request with a non-empty observation. Idempotent like usage.csv."""
    new = pd.DataFrame(obs, columns=["request", "spec_id", "first", "last", "observation"])
    new["batched"] = batched
    if (d / "observations.csv").exists():
        old = pd.read_csv(d / "observations.csv")
        old = old[~old.batched] if batched else old[~old.request.isin(new.request)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(d / "observations.csv", index=False)
    print(f"observations: {len(new):,} requests with a free-text observation -> {d / 'observations.csv'}")


def save(d, meta, labels, usage, failed, batched):
    """Merge new labels and usage into the run folder. Safe to call again (e.g. `collect` twice):
    batch usage is replaced, not appended, and failed.json lists only requests still without labels."""
    cols = ["spec_id", "order", *DIMENSIONS, "cue"]
    lab = pd.DataFrame(labels, columns=cols + (["served_by"] if labels and "served_by" in labels[0] else []))
    ids = pd.read_parquet(TASKS_FILE, columns=["task_id", "spec_id", "order"])
    lab = ids.merge(lab, on=["spec_id", "order"], how="inner", validate="one_to_one")
    if (d / "labels.parquet").exists():  # keep earlier results (e.g. collect, then retry)
        old = pd.read_parquet(d / "labels.parquet")
        lab = pd.concat([old[~old.task_id.isin(lab.task_id)], lab], ignore_index=True)
    lab["model"], lab["prompt_version"] = meta["model"], meta["prompt_version"]
    lab.to_parquet(d / "labels.parquet", index=False)

    us = pd.DataFrame(usage, columns=["request", "input", "output", "cache_write", "cache_read", "stop_reason"])
    us["batched"] = batched
    if (d / "usage.csv").exists():
        old_us = pd.read_csv(d / "usage.csv")
        if batched:  # a new `collect` re-reads every batch result: drop the old batch rows
            old_us = old_us[~old_us.batched]
        us = pd.concat([old_us, us], ignore_index=True)
    us.to_csv(d / "usage.csv", index=False)

    done = set(zip(lab.spec_id, lab.order))
    still = {}
    for rid, why in failed.items():
        sid, f, l = meta["requests"][int(rid[1:])]
        if not all((sid, o - 1) in done for o in range(f, l + 1)):
            still[rid] = why
    (d / "failed.json").write_text(json.dumps(still, indent=1))
    n_tasks = sum(l - f + 1 for _, f, l in meta["requests"])
    print(f"labels: {len(lab):,} of {n_tasks:,} tasks; failed requests now: {len(still)}")
    for dim in DIMENSIONS:
        print(f"{dim}: " + ", ".join(f"{k}={v}" for k, v in lab[dim].value_counts().items()))
    print_cost(meta["model"], us)


def print_cost(model, us):
    p = PRICES[model]
    disc = us["batched"].map({True: 0.5, False: 1.0})
    usd = disc * (us.input * p["in"] + us.cache_write * p["in"] * 1.25
                  + us.cache_read * p["cache_read"] + us.output * p["out"]) / 1e6
    print(f"cost so far: ${usd.sum():.2f}  (tokens in={us.input.sum():,} cache_w={us.cache_write.sum():,} "
          f"cache_r={us.cache_read.sum():,} out={us.output.sum():,})")


def cmd_collect(a):
    d = run_dir(a.run)
    meta = json.loads((d / "groups.json").read_text())
    c = client()
    labels, usage, failed, obs = [], [], {}, []
    for bid in json.loads((d / "batches.json").read_text()):
        b = c.messages.batches.retrieve(bid)
        if b.processing_status != "ended":
            sys.exit(f"{bid} is still {b.processing_status}; run `status` and try later.")
        for r in c.messages.batches.results(bid):
            sid, f, l = meta["requests"][int(r.custom_id[1:])]
            if r.result.type != "succeeded":
                failed[r.custom_id] = r.result.type
                continue
            msg = r.result.message
            usage.append(usage_row(r.custom_id, msg))
            if msg.stop_reason != "end_turn":
                failed[r.custom_id] = f"stop_reason={msg.stop_reason}"
                continue
            rows, problem, o = parse_answer(text_of(msg), sid, f, l)
            if problem:
                failed[r.custom_id] = problem
            elif o:
                obs.append([r.custom_id, sid, f, l, o])
            labels += rows
    save(d, meta, labels, usage, failed, batched=True)
    save_observations(d, obs, batched=True)
    if failed:
        print("Some requests failed (see failed.json). Run `retry` to re-run them one by one.")


def cmd_retry(a):
    """Re-run failed requests one by one (not batched: full price, but only a few requests).
    Sonnet/Opus use server-side fallbacks (not allowed in batches): a refused request is re-run on a
    fallback model and the serving model is recorded in `served_by`.
    --chunk N re-asks each failed request in smaller ID ranges (N IDs each; same plan, same prompt), for
    requests whose answer keeps skipping or adding IDs. A request counts as fixed only when every range succeeds."""
    d = run_dir(a.run)
    meta = json.loads((d / "groups.json").read_text())
    plans = load_plans(meta["input"])
    failed = json.loads((d / "failed.json").read_text())
    if not failed:
        sys.exit("No failed requests to retry.")
    c = client()
    labels, usage, still, obs = [], [], {}, []
    for rid in failed:
        sid, f, l = meta["requests"][int(rid[1:])]
        step = a.chunk or (l - f + 1)
        for ff in range(f, l + 1, step):
            ll = min(ff + step - 1, l)
            sub = rid if (ff, ll) == (f, l) else f"{rid}_T{ff}-{ll}"
            p = request_params(meta["model"], plans.loc[sid], ff, ll)
            if meta["model"] == MODELS["haiku"]:
                msg = c.messages.create(**p)
            else:
                msg = c.beta.messages.create(**p, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            usage.append(usage_row(sub, msg))
            rows, problem, o = parse_answer(text_of(msg), sid, ff, ll) if msg.stop_reason == "end_turn" else \
                ([], f"stop_reason={msg.stop_reason}", "")
            if problem:
                still[rid] = f"{sub}: {problem}"
                continue
            for r in rows:
                r["served_by"] = msg.model
            labels += rows
            if o:
                obs.append([sub, sid, ff, ll, o])
            time.sleep(0.2)
    save(d, meta, labels, usage, still, batched=False)
    save_observations(d, obs, batched=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry-run", "submit", "status", "collect", "retry"])
    ap.add_argument("--input", default="out/plan_dev_100.parquet")
    ap.add_argument("--model", choices=list(MODELS), default="sonnet")
    ap.add_argument("--run")
    ap.add_argument("--chunk", type=int, help="retry only: re-ask failed requests in ranges of this many IDs")
    a = ap.parse_args()
    if a.cmd != "dry-run" and not a.run:
        ap.error("--run is required")
    if a.cmd == "submit" and "eval" in a.input and PROMPT_VERSION.startswith("v3-") and not a.run.startswith("eval"):
        ap.error("evaluation-set runs must be named eval_<model> (keeps dev and eval apart)")
    {"dry-run": cmd_dry_run, "submit": cmd_submit, "status": cmd_status,
     "collect": cmd_collect, "retry": cmd_retry}[a.cmd](a)


if __name__ == "__main__":
    main()
