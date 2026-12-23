# Codebook for manual validation

Two raters label every item **independently**. Do not look at the `*_key.csv` files or the other rater's sheet until both are finished. Afterwards, discuss disagreements and record a consensus label. Report Cohen's kappa *before* that discussion.

Save your sheet as `V1_task_type_<initials>.csv` / `V2_scenario_<initials>.csv`, filling the `rater_label` column with one of the codes below.

---

## V1 — Task type (300 items, text only, about 1 hour)

Pick the **single best** label for what the task asks someone to do.

| Code | Use when the task… | Examples |
|---|---|---|
| `implementation` | changes production code, config, schema, UI, or infrastructure-as-code | "Add `updateStatus()` to the repository", "Remove the unused constant" |
| `test_writing` | writes, updates, or migrates automated tests or fixtures | "Add unit tests for the parser", "Migrate `Foo.test.tsx` to the new mock" |
| `verification` | runs or checks something automatically, without writing new code | "Run `npm test` and confirm it passes", "Verify icon paths match the manifest", "`openspec validate --strict`" |
| `manual_human` | needs a human or the outside world: manual or device testing, deploying to a real environment, monitoring production, sign-off or approval | "Manually test dark mode", "Deploy to staging", "Get approval from the product owner" |
| `workflow` | is a process step around the change itself: archive the change, commit, push, open or merge a PR, tag a release | "`openspec archive add-foo`", "Commit and push to main", "Open a PR" |
| `documentation` | writes or updates prose: docs, README, changelog, docstrings, markdown | "Document the `--context` flag in the README" |

Tie-breakers: if a task both writes tests and runs them, choose `test_writing`. If it says to verify *manually*, choose `manual_human`. "Validate and archive the change" is `workflow`. Task text that is not English: use a translator.

---

## V2 — Why was this task left unchecked? (120 items, about 5 minutes each)

Each row is one unchecked task in an **archived** OpenSpec change. Open `tasks_md_url` and `change_dir_url`, then look for the work in the repository (code search, the files the task names, `git log`/blame of those files around the archive date in the path).

| Code | Meaning | Evidence that justifies it |
|---|---|---|
| `DONE_UNCHECKED` | The work exists; only the checkbox was not updated | The named file/function/test exists **and** was created or changed close to the change's archive date. Or the behaviour described is clearly present. |
| `DEFERRED` | Deliberately postponed, made optional, or dropped | The task text or the proposal/design says optional, later, out of scope, superseded. Or a later change re-plans it. Or the code base moved in another direction (e.g. the feature it targets was removed). |
| `NOT_DONE` | No sign the work was ever done | The file, test, or behaviour is absent and nothing marks it as deferred. For `manual_human` or `verification` tasks: no trace (no log, CI result, or note) shows it was performed. |
| `UNCLEAR` | Cannot decide in about 10 minutes | Vague task, history not available, repository deleted or private |

Also fill in:
- `evidence`: one line naming what you looked at (e.g. "`src/foo.ts` added in commit abc123 two days before archive").
- `minutes_spent`: rough time per item, which goes in the paper's method section.

Note: a verification or manual task (e.g. "run the test suite") usually leaves no trace. Label it `NOT_DONE` only if the task required an artefact (a report, a screenshot, a CI configuration). Otherwise use `UNCLEAR`. That keeps the `NOT_DONE` rate a conservative estimate.
