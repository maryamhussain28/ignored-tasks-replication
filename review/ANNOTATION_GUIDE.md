# Annotation guide: manual validity check

**Goal:** label 174 tasks yourself, without seeing the model's labels, so we can measure how often the model is
**correct**. Agreement between Sonnet and Opus only shows that the labels are consistent.

## How to work
1. Open `review_sheet.csv` (Excel or Numbers). One row = one task.
2. For each row, open the plan in `plan_file` (for example `plans/P001.md`) and find the task
   (`task_in_plan`, for example `T7`; it is marked `<<< REVIEW R001`).
3. Read the task **in its plan**: the heading, the parent task, notes and lines indented under it.
4. Fill in `who`, `purpose`, `production`, `plan_note`, using **exactly** the values below.
5. If you are not sure, still choose the best value, put `y` in `unsure`, and write a short reason in `note`.
6. Work in order (R001, R002, ...). Do two or three sittings of about an hour.

**Do not:** open `_key_DO_NOT_OPEN.csv`, look at the model's labels or the original repository, or change
your answers after seeing the results. Whether a task was ticked is hidden from you too, on purpose.

Rule for every label: **only what is written in the plan counts.** Do not guess what probably happened.

## who: who is the task assigned to?
| Value | When |
|---|---|
| `agent` | Default. Nothing in the text assigns it to a person. |
| `human` | The text, its heading or its parent **explicitly** says a person does it: "manually", "manual test", "by hand", "visually inspect", "[user]", "operator:", "QA team", "ask the user", a heading like "Manual QA", in any language. |
| `both` | The text explicitly allows either ("run the tests or do a manual check"), or splits the task between the agent and a person. |
| `unclear` | Not a real task ("Cover:", "Done", "N/A") or unreadable. |

"verify", "test", "check", "review", "deploy" or "approve" **alone** do not mean a person.
Writing something *for* a person (a checklist, a runbook) is `agent` (and purpose `docs`).

## purpose: what is the task for?
| Value | When |
|---|---|
| `code` | Write or change program code, configuration, build scripts, schemas, migrations, styles, assets; refactor, move or delete files. |
| `tests` | Write or change automated tests, fixtures, test data or a test plan. |
| `docs` | Write text for people: README, guides, comments, API docs, changelog, design/spec documents, checklists, runbooks. |
| `verification` | Check that it works: run tests, builds, linters, type checks, validators; manual, visual or device tests; smoke tests; reviews; acceptance checks. |
| `workflow` | Process bookkeeping: OpenSpec steps (`openspec validate`, sync specs, archive), commits, branches, PRs, merges, issue/board updates, follow-up issues. |
| `operation` | Act on systems outside the codebase: deploy, release, publish, configure secrets/accounts/cloud settings, run jobs on real systems, monitor, ask for approval, notify a team. |
| `unclear` | Not a real task. |

Tie-breakers: *writing* a test is `tests`, *running* it is `verification`. Setup steps of a manual test (start the
app, log in) are `verification`. If a task does several things, choose its main goal; if it ends with a check
("deploy to staging and verify login"), choose `verification`. The heading often shows the purpose.

## production: is the task carried out in production?
| Value | When |
|---|---|
| `yes` | **Only** if the text explicitly says production, prod, live site/URL, real users or customers, app store release, or after deployment to production. |
| `no` | Everything else (local, simulator, device, staging, CI, or no environment mentioned). |

## plan_note: does the plan give a reason or condition for this task?
Look at the task, its indented lines, its parent and its heading (a note in a heading applies to every task under it).

| Value | Meaning | When |
|---|---|---|
| `optional` | optional or conditional | "optional", "nice to have", "stretch", "if applicable", "if needed", "if X is available". |
| `deferred` | **postponed or dropped** | Put off: "later", "next release", "follow-up", "in a separate change", "postponed", "deferred". Dropped: "skipped", "out of scope", "not needed", "not required for this change", "N/A". |
| `blocked` | waiting for something not available | Needs a physical device, a deployed URL, credentials or access, hardware, a live service, or is **waiting for** another team. Postponed **and** says what it waits for -> `blocked`. |
| `other` | any other status note | "✅", "done via review", "partially done", "see #12". |
| `none` | no note | Default. |

**Three situations that look alike. Decide like this:**
| The plan says | who | plan_note | Why |
|---|---|---|---|
| "Deployment will be completed in the next release." | agent | `deferred` | The task is **put off** to later. |
| "Deployment will be handled by the operations team." | `human` | `none` | This says **who is responsible**, not that it is put off. Responsibility goes in `who`. |
| "Deployment is waiting for the operations team to grant access." | `human` | `blocked` | The task **cannot proceed** until someone else acts. |
| "Deployment is not required for this change." | agent | `deferred` | The task is **dropped** for this change. |
| "Deploy to staging if a staging server is available." | agent | `optional` | The task is **conditional**. |

Rule of thumb: *who does it* goes in `who`; *whether and when it happens* goes in `plan_note`.

For who, purpose and production, judge what the plan **asks for**, ignoring outcome notes like "DEFERRED" or "✅"
(those only count for plan_note).

## When you are done
Save `review_sheet.csv` (keep it as CSV) and run `python 43_validity.py`.
Optional, if time allows: a few days later, re-label 20 rows without looking at your first answers, to report
how consistent you are with yourself.
