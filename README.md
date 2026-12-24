# Replication package: *What is Left Unchecked? Understanding Ignored Tasks in Archived OpenSpec Plans*

This package contains the code, prompt and derived labels behind every number, table and figure in the paper.
It does not redistribute task text: all text comes from **SpecMine v1.0** and is rebuilt by the scripts below.

## Contents

| Path | What it is |
|---|---|
| `01_build_tasks.py` | Parses every `tasks.md` in SpecMine; applies the dataset filters of Section III-A (archived, non-template, deduplicated, ≥1 checkbox). |
| `30_build_llm_input.py` | One row per task with its plan context (change name, heading, parent task) and checkbox status. |
| `32_build_plan_input.py` | Whole-plan inputs for labelling; draws the prompt-development (100) and evaluation (200) plan sets. |
| `33_build_ignored_sample.py` | Plans with ≥1 ignored task; draws the 100-plan pilot. |
| `34_build_partial_sample.py` | The 9,222 partly completed plans used for RQ2 and RQ3. |
| `35_reference_sample_250.py` | Draws `reference_sample_250.csv` (see below). |
| `classify_prompt.py` | The frozen labelling prompt (v4) and the allowed label values. |
| `40_classify.py` | Blinding (checkboxes replaced by task IDs `[T1]`, `[T2]`, …), batch submission, output validation, label collection. |
| `41_agreement.py` | Sonnet vs Opus agreement on the pilot (Cohen's κ, plan-level bootstrap CIs). |
| `42_pilot_kappa_merged.py` | Pilot κ for plan notes as analysed (`other` counted as `none`). |
| `45_build_validation.py` | Draws the 150-task human-validation sample (Section III-C). |
| `47_validation_kappa.py` | Agreement between the two human annotators (Cohen's κ, raw agreement). |
| `48_model_vs_humans.py` | Model labels vs each annotator and vs the tasks where both annotators agree. |
| `50_analysis.py` | RQ1 prevalence; RQ2/RQ3 ignore rates, shares, Mantel–Haenszel ORs with RBG CIs, ≤5-plans-per-repository robustness. |
| `51_check_mh_strata.py` | Recomputes every MH OR and RBG CI by hand and reports which plans contribute to each comparison. |
| `52_rq3_figure.py` | Fig. 4. |
| `53_rq3_other_notes.py` | RQ3: ignored tasks with an `other` note and the worst-case share without a reason. |
| `keyword_rules.py` | Keyword flags used only for the prompt-development checks. |
| `out/llm_runs/<run>/labels.parquet` | Model labels: one row per task (`task_id`, `spec_id`, `order`, `who`, `purpose`, `production`, `plan_note`, `cue`). `cue` is the short phrase the model cited as evidence. |
| `out/llm_runs/<run>/groups.json`, `usage.csv` | Run settings (model, prompt version, input file, which tasks each request covered) and token usage. |
| `out/*_ids.csv` | Plan IDs of the prompt-development, evaluation, pilot and RQ2/RQ3 samples. |
| `out/analysis_full_sonnet/`, `out/llm_runs/agreement_*.json`, `out/funnel.csv` | Expected outputs, for checking a re-run. |
| `review/ANNOTATION_GUIDE.md`, `validation/CODEBOOK.md` | Label definitions given to the model and to the human annotators. |
| `validation/annotator_A.csv`, `annotator_B.csv`, `model_labels.csv` | Human-validation labels of the two annotators and the model's labels for the same 150 tasks (see below). |
| `reference_sample_250.csv` | 250 randomly drawn ignored tasks with their model labels (see below). |

Runs: `full_sonnet` = Claude Sonnet 5.5 on the 9,222 plans (RQ2/RQ3); `pilot_ign_sonnet` / `pilot_ign_opus` = the 100-plan pilot labelled by Sonnet 5.5 and Opus 5.5.

## Re-running

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
# SpecMine v1.0: place openspec_artifact_files.parquet and spec_files.parquet in <data>
python 01_build_tasks.py <data>
python 30_build_llm_input.py <data>
python 32_build_plan_input.py <data>
python 33_build_ignored_sample.py
python 34_build_partial_sample.py
python 50_analysis.py --run full_sonnet          # uses the shipped labels
python 51_check_mh_strata.py --run full_sonnet
python 52_rq3_figure.py --run full_sonnet
python 41_agreement.py --runs pilot_ign_sonnet pilot_ign_opus
python 42_pilot_kappa_merged.py
python 53_rq3_other_notes.py
```

Re-labelling is optional and costs API credits: `python 40_classify.py dry-run --input out/plan_ignored_partial.parquet` shows the cost; `submit`/`collect` need an `ANTHROPIC_API_KEY` environment variable.

## Where each result comes from

| Paper | Script | Output |
|---|---|---|
| Section III-A (dataset filtering) | `01_build_tasks.py` | `out/funnel.csv` |
| Table II, RQ1 text (17.3%, 8.8%, 47.2%, 12.2%, 2,858 zero-tick plans, 90.1% of 970 repositories) | `50_analysis.py` | `results.json` → `rq1` |
| Section III-C (319,994 labelled, 641 other markers, 319,353 analysed) | `40_classify.py`, `50_analysis.py` | `results.json` |
| Section III-C, model agreement (who 0.87, purpose 0.97, production 0.80) | `41_agreement.py` | `agreement_*.json`, random stratum |
| Section III-C, plan-note presence 0.85 and type 0.82 | `42_pilot_kappa_merged.py` | printed |
| Section III-C, human agreement (responsibility 0.68, purpose 0.54, plan notes 0.44–0.47, production 91%) | `47_validation_kappa.py` | printed |
| Section III-C, model vs agreed human labels (98%, 86%, 99%, 92%; plan-note precision 0.40, recall 1.00) | `48_model_vs_humans.py` | printed |
| Section III-D, pooled vs within-plan OR (7.7 vs 14.5) | `50_analysis.py` | `odds_ratios.csv` (`crude_or`, `or_same_plan`) |
| Table I (counts, ignore rates, ORs, 95% RBG CIs) | `50_analysis.py` | `rq2_rq3_table.csv`, `odds_ratios.csv` |
| Plans and tasks contributing to each OR | `51_check_mh_strata.py` | `mh_strata_check.csv` |
| Robustness, ≤5 plans per repository | `50_analysis.py` | `odds_ratios.csv` (`or_robust_max5_per_repo`) |
| Same plan and same fifth of the plan (task position) | `50_analysis.py` | `odds_ratios.csv` (`suppl_or_same_plan_position`) |
| RQ3 (80.5%, 19.5%, note types, 2.3%, OR 14.8, 85.9%) | `50_analysis.py` | `rq2_rq3_table.csv`, `odds_ratios.csv`, `results.json` |
| RQ3 (2.8% `other`, 77.8% worst case) | `53_rq3_other_notes.py` | printed |
| Fig. 4 | `52_rq3_figure.py` | `rq3_reasons.pdf` |

Label rules applied in the analysis (`50_analysis.py`): `human` and `both` form *human-involved*; `plan_note = other` counts as `none`, except when the cited cue says the task is not needed (then `deferred`); `unclear` is excluded per dimension.

## Reference of 250 ignored tasks used to induce labels
## Label development

We manually examined 250 randomly sampled ignored tasks from plans excluded from prompt development, evaluation and pilot sets to inductively derive the annotation categories. The resulting categories and definitions are reflected in the frozen v4 classification prompt (`classify_prompt.py`).

reference_sample_250.csv is a reproducible random sample of 250 ignored tasks from the RQ2/RQ3 plans, excluding plans used for prompt development, evaluation and the pilot. It is provided so readers can inspect how the categories apply to ignored tasks. Run python 35_reference_sample_250.py --with-text after the data steps above to add each task's text and plan context. The file contains model-assigned labels; plan_note values are the raw model labels (before other → none).



## Human validation

`validation/` holds the 150-task validation sample drawn by `45_build_validation.py` (100 random tasks, 50 ignored and 50 completed, plus 50 tasks covering rarer categories; at most two tasks per plan; none from the prompt-development, evaluation or pilot sets).

- `annotator_A.csv`, `annotator_B.csv`: labels from two annotators who worked independently, blinded to checkbox states and to the model's labels. Annotator B left 28 tasks unlabelled (mostly written in Chinese or Japanese); agreement uses the 122 tasks labelled by both.
- `model_labels.csv`: the model's labels for the same tasks, with task and plan identifiers and checkbox status. `45_build_validation.py` writes this file as `_key_DO_NOT_OPEN.csv`; it stayed sealed until both annotators had finished.

```bash
python 47_validation_kappa.py validation/annotator_A.csv validation/annotator_B.csv
python 48_model_vs_humans.py validation/annotator_A.csv validation/annotator_B.csv
```

Responsibility κ is reported with `human` and `both` merged (0.68), as in the analysis; `47_validation_kappa.py` prints the unmerged value (0.67). Task text is not included; it can be rebuilt from SpecMine v1.0 with the data steps above.
