"""Pilot agreement (Sonnet vs Opus) on plan notes as used in the analysis: `other` counted as `none`.

41_agreement.py reports kappa on the raw plan_note labels. The analysis (50_analysis.py) treats `other` as
`none` (status remarks such as "pending" are not reasons), so the paper reports kappa after that merge, for the
note type and for note presence. Same task set and bootstrap as 41_agreement.py (random stratum).

Usage: python 42_pilot_kappa_merged.py [--runs pilot_ign_sonnet pilot_ign_opus]
"""
import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location("agr", Path(__file__).parent / "41_agreement.py")
agr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs=2, default=["pilot_ign_sonnet", "pilot_ign_opus"])
    a = ap.parse_args()
    r1, r2 = a.runs
    meta = json.loads((agr.RUNS / r1 / "groups.json").read_text())
    plans = pd.read_parquet(meta["input"], columns=["spec_id", "stratum"])
    df = pd.read_parquet("out/llm_input.parquet", columns=["task_id", "spec_id"]).merge(plans, on="spec_id")
    for r in a.runs:
        lab = pd.read_parquet(agr.RUNS / r / "labels.parquet", columns=["task_id", "plan_note"])
        df = df.merge(lab.rename(columns={"plan_note": r}), on="task_id")
    g = df[df.stratum == "random"]
    n1, n2 = (g[r].replace({"other": "none"}) for r in a.runs)
    out = {"note_type": agr.compare(n1, n2, g.spec_id),
           "note_presence": agr.compare((n1 != "none").map({True: "yes", False: "no"}),
                                        (n2 != "none").map({True: "yes", False: "no"}), g.spec_id)}
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
