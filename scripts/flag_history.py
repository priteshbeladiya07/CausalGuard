"""What earlier versions of the reliability flag scored, on the seeds they were scored on.

The flag was revised three times, and each revision but the last was prompted by looking at a
scoring run. Those runs are the reason seeds 10000-10199 and 30000-30099 count as seen data for
the flag. This script copies their headline numbers out of the two result files that held them,
as committed in this repository's history, into results/flag_history.json:

    python scripts/flag_history.py

    1a15834:results/validation.json   the first reporting run (flag: a share of the log)
    66b65af:results/validation.json   the reporting run before the present flag (one score for both levels)

RESULTS.md quotes the file. Nothing here is recomputed, and nothing here is a current result.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = {"first": "1a15834", "previous": "66b65af"}


def committed(commit: str) -> dict:
    text = subprocess.run(["git", "show", f"{commit}:results/validation.json"], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout
    return json.loads(text)


def headline(flag: dict) -> dict:
    """The parts of one scored flag block that the write-up quotes."""
    c, u = flag["flagged_vs_any"], flag["unreliable_vs_robust"]
    keep = ("n", "tp", "fp", "fn", "tn", "flagged_share", "failure_rate", "precision", "recall", "f1", "failure_rate_unflagged")
    out = {"levels": flag.get("levels"), "flagged_vs_any": {k: c[k] for k in keep if k in c},
           "unreliable_vs_robust": {k: u[k] for k in keep if k in u}}
    if "by_level" in flag:
        out["robust_by_level"] = {lv: {k: flag["by_level"][lv]["robust"][k] for k in ("rate", "k", "n")}
                                  for lv in ("reliable", "caution", "unreliable")}
    return out


def main() -> int:
    first, previous = committed(SOURCES["first"]), committed(SOURCES["previous"])
    history = {
        "note": "Earlier versions of the flag on the seeds they were scored on. Copied from committed result files; "
                "see scripts/flag_history.py. These are not current results.",
        "first": {
            "source": f"{SOURCES['first']}:results/validation.json",
            "what": "effective sample size as a share of the log (caution under 13.5%, unreliable under 4% or over "
                    "0.1% of weights capped), thresholds chosen on calibration seeds at 5,000 rounds only",
            "settings": first["settings"]["current_flag"],
            "reporting_seeds_5000_rounds": {"seeds": first["feedback_loop"]["reporting"]["seeds"],
                                            **headline(first["feedback_loop"]["reporting"]["new"]["flag"])},
            # Scored at two other log sizes on the first 100 reporting seeds: this is what showed it did not carry over.
            "reporting_seeds_other_sizes": {
                rounds: {"seeds": {"first": 10000, "count": 100}, **headline(block)}
                for rounds, block in first["flag_transfer"].items() if isinstance(block, dict) and "flagged_vs_any" in block},
        },
        "previous": {
            "source": f"{SOURCES['previous']}:results/validation.json",
            "what": "the predicted relative standard error of SNIPW and DR for both levels (caution above 2.5%, "
                    "unreliable above 4.25%), thresholds chosen on calibration seeds in eight conditions",
            "settings": previous["settings"]["current_flag"],
            "reporting_seeds_5000_rounds": {"seeds": previous["feedback_loop"]["reporting"]["seeds"],
                                            **headline(previous["feedback_loop"]["reporting"]["new"]["flag"])},
            "fresh_seeds": {"seeds": previous["flag_transfer"]["seeds"],
                            "all_conditions": headline(previous["flag_transfer"]["all_conditions"]),
                            "conditions": {name: headline(block) for name, block in previous["flag_transfer"]["conditions"].items()}},
        },
    }
    target = ROOT / "results" / "flag_history.json"
    target.write_text(json.dumps(history, indent=1), encoding="utf-8")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
