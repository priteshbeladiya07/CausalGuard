"""The text of RESULTS.md, assembled from the saved results so that no number is typed by hand.

Called by ``python scripts/run_validation.py figures``. Reads results/validation.json,
results/calibration.json and, when present, the Open Bandit and obp cross-check results.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from validation_report import (calibrated_rules_table, ci, confusion_table, coverage_round_table, estimator_table,
                               flag_condition_table, flag_level_table, flag_versions_table, gamma_table, growth_table,
                               pct, pct_of, scheme_table, stress_table, val)

SHOWN = ("ipw", "snipw", "dr", "dros")


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def rate100(value) -> str:
    return f"{100 * value:.3f}%"


def span(values, digits=3) -> str:
    """Smallest to largest, or n/a when a short trial run has no complete block."""
    return "n/a" if not values else f"{min(values):.{digits}f} to {max(values):.{digits}f}"


def open_bandit_section(sample) -> tuple:
    """Tables for the real-data run, and the facts the summary needs."""
    if sample is None:
        return "_The Open Bandit results file is not present. Run scripts/run_open_bandit.py._", {}
    from run_validation import V                 # the engine's validation helpers, as the script imports them
    clopper_pearson = V.clopper_pearson
    lines, consistent, total, widths, naive_consistent, naive_total = [], 0, 0, [], 0, 0
    titles = {"bts_to_random": "bts → random (log from bts, estimate the random policy, compare with random's observed click rate)",
              "random_to_bts": "random → bts (log from random, estimate bts, compare with bts's observed click rate)"}
    for key, title in titles.items():
        lines += [f"**{title}**", "",
                  "| Campaign | Observed click rate | Effective rounds | Flag | IPW | SNIPW | Doubly robust | DR with shrinkage |",
                  "|---|---|---|---|---|---|---|---|"]
        for campaign, runs in sample["campaigns"].items():
            run = runs[key]
            by_key = {e["key"]: e for e in run["estimates"]}
            o, d = run["observed"], run["diagnostics"]
            observed_from = sample["dataset"]["files"][f"{'random' if key == 'bts_to_random' else 'bts'}/{campaign}"]
            exact_low, exact_high = clopper_pearson(observed_from["clicks"], observed_from["rows"])
            cells = []
            for k in SHOWN:
                e = by_key[k]
                cells.append(f"{rate100(e['value'])} ({100 * e['low']:.3f} to {100 * e['high']:.3f}); "
                             f"error {100 * e['error']:+.3f} pt ({pct(e['relative_error'], 1)})")
                total += 1
                consistent += bool(e["consistent"])
                widths.append((e["high"] - e["low"]) / 2 / o["value"])
            naive_total += 1
            naive_consistent += bool(by_key["naive"]["consistent"])
            lines.append(f"| {campaign.capitalize()} | {rate100(o['value'])} ({100 * exact_low:.3f} to {100 * exact_high:.3f}); "
                         f"{observed_from['clicks']:,} clicks | {d['ess']:,.0f} of {d['n']:,} | {d['flag']['label']} | " +
                         " | ".join(cells) + " |")
        lines.append("")
    files = sample["dataset"]["files"]
    clicks = [f["clicks"] for f in files.values()]
    shown = [(campaign, key, run) for campaign, runs in sample["campaigns"].items() for key, run in runs.items() if key in titles]
    predicted = sorted(run["diagnostics"]["predicted_relative_se"] for _, _, run in shown)
    worst_campaign, worst_key, worst_run = max(shown, key=lambda item: item[2]["diagnostics"]["predicted_relative_se"])
    heaviest = worst_run["diagnostics"]["max_weight"]
    # What the flag said before its form was changed: the thresholds of the code as uploaded, on these same weights.
    from run_validation import old_flag_level
    uploaded = [old_flag_level({"ess": d["ess"], "ess_ratio": d["ess_ratio"], "clipped_share": d["clipped_share"],
                                "tail": d["top_1pct_weight_share"], "mean_weight": d["mean_weight"],
                                "mean_weight_se": d["mean_weight_se"], "unsupported": d.get("unsupported_mass")})
                for d in (run["diagnostics"] for _, _, run in shown)]
    reliable_runs = [run for (_, _, run), level in zip(shown, uploaded) if level == "reliable"]
    bts_all = files.get("bts/all", {})
    # Relative error of every estimator in every run, and a compact table of it.
    names = {"naive": "Logged average", "dm": "Direct method", "ipw": "IPW", "snipw": "SNIPW", "dr": "Doubly robust",
             "dros": "DR with shrinkage"}
    rel = {k: [] for k in names}
    matrix = ["| Campaign, direction | Flag | " + " | ".join(names.values()) + " |", "|---|---|" + "---|" * len(names)]
    for campaign, key, run in shown:
        by_key = {e["key"]: e for e in run["estimates"]}
        cells = []
        for k in names:
            rel[k].append(by_key[k]["relative_error"])
            cells.append(pct(by_key[k]["relative_error"], 1) + ("" if by_key[k]["consistent"] else " ✗"))
        matrix.append(f"| {campaign.capitalize()}, {key.replace('_to_', ' → ')} | {run['diagnostics']['flag']['label']} | "
                      + " | ".join(cells) + " |")
    by_flag = {}
    for _, _, run in shown:
        level = run["diagnostics"]["flag"]["level"]
        by_flag.setdefault(level, []).extend(e["relative_error"] for e in run["estimates"] if e["key"] in ("ipw", "snipw", "dr"))
    disagree = [f"{names[e['key']]} in {campaign.capitalize()}, {key.replace('_to_', ' → ')}"
                for campaign, key, run in shown for e in run["estimates"] if e["key"] in SHOWN and not e["consistent"]]
    facts = {"consistent": consistent, "total": total, "half_width": float(np.median(widths)),
             "rel": rel, "error_matrix": "\n".join(matrix), "by_flag": by_flag, "disagree": disagree,
             "total_rows": sum(f["rows"] for f in files.values()),
             "flag_levels": [run["diagnostics"]["flag"]["level"] for _, _, run in shown],
             "elapsed_seconds": sample.get("elapsed_seconds"), "peak_memory_gb": sample.get("peak_memory_gb"),
             "n_bootstrap": sample["settings"]["n_bootstrap"], "seed": sample["settings"]["seed"],
             "rse_low": predicted[0], "rse_high": predicted[-2], "rse_worst": predicted[-1], "heaviest": heaviest,
             "worst_run": f"{worst_campaign.capitalize()}, {worst_key.replace('_to_', ' → ')}",
             "campaigns": " and ".join(filter(None, [", ".join(c.capitalize() for c in list(sample["campaigns"])[:-1]),
                                                     list(sample["campaigns"])[-1].capitalize()])),
             "official": bool(sample["dataset"].get("official_sample")),
             "uploaded_flag": {level: uploaded.count(level) for level in ("reliable", "caution", "unreliable")},
             "uploaded_reliable_ess": sorted(run["diagnostics"]["ess"] for run in reliable_runs),
             "uploaded_reliable_error": sorted(abs(e["relative_error"]) for run in reliable_runs
                                               for e in run["estimates"] if e["key"] in SHOWN),
             "bts_pairs": bts_all.get("item_position_pairs"), "bts_varying": bts_all.get("pairs_with_varying_propensity"),
             "bts_pscore_min": bts_all.get("pscore_min"), "bts_pscore_max": bts_all.get("pscore_max"),
             "smallest_pscore": min(f["pscore_min"] for f in files.values()),
             "naive_consistent": naive_consistent, "naive_total": naive_total,
             "clicks_min": min(clicks), "clicks_max": max(clicks), "rows": max(f["rows"] for f in files.values()),
             "description": sample["dataset"]["description"],
             "unreliable": sum(run["diagnostics"]["flag"]["level"] == "unreliable"
                               for runs in sample["campaigns"].values() for k, run in runs.items() if k in titles),
             "runs": sum(1 for runs in sample["campaigns"].values() for k in runs if k in titles)}
    arrow = {"bts_to_random": "bts → random", "random_to_bts": "random → bts"}
    facts["detail"] = [{"label": f"{campaign.capitalize()}, {arrow[key]}", "direction": key,
                        "flag": run["diagnostics"]["flag"]["level"], "max_weight": run["diagnostics"]["max_weight"],
                        "cap": run["diagnostics"]["clip"], "shrinkage": run.get("shrinkage_lambda"),
                        "observed_half_width": (run["observed"]["high"] - run["observed"]["low"]) / 2 / run["observed"]["value"],
                        "rel": {e["key"]: e["relative_error"] for e in run["estimates"]},
                        "agrees": {e["key"]: bool(e["consistent"]) for e in run["estimates"]}}
                       for campaign, key, run in shown]
    facts["prior"] = [{"label": campaign.capitalize(), "rel": {e["key"]: e["relative_error"] for e in runs["random_to_bts_prior"]["estimates"]},
                       "agrees": {e["key"]: bool(e["consistent"]) for e in runs["random_to_bts_prior"]["estimates"]}}
                      for campaign, runs in sample["campaigns"].items() if "random_to_bts_prior" in runs]
    return "\n".join(lines).rstrip(), facts


def pct_span(values, digits=1) -> str:
    """Smallest to largest of a list of shares, as percentages."""
    values = sorted(values)
    return pct(values[0], digits) if len(values) == 1 or pct(values[0], digits) == pct(values[-1], digits) \
        else f"{pct(values[0], digits)} to {pct(values[-1], digits)}"


def full_dataset_part(tables: str, f: dict) -> str:
    """Section 1's account of the run on ZOZO's full dataset, written from the saved results."""
    detail = f["detail"]
    n = len(detail)
    rel = lambda key, runs=detail: [r["rel"][key] for r in runs]                        # noqa: E731
    agree = lambda key, runs=detail: sum(r["agrees"][key] for r in runs)                # noqa: E731
    from_bts = [r for r in detail if r["direction"] == "bts_to_random"]
    from_random = [r for r in detail if r["direction"] == "random_to_bts"]
    by_level = {level: [r for r in detail if r["flag"] == level] for level in ("reliable", "caution", "unreliable")}
    readings = []
    for level, runs in by_level.items():
        if runs:
            missed = [r["label"] for r in runs if max(r["rel"][k] for k in ("ipw", "snipw", "dr")) > 0.05]
            readings.append(
                f"It read {level} on {len(runs)} run{'s' if len(runs) != 1 else ''} ({'; '.join(r['label'] for r in runs)}). There "
                f"IPW and DR were off by {pct_span([r['rel'][k] for r in runs for k in ('ipw', 'dr')])} and SNIPW by "
                f"{pct_span(rel('snipw', runs))}; "
                + ("none of the three missed by more than 5%." if not missed else
                   f"at least one of the three missed by more than 5% in {len(missed)} ({'; '.join(missed)})."))
    green_misses = [r for r in by_level["reliable"] if min(r["rel"][k] for k in ("ipw", "snipw", "dr")) > 0.05]
    green_note = "" if not green_misses else (
        " In " + " and ".join(r["label"] for r in green_misses) + " all three were off by "
        f"{pct_span([r['rel'][k] for r in green_misses for k in ('ipw', 'snipw', 'dr')])} under a green flag, in the same "
        "direction. The flag sees variance only. Whether that miss is a bias (the average item mix is not exactly what bts "
        "did) or an unlucky draw cannot be settled from one run.")
    unshrunk = [r for r in from_bts if r["shrinkage"] is None]
    cap_note = "" if not unshrunk else (
        f" From bts's logs the tuning rule chose no shrinkage in {len(unshrunk)} of {len(from_bts)} runs, so DR with shrinkage "
        f"is there DR without the cap: off by {pct_span(rel('dros', unshrunk))}, against {pct_span(rel('dr', unshrunk))} for DR with "
        f"the cap. The cap (√n, {min(r['cap'] for r in from_bts):,.0f} to {max(r['cap'] for r in from_bts):,.0f} on these logs, "
        f"where single rounds carry weights up to {max(r['max_weight'] for r in from_bts):,.0f}) was chosen in the simulator "
        "before these files were read.")
    prior = f["prior"]
    prior_note = "" if not prior else (
        f" obp's replication of bts (the sampler frozen at its starting prior) is the alternative target: there DR is off by "
        f"{pct_span([r['rel']['dr'] for r in prior])} and agrees in {sum(r['agrees']['dr'] for r in prior)} of {len(prior)} "
        "campaigns (`results/open_bandit_full.md`).")
    return f"""**What was run.** ZOZO's full Open Bandit Dataset: {f['total_rows']:,} real rounds in six logs (two policies, three campaigns),
{f['clicks_min']:,} to {f['clicks_max']:,} clicks per log. All first, then Men and Women, both directions. The files were downloaded from
`research.zozo.com`; where they came from and their checksums are recorded in `results/one_off_checks.md`, because the script
itself only vouches for the small sample.

{tables}

Each estimate is shown with its 95% bootstrap interval, then its error against the observed click rate in percentage points and
as a share of that rate. The observed click rate is a plain count, so its interval is the exact one. Settings: {f['n_bootstrap']:,}
resamples, IPW and DR weights capped at the square root of the number of rounds, 3-fold cross-fitted additive logistic reward
model, seed {f['seed']}. The run took {f['elapsed_seconds']:,.0f} seconds and {f['peak_memory_gb']:.1f} GB of memory on 4 cores. Full tables, with obp's own replication
of bts, are in `results/open_bandit_full.md`.

**Relative error of every estimator in every run** (✗ marks an estimate whose gap to the observed click rate is outside
sampling noise):

{f['error_matrix']}

**How to read it.**

- **The logged average is off by {pct_span(rel('naive'), 0)} in every run, and the direct method by {pct_span(rel('dm'), 0)}.** Neither agrees with the observed
  click rate once ({agree('naive')} and {agree('dm')} of {n}). This is the gap the abstract is about, on real traffic.
- **Doubly robust is off by {pct_span(rel('dr'))} and agrees within sampling noise in {agree('dr')} of {n} runs.** IPW: {pct_span(rel('ipw'))}, {agree('ipw')} of {n}.
  SNIPW: {pct_span(rel('snipw'))}, {agree('snipw')} of {n}. DR with shrinkage: {pct_span(rel('dros'))}, {agree('dros')} of {n}. In all, {f['consistent']} of {f['total']} estimates
  agree; the intervals are about ±{pct(f['half_width'], 0)} of the click rate, so unlike the small sample this can fail, and does.
- **The yardstick has noise of its own.** The observed click rate is known to about ±{pct(max(r['observed_half_width'] for r in from_bts), 0)} for random (the smaller log) and
  ±{pct(max(r['observed_half_width'] for r in from_random), 0)} for bts, so from bts's logs an error smaller than that cannot be told from zero.
- **From random's logs "bts" is its average item mix over the week,** estimated from how often bts showed each item at each
  position, because bts kept learning while it logged (every item-position pair carries more than one recorded propensity).
  That target is built from the same bts log whose click rate it is compared with.{prior_note}
- **The flag, on the only real runs it was not shaped on** (the full files were first read after its code and thresholds
  were fixed). {' '.join(readings)}{green_note} Six runs are an anecdote, not a test.
- **The weight cap mattered on real data.**{cap_note}
"""


def build(results_dir: Path) -> str:
    r = load(results_dir / "validation.json")
    cal = load(results_dir / "calibration.json")
    sample = load(results_dir / "open_bandit_sample.json")
    if sample is not None and sample.get("complete") is False:
        sample = None                            # a run that stopped part-way: do not report it as if it had finished
    cross = load(results_dir / "obp_crosscheck.json")

    lab, lab_old = r["naive_vs_dr"]["reporting"]["new"], r["naive_vs_dr"]["old_seeds"]["old"]
    lab_same = r["naive_vs_dr"]["reporting"]["old"]          # the reporting seeds under the old settings
    loop = r["feedback_loop"]["reporting"]
    new, same_seeds_old, quoted = loop["new"], loop["old"], r["feedback_loop"]["old_seeds"]["old"]
    e_new, e_old, e_quoted = new["estimators"], same_seeds_old["estimators"], quoted["estimators"]
    flag_new, flag_old, flag_quoted = new["flag"], same_seeds_old["flag"], quoted["flag"]
    transfer = r["flag_transfer"]
    fresh = transfer["all_conditions"]
    fresh_levels, quoted_levels = fresh["by_level"], flag_quoted["by_level"]
    gamma, stress = r["gamma"]["levels"], r["stress"]["scenarios"]
    pooled, pooled_before = loop["pooled_over_rounds"], loop["pooled_over_rounds_old_settings"]

    def width_over_needed(block):
        """An interval's mean width over the width a 95% interval needs for the error seen (3.92 times its RMSE)."""
        return block["mean_width"] / (2 * 1.959964 * block["rmse"]["value"])
    n_rep, n_eval = loop["seeds"]["count"], new["evaluations"]
    ob_tables, ob = open_bandit_section(sample)
    full = load(results_dir / "open_bandit_full.json")
    if full is not None and full.get("complete") is False:
        full = None
    full_tables, obf = open_bandit_section(full) if full is not None else ("", {})
    full_part = full_dataset_part(full_tables, obf) if obf else ""
    if obf:
        sample_intro = ("### The official 10,000-round sample\n\n"
                        "This was run first, while `research.zozo.com` could not be reached from where this was built. It stays "
                        "as the small check that `--download-sample` reproduces in seconds, and it is what the comparison with "
                        "obp uses. The sample is the one ZOZO publishes in the obp repository and ships inside the obp package "
                        "(byte-identical in both places): real ZOZO rounds, small.")
        run_cost = (f"On the full dataset the run above took {obf['elapsed_seconds']:,.0f} seconds and "
                    f"{obf['peak_memory_gb']:.1f} GB of memory on 4 cores, with {obf['n_bootstrap']:,} resamples.")
    else:
        sample_intro = ("**What could be reached.** The full dataset (about 26 million rounds; roughly 11 GB of CSV) is served "
                        "from `research.zozo.com`, which could not be reached from where this was built. The official "
                        "10,000-round sample that ZOZO publishes in the obp repository, and ships inside the obp package, was "
                        "reachable and is byte-identical in both places. The runs below are on that sample: real ZOZO rounds, "
                        "small.")
        run_cost = ("On a copy of the All campaign blown up to full size by repeating the sample's rows (a memory and timing "
                    "test only, `results/one_off_checks.md`) it took 162 seconds with 200 resamples and 4.3 GB of memory.")
    blocks = lab["twenty_seed_blocks"]

    def lab_abs(block, key):
        return block["estimators"][key]["mean_abs_error"]

    alone = {"stress": "the stress tests of section 7 (`report --only stress`)",
             "pooled_old": "the bootstrap comparison at the earlier cap in section 4 (`report --only pooled_old`)"}
    recomputed = [alone[name] for name in r.get("blocks_recomputed_alone", []) if name in alone]
    alone_note = ("" if not recomputed else
                  f"\n{ {1: 'One', 2: 'Two'}.get(len(recomputed), len(recomputed)) } block{'s' if len(recomputed) != 1 else ''} of `results/validation.json` "
                  f"{'were' if len(recomputed) != 1 else 'was'} added after the full `report` run and computed on "
                  f"{'their' if len(recomputed) != 1 else 'its'} own, so that the flag's reporting seeds were not run a second "
                  f"time: {' and '.join(recomputed)}. A full `report` run computes the same blocks.\n")
    quiet = [name for name, b in transfer["conditions"].items() if b["levels"].get("unreliable", 0) == 0]
    never_unreliable = ("" if not quiet else
                        f"In {len(quiet)} of the {len(transfer['conditions'])} conditions ({'; '.join(quiet)}) it is not reached once.")
    c_new, c_old, c_quoted = flag_new["flagged_vs_any"], flag_old["flagged_vs_any"], flag_quoted["flagged_vs_any"]
    g0 = gamma["none"]
    dr_cov_new, dr_cov_old, dr_cov_quoted = e_new["dr"]["coverage"], e_old["dr"]["coverage"], e_quoted["dr"]["coverage"]
    clip_cal = cal["clip_rule"]["candidates"]
    near = []
    rounds_per_seed = len(next(iter(clip_cal.values()))["coverage_by_round"])
    per_round = next(iter(clip_cal.values()))["coverage"]["n"] // max(rounds_per_seed, 1)
    chosen_cap = clip_cal.get(cal["clip_rule"]["chosen"]) or {"mean_width": float("nan")}     # a short trial may pass none
    for name, v in clip_cal.items():
        if v["passes"] or v["coverage"]["rate"] < 0.94:
            continue
        worst_round = min(v["coverage_by_round"], key=v["coverage_by_round"].get)
        covered = round(v["coverage_by_round"][worst_round] * per_round)
        needed = int(np.ceil(0.93 * per_round - 1e-9))
        near.append(f"a cap of {name} covers {pct(v['coverage']['rate'])} overall and fails only the 93% bar in round "
                    f"{worst_round}, by {needed - covered} evaluation{'s' if needed - covered != 1 else ''} ({covered} of "
                    f"{per_round} where {needed} were needed), with intervals {v['mean_width']:.3f} wide against "
                    f"{chosen_cap['mean_width']:.3f}.")
    near_miss = " ".join(near) if near else "no other cap comes within the rule's reach."
    crosscheck = ("not run" if cross is None else
                  f"largest difference {cross['max_abs_difference_same_inputs']:.1e} over "
                  f"{5 * len(cross['same_inputs'])} comparisons on the real files (obp {cross['versions']['obp']})")

    hist = load(results_dir / "flag_history.json") or {}
    pilot = load(results_dir / "pilot_consistency_lab.json")

    def dr_cov(name):
        return stress[name]["estimators"]["dr"]["coverage"]["rate"]

    def dros_cov(name):
        return stress[name]["estimators"]["dros"]["coverage"]["rate"]
    wrong_models = [k for k in ("wrong reward model", "wrong reward model, level too", "wrong reward model, actions mixed up") if k in stress]
    both_at_50 = [k for k in ("both wrong: noise 50%", "both wrong, level too: noise 50%", "both wrong, actions mixed up: noise 50%") if k in stress]
    both_systematic = [k for k in ("both wrong: systematic", "both wrong, level too: systematic") if k in stress]
    conditions = transfer["conditions"]
    bench = conditions["5,000 rounds"]                       # the setting the earlier numbers came from
    c_bench = bench["flagged_vs_any"]
    flag_seeds = f"{transfer['seeds']['first']} to {transfer['seeds']['first'] + transfer['seeds']['count'] - 1}"
    raised = [b["flagged_vs_any"]["flagged_share"] for b in conditions.values()]
    near_constant = sum(s >= 0.9 or s <= 0.1 for s in raised)
    rules = fresh["calibrated_rules"] or {}
    caution_rules = (rules.get("caution") or {}).get("rules", {})
    chosen_caution = (rules.get("caution") or {}).get("chosen")
    one_threshold = {k: v for k, v in caution_rules.items() if v["thresholds"] == 1}
    ranked = sorted(one_threshold, key=lambda k: -one_threshold[k]["f1"])
    bench_rules = ((bench.get("calibrated_rules") or {}).get("caution") or {}).get("rules", {})
    bench_ranked = sorted((k for k in bench_rules if bench_rules[k]["thresholds"] == 1), key=lambda k: -bench_rules[k]["f1"])
    combo_gain = (max(v["f1"] for v in caution_rules.values()) - caution_rules[chosen_caution]["f1"]) if caution_rules else 0.0
    ratio, own = fresh["bootstrap_se_over_predicted"], fresh.get("ipw_bootstrap_se_over_its_own_prediction") or {}
    moved = {k: v for k, v in fresh["moved_by_floors"].items() if v}
    moved_text = ("none" if not moved else ", ".join(f"{v} from {k}" for k, v in moved.items()))
    green = bench["not_flagged"]
    by_seed = fresh.get("by_level_by_seed") or {}
    tuning = (cross or {}).get("shrinkage_tuning_summary")
    # Where obp left at its default (no cap) differs from the capped number, on the same inputs.
    uncapped = [(case, v["dr"]["causalguard"], v["dr"]["obp_default_no_cap"])
                for case, v in ((cross or {}).get("same_inputs") or {}).items()
                if "obp_default_no_cap" in v["dr"] and abs(v["dr"]["causalguard"] - v["dr"]["obp_default_no_cap"]) > 1e-9]
    ipw_same = all(abs(v["ipw"]["causalguard"] - v["ipw"].get("obp_default_no_cap", v["ipw"]["causalguard"])) < 1e-12
                   for v in ((cross or {}).get("same_inputs") or {}).values())
    cap_note = ("" if not uncapped else f" With obp at its default, IPW is {'unchanged' if ipw_same else 'also changed'} on these files "
                "and DR differs wherever a weight exceeds the cap: " + "; ".join(f"{case.split('/')[0].capitalize()}, {case.split('/')[1].replace('_to_', ' → ')}: "
                                                  f"{100 * ours:.3f}% capped against {100 * theirs:.3f}% uncapped"
                                                  for case, ours, theirs in uncapped) +
                ". `--clip none` runs CausalGuard uncapped as well.")
    shrink = new.get("shrinkage_levels") or {}
    strongest = next(iter(shrink), None)
    stack = (sample or {}).get("versions")
    shipped = r["settings"]["current_flag"]                  # the thresholds the reported runs were produced with

    if pilot:
        rows = {row["drift"]: row for row in pilot["by_drift"]["rows"]}
        at = pilot["closest_drift"]
        b = pilot["blocks_at_closest_drift"]
        best = b["closest"][0]
        tol = b["tolerance"]
        default_drift = min(rows)
        pilot_summary = (
            f"Cause: the drift setting, plus the draw of seeds. This simulator's naive error is {rows[at]['naive_off_by']:.3f} at a drift of "
            f"{at:g} (the lab's default is {default_drift:g}), and {b['within_tolerance']} of {b['count']} blocks of 20 seeds there land within "
            f"{tol[0]:g} / {tol[1]:g} / {tol[2]:g} of the pilot's three numbers (closest {best['true_value']:.3f} / {best['naive_off_by']:.3f} / "
            f"{best['dr_off_by']:.3f}). Not library versions. obp's generator does not give them in 252 configurations (section 2)")
        pilot_section = f"""**Cause, in one line:** the naive error is set by the scenario's drift setting, and the pilot's 0.126 is what this simulator
gives at a drift of about {at:g} where the lab's default is {default_drift:g}; the other two gaps (0.710 against 0.701, 0.010 against
0.008) are inside what another draw of 20 seeds gives. It is the configuration and the seeds, not the library versions.

The evidence:

- **Not library versions.** The lab's three numbers are identical to six decimals on Python 3.13 with NumPy 2.5 and scikit-learn 1.9
  and on Python 3.9 with NumPy 1.22 and scikit-learn 1.0.2 (the stack obp 0.5.5 installs).
- **Not seeds alone.** At the default drift, over {blocks['count']} blocks of 20 seeds, the true value averages {span(blocks['truth'])}, the naive
  error {span(blocks['naive_off_by'])} and the DR error {span(blocks['dr_off_by'])}. Seeds can account for 0.710 against 0.701 and for
  0.010 against 0.008. They cannot account for a naive error of 0.126.
- **The drift setting does.** `scripts/pilot_consistency_lab.py`, {pilot['by_drift']['seeds']['count']} seeds per row, weights capped at {pilot['weight_cap']} as they were then:

  | Drift | True value | Naive off by | DR off by |
  |---|---|---|---|
""" + "\n".join(f"  | {row['drift']:g}{' (default)' if row['drift'] == default_drift else ''} | {row['true_value']:.3f} | {row['naive_off_by']:.3f} | "
                 f"{row['dr_off_by']:.3f} |" for row in pilot["by_drift"]["rows"]) + f"""

  At a drift of {at:g}, over {b['count']} blocks of 20 seeds, the true value runs from {b['range']['true_value'][0]:.3f} to {b['range']['true_value'][1]:.3f} and the DR error
  from {b['range']['dr_off_by'][0]:.3f} to {b['range']['dr_off_by'][1]:.3f}. {b['within_tolerance']} of the {b['count']} blocks are within {tol[0]:g} / {tol[1]:g} / {tol[2]:g} of the pilot's three numbers; the
  closest (seeds {best['first_seed']} to {best['last_seed']}) gives {best['true_value']:.3f} / {best['naive_off_by']:.3f} / {best['dr_off_by']:.3f}. {'None' if not b['match_to_three_decimals'] else b['match_to_three_decimals']} of them gives all three to three decimals,
  and the search was not pushed until one did: that would be matching digits.
- **obp's own generator does not.** The home page says the pilot ran on the Open Bandit Pipeline's synthetic data.
  `scripts/pilot_consistency_obp.py` runs obp's generator in 252 natural configurations (3 to 10 actions, behaviour-policy
  temperatures from -3 to 3, nine kinds of new policy). None gives the three pilot numbers; the closest are 0.686 / 0.130 / 0.009
  and 0.697 / 0.149 / 0.010, and no configuration reaches a true value above 0.697.

Which of the two the pilot actually was cannot be settled without its script, which is not in this repository. The simpler
reading is the first: this simulator, a larger drift, another 20 seeds. To see numbers in the pilot's range in the lab, set
"Context drift per period" to {at:g} (and the weight cap to {pilot['weight_cap']}, as it was then). The lab's default was left at {default_drift:g}, because
every "Old" number in the request was produced there and changing it would move all of them."""
    else:
        pilot_summary = "Not checked: results/pilot_consistency_lab.json is not present (run scripts/pilot_consistency_lab.py)"
        pilot_section = "_results/pilot_consistency_lab.json is not present: run scripts/pilot_consistency_lab.py._"

    def scored(block):
        c = block["flagged_vs_any"]
        return f"raised on {pct(c['flagged_share'])} of evaluations, precision {pct(c['precision'])}, recall {pct(c['recall'])}"

    def level_rates(by_level):
        return " / ".join(pct(by_level[lv]["rate"], 0) if by_level[lv].get("n") else "n/a" for lv in ("reliable", "caution", "unreliable"))

    first, previous = hist.get("first"), hist.get("previous")
    if first and previous:
        other = first["reporting_seeds_other_sizes"]
        history = f"""1. **As uploaded.** Effective sample size as a share of the log, with thresholds set by eye.
2. **First calibrated version.** The same score, with thresholds chosen on calibration seeds at 5,000 rounds. A full reporting
   run was made with it and read: on seeds 10000 to 10199 it was {scored(first['reporting_seeds_5000_rounds'])}. Scored at 1,000
   and at 20,000 rounds on the first 100 of those seeds, its precision was {pct(other['1000']['flagged_vs_any']['precision'], 0)} and {pct(other['20000']['flagged_vs_any']['precision'], 0)}: at 20,000 rounds it was
   raised on {pct(other['20000']['flagged_vs_any']['flagged_share'], 0)} of evaluations where {pct(other['20000']['flagged_vs_any']['failure_rate'], 0)} had a failing estimate. A share of the log does not carry over between log
   sizes. **This is why seeds 10000 to 10199 count as seen data for the flag.**
3. **A count of effective rounds** was calibrated next, over five log sizes. Before any reporting run with it was read, the Open
   Bandit sample showed what was wrong with it: {min(ob.get('uploaded_reliable_ess') or [0]):,.0f} to {max(ob.get('uploaded_reliable_ess') or [0]):,.0f} effective rounds read as plenty on logs that hold {ob.get('clicks_min')} to {ob.get('clicks_max')}
   clicks. A count does not carry over between reward rates. (A reporting run with this version was started on seeds 30000 to
   30099 and stopped before it wrote any result.)
4. **Previous version.** The predicted relative standard error of SNIPW and DR, for both levels (caution above 2.5%, unreliable
   above 4.25%), calibrated over eight conditions. It was scored on seeds 30000 to 30099: {scored(previous['fresh_seeds']['all_conditions'])},
   over ten conditions. An independent review of that scoring found two things. The score is SNIPW's and DR's standard error, not
   IPW's, so a green flag under-warned for IPW (measured below). And at the 5,000-round setting it ranked failures worse than a
   plain count of effective rounds. **This is why seeds 30000 to 30099 count as seen data too.**
5. **As shipped.** IPW's own predicted standard error was added to the candidate scores, and the same calibration rule (highest
   F1 on the calibration seeds) chose it for the caution level. Two floors that are not calibrated were added in the same review.
   (A six-seed trial of this code scored seeds 40000 to 40005; those seeds are used for nothing here.)
   This version has been scored once, on seeds {flag_seeds}, which nothing had touched."""
    else:
        history = "_results/flag_history.json is not present: run scripts/flag_history.py._"

    if obf:
        d = obf["detail"]
        of = lambda key: pct_span([r["rel"][key] for r in d], 1 if key != "naive" else 0)          # noqa: E731
        ok = lambda key: sum(r["agrees"][key] for r in d)                                          # noqa: E731
        full_row = (f"Run on ZOZO's full dataset, {obf['total_rows']:,} real rounds: {obf['campaigns']}, both directions. Error "
                    f"against the observed click rate: logged average {of('naive')} (agrees within noise in {ok('naive')} of "
                    f"{len(d)} runs); IPW {of('ipw')} ({ok('ipw')} of {len(d)}); SNIPW {of('snipw')} ({ok('snipw')} of {len(d)}); "
                    f"DR {of('dr')} ({ok('dr')} of {len(d)}); DR with shrinkage {of('dros')} ({ok('dros')} of {len(d)}). "
                    f"Bootstrap intervals about ±{pct(obf['half_width'], 0)} of the click rate; every estimate and interval is in "
                    "section 1. Also run on the official 10,000-round sample, which is too small to tell anything apart")
    if obf:
        worst = max(obf["detail"], key=lambda r: r["rel"]["dr"])
        real_limits = f"""1. **The real-data check is one dataset: one week, two policies, six runs.** DR agrees with the observed click rate in all six,
   but in {worst['label']} every estimator is {pct_span([worst['rel'][k] for k in SHOWN])} low under a green flag, and IPW, SNIPW and DR with shrinkage
   fall outside sampling noise in {', '.join(str(sum(not r['agrees'][k] for r in obf['detail'])) for k in ('ipw', 'snipw'))} and {sum(not r['agrees']['dros'] for r in obf['detail'])} of the {len(obf['detail'])} runs. "bts" as evaluated from random's logs is its average item mix over the
   week, built from the bts log it is then compared with.
2. **bts → random rests on a handful of rounds.** bts's recorded propensities go down to {obf.get('smallest_pscore', 0):.6f} and are themselves
   Monte Carlo estimates, so single rounds carry weights in the thousands. Capped IPW and DR came within {pct(max(r['rel'][k] for r in obf['detail'] if r['direction'] == 'bts_to_random' for k in ('ipw', 'dr')))} there; the
   estimators without a cap did not, and the bootstrap interval cannot see a heavy round that happened to hold no click."""
    else:
        real_limits = f"""1. **The real-data run is on 10,000 rounds per log.** With {ob.get('clicks_min')} to {ob.get('clicks_max')} clicks per log, every estimate "agrees" with the
   observed click rate, and the logged average, which estimates nothing, does too in {ob.get('naive_consistent')} of {ob.get('naive_total')} runs. Accuracy on real logs is untested
   until the full dataset is run.
2. **bts → random is fragile on any sample size.** bts's recorded propensities go down to {ob.get('smallest_pscore', 0):.6f} and are themselves
   Monte Carlo estimates, so a single round can carry a weight in the thousands. The flag marks these runs unreliable, and that
   reading is by construction (section 1)."""
    summary = [
        ("Open Bandit test",
         "Synthetic files in the Open Bandit layout only",
         full_row if obf else
         (f"{'Run on real ZOZO rounds' if ob.get('official') else 'Run on'}: {ob.get('description', 'n/a')}; {ob.get('campaigns')}, both directions. "
          f"{ob.get('consistent')} of {ob.get('total')} IPW, SNIPW, DR and DR-shrinkage estimates agree with the observed click "
          f"rate within sampling noise, but with {ob.get('clicks_min')} to {ob.get('clicks_max')} clicks per log the intervals "
          f"are about ±{pct(ob.get('half_width'), 0)} of the click rate, so this confirms the pipeline on ZOZO's files, not the "
          f"estimates' accuracy. The full 26M-round dataset could not be "
          "downloaded here; `scripts/run_open_bandit.py` runs it as is.") if ob else "not run"),
        ("Name of the synthetic-file test", "\"Open Bandit test\"", "\"Format/plumbing test\" in the UI, API, docs, sample files and tests"),
        ("Estimators against obp", "Never compared",
         f"The same numbers at a given shrinkage level: {crosscheck}" +
         ("" if not tuning else f". The level is chosen by the same rule (SLOPE) with a wider band than obp's default; the two "
                                f"pick the same level in {tuning['same_level']} of {tuning['cases']} cases on these files")),
        ("Pilot consistency (0.701 / 0.104 / 0.008 against the abstract's 0.710 / 0.126 / 0.010)", "Unexplained",
         pilot_summary),
        ("Naive against DR, one change with drift: true value",
         f"{lab_old['mean_truth']:.3f} (20 seeds)", f"{lab['mean_truth']:.3f} ({n_rep} seeds)"),
        ("Naive off by", f"{lab_abs(lab_old, 'naive')['value']:.3f}", val(lab_abs(lab, "naive"), 3)),
        ("DR off by", f"{lab_abs(lab_old, 'dr')['value']:.3f}", val(lab_abs(lab, "dr"), 3) +
         f"; closer than naive in {lab['paired']['dr_closer_than_naive']['k']} of {lab['paired']['dr_closer_than_naive']['n']} seeds. "
         f"To four places {lab_abs(lab, 'dr')['value']:.4f}, against {lab_abs(lab_same, 'dr')['value']:.4f} with the old settings on the same seeds"),
        ("Feedback loop: DR mean relative error",
         f"{100 * e_quoted['dr']['mean_relative_error']['value']:.1f}% (20 seeds)",
         f"{val(e_new['dr']['mean_relative_error'], 2, 100, '%')} ({n_rep} seeds). Same seeds, old settings: "
         f"{100 * e_old['dr']['mean_relative_error']['value']:.2f}%"),
        ("Feedback loop: SNIPW mean relative error",
         f"{100 * e_quoted['snipw']['mean_relative_error']['value']:.1f}%", val(e_new["snipw"]["mean_relative_error"], 2, 100, "%")),
        ("Feedback loop: IPW misses by more than 5%",
         f"{ci(e_quoted['ipw']['failure'], 0)}", f"{ci(e_new['ipw']['failure'], 1)}. Same seeds, old settings: {pct(e_old['ipw']['failure']['rate'])}"),
        ("DR 95% interval coverage",
         f"{ci(dr_cov_quoted, 0)}, {dr_cov_quoted['n']} evaluations",
         f"{ci(dr_cov_new)}, {dr_cov_new['n']:,} evaluations. Same seeds, old settings: {ci(dr_cov_old)}"),
        ("DR mean interval width", f"{e_quoted['dr']['mean_width']:.3f}",
         f"{e_new['dr']['mean_width']:.3f} (old settings on the same seeds: {e_old['dr']['mean_width']:.3f})"),
        ("Naive 95% interval coverage", ci(e_quoted["naive"]["coverage"], 0), ci(e_new["naive"]["coverage"])),
        ("Spearman, DR", f"{e_quoted['dr']['spearman']['value']:.3f}", val(e_new["dr"]["spearman"], 4)),
        ("True best policy picked, DR", ci(e_quoted["dr"]["picks_best_policy"], 0), ci(e_new["dr"]["picks_best_policy"])),
        ("Baselines in the benchmark", "Not reported with intervals",
         f"Direct method {val(e_new['dm']['mean_relative_error'], 2, 100, '%')}, DR with shrinkage "
         f"{val(e_new['dros']['mean_relative_error'], 2, 100, '%')} relative error; their own intervals cover "
         f"{pct(e_new['dm']['coverage']['rate'], 0)} and {pct(e_new['dros']['coverage']['rate'], 0)}"),
        ("DR error growth, round 1 to round 5 (RMSE)",
         f"{e_quoted['dr']['by_round'][0]['rmse']['value']:.4f} to {e_quoted['dr']['by_round'][-1]['rmse']['value']:.4f}",
         f"{e_new['dr']['by_round'][0]['rmse']['value']:.4f} to {e_new['dr']['by_round'][-1]['rmse']['value']:.4f}, "
         f"a factor of {val(e_new['dr']['rmse_growth_last_over_first'], 2)}"),
        ("Bootstrap by refit round (one DR estimate pooled over five rounds): coverage, width", "Not tested",
         "Before (cap 20): " + "; ".join(
             f"{name} {pct(pooled_before[k]['dr']['coverage']['rate'], 1)}, {pooled_before[k]['dr']['mean_width']:.4f}"
             for k, name in (("rows", "standard"), ("within_blocks", "rows inside each round"), ("whole_blocks", "whole rounds")))
         + ". After (cap √n): " + "; ".join(
             f"{name} {pct(pooled[k]['dr']['coverage']['rate'], 1)}, {pooled[k]['dr']['mean_width']:.4f}"
             for k, name in (("rows", "standard"), ("within_blocks", "rows inside each round"), ("whole_blocks", "whole rounds")))
         + ". The block bootstrap changes nothing; the cluster bootstrap over-covers at about three times the width"),
        ("Flag: how its thresholds were chosen", "By eye",
         f"Highest F1 on calibration seeds 20000 to 20099, in eight conditions. Scored once on seeds {flag_seeds}, which nothing "
         "else used. The flag's form was revised three times on the way, each time after looking at a scoring run (section 3)"),
        ("Flag: share of evaluations flagged", pct(c_quoted["flagged_share"], 0),
         f"{pct(c_bench['flagged_share'], 0)} at 5,000 rounds, the setting of the earlier numbers (untouched seeds, "
         f"{c_bench['n']} evaluations). From {pct(min(raised), 0)} to {pct(max(raised), 0)} across ten conditions"),
        ("Flag: precision (failed, among flagged)", f"{pct(c_quoted['precision'], 0)} (\"64% bad among flagged\")",
         f"{pct(c_bench['precision'], 0)} at 5,000 rounds, where {pct(c_bench['failure_rate'], 0)} fail at all"),
        ("Flag: recall (flagged, among failed)", pct(c_quoted["recall"], 0), f"{pct(c_bench['recall'], 0)} at 5,000 rounds"),
        ("Flag: failed among unflagged",
         f"{pct(c_quoted['failure_rate_unflagged'], 0)} ({c_quoted['fn']} of {c_quoted['fn'] + c_quoted['tn']}). The old flag on "
         f"{n_rep} seeds: {pct(c_old['failure_rate_unflagged'], 0)} ({c_old['fn']} of {c_old['fn'] + c_old['tn']})",
         f"{pct(c_bench['failure_rate_unflagged'], 0)} ({c_bench['fn']} of {c_bench['fn'] + c_bench['tn']}) at 5,000 rounds; "
         f"in {green['only_ipw_fails']} of those {green['any_fails']} only IPW failed"),
        ("Flag levels: SNIPW or DR fails at reliable / caution / unreliable",
         level_rates({lv: quoted_levels[lv]["robust"] for lv in quoted_levels}) + f" ({flag_quoted['n']} evaluations)",
         "At 5,000 rounds, like for like: " +
         " / ".join(pct_of(bench["by_level"][lv]["robust"]["k"], bench["by_level"][lv]["robust"]["n"])
                    for lv in ("reliable", "caution", "unreliable")) +
         ". Over ten conditions: " + level_rates({lv: fresh_levels[lv]["robust"] for lv in fresh_levels}) +
         f" ({fresh['n']:,} evaluations, untouched seeds)"),
        ("Flag: ESS and clipped-weight share, separately and combined", "Not evaluated",
         ("not scored" if not caution_rules else
          "Out of sample, for \"IPW, SNIPW or DR fails\" (F1 over ten conditions): " +
          ", ".join(f"{name} {one_threshold[name]['f1']:.3f}" for name in ranked) +
          ". Adding a clipped-weight threshold to the chosen score changes F1 by " +
          ("less than 0.001" if abs(combo_gain) < 0.0005 else f"{combo_gain:+.3f}"))),
        ("Γ: where it triggers with no confounder", "Not tested (one confounded dataset: Γ = 1.11 against a planted 3.6)",
         f"Median {g0['critical_gamma']['median']:.2f} on {g0['datasets']} unconfounded datasets; at Γ ≤ 1.5 in "
         f"{pct(g0['warns_at_or_below']['1.5']['rate'], 0)}, at Γ ≤ 1.25 in {pct(g0['warns_at_or_below']['1.25']['rate'], 0)}. "
         "Far above 10%, so it is relabelled a conservative bound"),
        ("Γ: triggered against planted (the largest in the log)", "1.11 against up to 3.6",
         "; ".join(f"{name}: {gamma[name]['critical_gamma']['median']:.2f} against {gamma[name]['planted_gamma_max_median']:.1f}"
                   for name in ("weak", "moderate", "strong"))),
        ("Misspecification and weak overlap", "Not tested",
         f"With one half wrong DR holds: coverage {pct(stress['propensity noise 50%']['estimators']['dr']['coverage']['rate'], 0)} under 50% random "
         f"propensity noise, {pct(min(dr_cov(k) for k in wrong_models), 0)} to {pct(max(dr_cov(k) for k in wrong_models), 0)} under three wrong reward models. "
         f"It stops being reliable under weak overlap (coverage {pct(dr_cov('weak overlap'), 0)}, "
         f"{pct(stress['weak overlap']['estimators']['dr']['failure']['rate'], 0)} miss by more than 5%) and with both halves wrong: "
         f"at 50% noise from {pct(max(dr_cov(k) for k in both_at_50), 0)} down to {pct(min(dr_cov(k) for k in both_at_50), 0)} depending on how wrong the model is, and "
         f"{pct(min(dr_cov(k) for k in both_systematic), 0)} to {pct(max(dr_cov(k) for k in both_systematic), 0)} under a systematic propensity error. "
         "The flag catches weak overlap and large random noise, nothing else"),
    ]
    table = ["| Test | Old | New |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in summary]

    weak = stress["weak overlap"]
    contains = min(gamma[k]["bound_contains_truth_at_planted_max"]["rate"] for k in ("weak", "moderate", "strong"))
    out = f"""# CausalGuard: validation results

The tables and figures here are written by `scripts/run_validation.py figures` from `results/*.json`; no number in a table is
typed by hand, and `tests/test_results_consistency.py` fails if this file is not what those files produce. Checks that were run
once by hand are quoted in the text and kept in `results/one_off_checks.md`.

**Which seeds were used for what.**

| Seeds | Used for |
|---|---|
| 2026 to 2045 | The 20 seeds the earlier numbers came from. Re-run here, with the earlier settings, as "Old". |
| 20000 to 20199 | Calibration. The weight cap and the flag's thresholds were chosen here. (The number of bootstrap resamples was raised from 300 to 1,000 by hand, after a look at these seeds that is not kept in this repository.) |
| 10000 to 10199 | Reporting. Every number under "New" except the flag's. No threshold or setting was chosen here. For the flag these seeds are seen data: its first version was scored here and then redesigned. Nothing but the flag differs between that run and this one. |
| 30000 to 30099 | Seen data for the flag as well: the previous version was scored here, and the review of that scoring led to the present one. Not run any more; its numbers are kept in `results/flag_history.json`. |
| {flag_seeds} | The flag's reporting set. Scored once, with the flag as shipped. |

What was not decided blind: which conditions to calibrate the flag over, and which score it reads. Both were settled after
looking at reporting seeds and at the Open Bandit sample, and section 3 gives the order in which that happened. The threshold
values themselves always came from calibration seeds.

"Old settings" means weights capped at 20 and 300 bootstrap resamples, as before. Intervals after a rate are exact
(Clopper-Pearson) 95% intervals; intervals after an average come from resampling whole seeds. A feedback-loop "evaluation" is one
refit round of one seed: {n_rep} seeds give {n_eval:,}. Exact intervals treat evaluations as independent; for DR's coverage the
design effect within seeds is {e_new['dr']['coverage_design_effect']['design_effect']:.2f}, so that is fair there.

## Summary

{chr(10).join(table)}

## 1. Real Open Bandit run

{full_part}
{sample_intro}

{ob_tables}

Each estimate is shown with its 95% bootstrap interval, then its error against the observed click rate in percentage points and
as a share of that rate. The observed click rate is a plain count, so its interval is the exact one. Settings:
{sample['settings']['n_bootstrap'] if sample else 'n/a':,} resamples, IPW and DR weights capped at the square root of the number of rounds (100), 3-fold cross-fitted
additive logistic reward model, seed {sample['settings']['seed'] if sample else 'n/a'}{'' if not stack else f"; run on Python {stack['python']} with scikit-learn {stack['scikit-learn']}"}. Full tables, with the logged average,
the direct method and obp's own replication of bts, are in `results/open_bandit_sample.md`.

**How to read {'the sample' if obf else 'it'}.**

- {ob.get('consistent')} of {ob.get('total')} estimates agree with the other policy's observed click rate within sampling noise. That is weak evidence:
  each log holds {ob.get('clicks_min')} to {ob.get('clicks_max')} clicks, the intervals are about ±{pct(ob.get('half_width'), 0)} of the click rate,
  and the logged average, which estimates nothing, also "agrees" in {ob.get('naive_consistent')} of {ob.get('naive_total')} runs. This sample shows that
  the pipeline runs on ZOZO's files and matches obp. It cannot show that the estimates are accurate.
- The flag reads unreliable on {ob.get('unreliable')} of {ob.get('runs')} runs, with a predicted standard error for SNIPW and DR of {pct(ob.get('rse_low'), 0)} to {pct(ob.get('rse_high'), 0)} of the
  value, and of {ob.get('rse_worst', 0):.0f} times the value for {ob.get('worst_run')}. The effective rounds and the predicted errors describe
  the weights before the cap, which is what SNIPW uses: in that run one round would carry a weight of {ob.get('heaviest', 0):,.0f}. The
  estimators' own intervals are narrower than that prediction, and not because they are safer. In these runs the rounds with
  the heaviest weights happen to hold no click, so resampling them barely moves IPW (the cap changes neither IPW nor its
  interval here); and DR's weights are capped at 100, which obp's default would not do (below).
  **The flag's reading here is by construction, not a test of the flag.** These runs were looked at before the flag took
  its present form. The flag as uploaded read reliable on {ob.get('uploaded_flag', {}).get('reliable')} of them ({min(ob.get('uploaded_reliable_ess') or [0]):,.0f} to {max(ob.get('uploaded_reliable_ess') or [0]):,.0f} effective rounds,
  estimates off by {pct(min(ob.get('uploaded_reliable_error') or [0]), 0)} to {pct(max(ob.get('uploaded_reliable_error') or [0]), 0)}), and the flag's score was changed because of that (section 3).
- "DR with shrinkage" looks best from bts because it shrinks towards the reward model, which here is close to
  the logged average, and the two policies happen to have similar click rates in this sample. It is not evidence of accuracy.
- bts's recorded propensities are not constant{'' if ob.get('bts_pairs') is None else f": in the All sample {ob.get('bts_varying')} of {ob.get('bts_pairs')} item-position pairs carry more than one value, from {ob.get('bts_pscore_min', 0):.6f} to {ob.get('bts_pscore_max', 0):.2f}"},
  because the sampler kept learning during the logging week. From random's logs,
  "bts" is therefore evaluated as its average item mix over the week, estimated from how often it showed each item at each
  position. That target is built from the same bts log whose click rate it is compared with; obp's own replication of bts (the
  sampler frozen at its starting prior) is the alternative, and `results/open_bandit_sample.md` shows both.
- The estimates that use the reward model (direct method, DR, DR with shrinkage) move in the third significant digit between
  scikit-learn versions on these files; IPW and SNIPW do not. `results/obp_crosscheck.md` was produced on the obp stack
  (Python 3.9, scikit-learn 1.0.2), so its CausalGuard column differs from the table above in those digits.

**The same estimators as obp.** {crosscheck.capitalize()}: handed identical rewards, actions, propensities, policy,
reward-model predictions and shrinkage level, CausalGuard's NumPy estimators and obp's return the same numbers
(`results/obp_crosscheck.md`). Three differences are deliberate and visible there. **IPW and DR are capped**: both sides of that
comparison use CausalGuard's cap (the square root of the number of rounds), while obp's own default is no cap.{cap_note} For SNIPW
obp bootstraps with the weight total
held fixed; CausalGuard recomputes the ratio in every resample, which gives a wider and more honest interval when one round
dominates. And DR with shrinkage chooses its level by the same rule as obp (SLOPE) with a wider confidence band than obp's
default, so it shrinks more readily{'' if not tuning else f": on these files the two pick the same level in {tuning['same_level']} of {tuning['cases']} cases, and with obp's band CausalGuard picks obp's level in {tuning['same_level_with_obp_band']} of {tuning['cases']}"}.

**To run the full dataset yourself**{' (the command behind the tables above, which also had `--bts-prior`)' if obf else ''}:

```bash
# download https://research.zozo.com/data.html and unzip it, giving open_bandit_dataset/{{bts,random}}/{{all,men,women}}/
python scripts/run_open_bandit.py --data-dir /path/to/open_bandit_dataset \\
    --out results/open_bandit_full.json --markdown results/open_bandit_full.md
```

Add `--bts-prior path/to/prior_bts.yaml` for obp's replication of bts as well. The file is obp's
`obp/policy/conf/prior_bts.yaml`; `--download-sample DIR` fetches a copy to `DIR/prior_bts.yaml`. The script checks every input
before it reads a log and saves each campaign as it finishes. It reads only the columns it needs, in chunks. {run_cost}

## 2. Pilot consistency

{pilot_section}

## 3. Reliability flag

Failure means an estimate misses the true value by more than 5%.

**What the flag reads.** Two numbers, both worked out from the weights and the logged rewards before any estimate is read:

- **SNIPW's and DR's predicted relative standard error:** sd(reward) / (mean(reward) × √(effective sample size)).
- **IPW's:** the same with the spread of the weights added, √(that² + 1/effective sample size − 1/rounds). IPW does not divide by
  the weight total, so it also pays for how much the weights themselves vary.

The flag turns to **caution when IPW's is above {100 * shipped['RELATIVE_SE_IPW_CAUTION']:g}%** (target: IPW, SNIPW or DR fails) and to **unreliable when SNIPW's and DR's
is above {100 * shipped['RELATIVE_SE_UNRELIABLE']:g}%** (target: SNIPW or DR fails). Each threshold is the highest-F1 rule over {cal['flag']['evaluations']:,} calibration evaluations in
eight conditions. Four floors are not calibrated. Two are the original code's: a mean weight far from 1, and a new policy that
asks about actions the log never took. Two were added in review: fewer than {shipped['ESS_ABSOLUTE_UNRELIABLE']:g} effective rounds, or a log with no reward at
all, is always unreliable. On the untouched seeds the floors together changed the level of {sum(moved.values())} of {fresh['n']:,} evaluations
({moved_text}).

**How it got here, in the order it happened.** In fairness to the split between seeds:

{history}

**ESS and clipped-weight share, separately and combined.** Each rule's threshold is the one with the best F1 on the calibration
seeds. The third column is that in-sample F1; the columns after it score the same rule, threshold fixed, on the untouched seeds.

{calibrated_rules_table(cal, fresh, bench) if caution_rules else '_calibration.json was not beside the results when they were produced._'}

Out of sample the order among single scores for "IPW, SNIPW or DR fails" is {', '.join(ranked)}. At the 5,000-round
setting alone it is {', '.join(bench_ranked)}. The clipped-weight share is still reported beside the flag. It does not move
it: added to the chosen score it changes F1 by {"less than 0.001" if abs(combo_gain) < 0.0005 else f"{combo_gain:+.3f}"} out of sample.

**The flag on untouched seeds, at 5,000 rounds per period** (seeds {flag_seeds}, {c_bench['n']} evaluations; {pct(c_bench['failure_rate'], 0)} have a failing
estimate). This is the setting the earlier numbers came from. Flagged {pct(c_bench['flagged_share'])}, precision
{ci(dict(rate=c_bench['precision'], low=c_bench['precision_ci'][0], high=c_bench['precision_ci'][1])) if c_bench['precision'] is not None else 'n/a'}, recall {ci(dict(rate=c_bench['recall'], low=c_bench['recall_ci'][0], high=c_bench['recall_ci'][1])) if c_bench['recall'] is not None else 'n/a'}.

{confusion_table(c_bench, "Flag raised (caution or unreliable)", "IPW, SNIPW or DR failed")}

When the flag is not raised here, a failing estimate turns up in {pct_of(green['any_fails'], green['n'])} of evaluations; in {green['only_ipw_fails']} of those {green['any_fails']} it
is IPW alone, and SNIPW or DR fails in {pct_of(green['snipw_or_dr_fails'], green['n'])}.

**In every condition** (two were never calibrated on):

{flag_condition_table(transfer)}

Read the last row with care. In {near_constant} of the ten conditions the flag is raised on at least 90% or at most 10% of evaluations, so
inside a condition it is close to a constant, and the pooled precision and recall mostly measure telling the conditions apart
(a large log with a common reward from a small one with a rare reward), not skill inside one. The column "precision over the
failure rate" is what the flag adds inside one condition. The pooled exact intervals also treat {fresh['n']:,} evaluations as independent, while
the same 100 seeds run in every condition.

Failure rate by flag level, all ten conditions together:

{flag_level_table(fresh)}

Pooled over the ten conditions, when the flag is green SNIPW or DR misses by more than 5% in {pct(fresh_levels['reliable']['robust']['rate'], 0)} of evaluations; at caution in
{pct(fresh_levels['caution']['robust']['rate'], 0)}; at unreliable in {pct(fresh_levels['unreliable']['robust']['rate'], 0)}{'' if not by_seed else f" (resampling whole seeds: {pct(by_seed['reliable']['robust']['low'], 0)} to {pct(by_seed['reliable']['robust']['high'], 0)}, {pct(by_seed['caution']['robust']['low'], 0)} to {pct(by_seed['caution']['robust']['high'], 0)} and {pct(by_seed['unreliable']['robust']['low'], 0)} to {pct(by_seed['unreliable']['robust']['high'], 0)})"}. IPW still fails in
{pct(fresh_levels['reliable']['ipw']['rate'], 0)} of green evaluations: the caution threshold sits where a 5% miss is a one-standard-error event for IPW, so just under
it such a miss is still common. These are pooled figures too. At 5,000 rounds alone the three levels read
{" / ".join(pct_of(bench["by_level"][lv]["robust"]["k"], bench["by_level"][lv]["robust"]["n"]) for lv in ("reliable", "caution", "unreliable"))}: there the unreliable level is almost never reached, and the
separation is between green and caution. {never_unreliable}

**Whose error the scores predict.** Each estimator's own bootstrap standard error, as a share of its value, divided by the score
(medians over the {fresh['n']:,} untouched evaluations; 1 means the score describes that estimator):

| Estimator | Its bootstrap error over SNIPW's and DR's predicted error | Over IPW's predicted error |
|---|---|---|
| IPW | {ratio.get('ipw', {}).get('median', float('nan')):.2f} (10th to 90th percentile {ratio.get('ipw', {}).get('p10', float('nan')):.2f} to {ratio.get('ipw', {}).get('p90', float('nan')):.2f}) | {own.get('median', float('nan')):.2f} ({own.get('p10', float('nan')):.2f} to {own.get('p90', float('nan')):.2f}) |
| SNIPW | {ratio.get('snipw', {}).get('median', float('nan')):.2f} ({ratio.get('snipw', {}).get('p10', float('nan')):.2f} to {ratio.get('snipw', {}).get('p90', float('nan')):.2f}) | |
| Doubly robust | {ratio.get('dr', {}).get('median', float('nan')):.2f} ({ratio.get('dr', {}).get('p10', float('nan')):.2f} to {ratio.get('dr', {}).get('p90', float('nan')):.2f}) | |

This is what the review of the previous version turned on: one score for both levels described SNIPW and DR and under-warned
for IPW.

**Every version of the flag on the same untouched evaluations.** All ten conditions together:

{flag_versions_table(fresh)}

At 5,000 rounds only:

{flag_versions_table(bench)}

The first calibrated version was chosen for the 5,000-round setting alone, which is where to compare its two rows. A version
that is raised nearly everywhere has high recall for that reason and no other. Against the previous version, the shipped one
is raised less often over the ten conditions ({pct(fresh['flagged_vs_any']['flagged_share'], 0)} against {pct(fresh['versions']['previous']['flagged_vs_any']['flagged_share'], 0)}) with higher precision ({pct(fresh['flagged_vs_any']['precision'], 0)} against {pct(fresh['versions']['previous']['flagged_vs_any']['precision'], 0)}) and lower
recall ({pct(fresh['flagged_vs_any']['recall'], 0)} against {pct(fresh['versions']['previous']['flagged_vs_any']['recall'], 0)}), and it leaves SNIPW or DR failing a little more often when green ({pct(fresh_levels['reliable']['robust']['rate'], 0)} against
{pct(fresh['versions']['previous']['robust_by_level']['reliable']['rate'], 0)}). At the 5,000-round setting alone a plain count of effective rounds has an F1 of {bench_rules.get('effective rounds', {}).get('f1', float('nan')):.3f}, against {c_bench['f1']:.3f} for the
flag as shipped: the shipped score earns its place across log sizes and reward rates, not inside that one setting.

![Precision and recall of the flag](results/figures/flag_precision_recall.png)

**The earlier numbers, re-measured.** "64% bad among flagged, 0% among unflagged" came from 100 evaluations in which the old flag
was raised on {pct(c_quoted['flagged_share'], 0)} of them, so "0% among unflagged" was 0 of {c_quoted['fn'] + c_quoted['tn']}. On the {n_rep} reporting seeds
with the old settings, the old flag is raised on {pct(c_old['flagged_share'], 0)} of evaluations with precision {pct(c_old['precision'], 0)} and recall
{pct(c_old['recall'], 0)}, and {pct(c_old['failure_rate_unflagged'], 0)} of unflagged evaluations fail ({c_old['fn']} of {c_old['fn'] + c_old['tn']}). Its precision was high because
{pct(c_old['failure_rate'], 0)} of all evaluations had a failing estimate: IPW capped at 20 failed {pct(e_old['ipw']['failure']['rate'], 0)} of the time, predictably. With the cap at
√n that drops to {pct(e_new['ipw']['failure']['rate'], 0)}, and what is left is mostly chance, which no gate can call one by one.

**On the reporting seeds** (seen data for the flag, shown for completeness): the flag as shipped is raised on {pct(c_new['flagged_share'])} of the
{flag_new['n']:,} evaluations, with precision {pct(c_new['precision'])} and recall {pct(c_new['recall'])}.
"""
    out += f"""
## 4. DR interval coverage, and the bootstrap by refit round

**The comparison asked for.** One doubly robust estimate pooled over a seed's five refit rounds, with four ways to resample,
before (weights capped at 20, the setting the 86% came from) and after (capped at √n), on the same {n_rep} reporting seeds:

{scheme_table(loop)}

![Coverage and width under four resampling schemes](results/figures/bootstrap_schemes.png)

(The figure shows the "after" columns.)

- **At a cap of 20 the standard bootstrap under-covers here too:** {ci(pooled_before['rows']['dr']['coverage'])}. Resampling rows inside each refit round
  leaves it at {pct(pooled_before['within_blocks']['dr']['coverage']['rate'], 1)}, with the same width. The refit structure is not what the row bootstrap misses.
- **Resampling whole refit rounds reaches {pct(pooled_before['whole_blocks']['dr']['coverage']['rate'], 1)} at a cap of 20, but by making the interval {pooled_before['whole_blocks']['dr']['mean_width'] / pooled_before['rows']['dr']['mean_width']:.1f} times as wide.** It
  over-covers at both caps ({pct(pooled['whole_blocks']['dr']['coverage']['rate'], 1)} after), because with five rounds it treats the drift between them as sampling error. It
  is not a repair: it would hide the problem at three times the width.
- **The pooled estimate's error is the same at both caps** (RMSE {pooled_before['rows']['dr']['rmse']:.4f} before, {pooled['rows']['dr']['rmse']:.4f} after). What the new cap changes
  is the interval, {pooled_before['rows']['dr']['mean_width']:.4f} to {pooled['rows']['dr']['mean_width']:.4f} wide, which now matches that error.

This table is about one estimate pooled over the five rounds. The 86% in the request, and the table further down, are about
each round's own estimate; the pooled estimate was needed to have rounds to resample at all.

**Why refits were not the cause.** A refit makes the next round's logging policy depend on earlier data. But that policy and its
propensities are known when the round is evaluated, so within a round the logged rounds are independent draws. The data agree:
the DR errors of one seed's rounds are uncorrelated (mean correlation {new['dependence_between_rounds']['mean_correlation']:+.3f} between rounds), and
the coverage indicator's design effect within seeds is {e_new['dr']['coverage_design_effect']['design_effect']:.2f}.

**What the cause was.** At a cap of 20 the interval is narrower than the error it has to cover, and more so with each refit. An
interval that covers 95% has to be about 3.92 times the root-mean-square error wide. Per round, with the old settings it is
{width_over_needed(e_old['dr']):.0%} of that on the reporting seeds ({width_over_needed(e_old['dr']['by_round'][0]):.0%} in round 1, {width_over_needed(e_old['dr']['by_round'][-1]):.0%} in round {e_old['dr']['by_round'][-1]['round']}); with the new ones {width_over_needed(e_new['dr']):.0%}.
A cap removes variance, which the bootstrap sees, and adds bias, which it cannot see. The average bias is small: the mean
error is {e_old['dr']['bias']['value']:+.4f} ({e_old['dr']['bias']['low']:+.4f} to {e_old['dr']['bias']['high']:+.4f}) at a cap of 20 against {e_new['dr']['bias']['value']:+.4f} ({e_new['dr']['bias']['low']:+.4f} to {e_new['dr']['bias']['high']:+.4f}) now, beside an RMSE of
{e_old['dr']['rmse']['value']:.4f}. So a constant offset explains little of the gap. What fits these numbers is a bias that differs from one
refit policy to the next; that reading was not tested directly.

The cap was chosen on the calibration seeds by this rule: DR coverage of at least 94% overall and 93% in every round, then
the narrowest interval.

| Cap on weights | DR coverage (calibration) | Lowest round | Mean width | RMSE | Passes |
|---|---|---|---|---|---|
""" + "\n".join(
        f"| {name if name != 'sqrt(n)' else '√n (71 at 5,000 rounds)'} | {ci(v['coverage'])} | {pct(v['min_round_coverage'])} | "
        f"{v['mean_width']:.4f} | {v['rmse']:.4f} | {'yes' if v['passes'] else 'no'}{' **(chosen)**' if name == cal['clip_rule']['chosen'] else ''} |"
        for name, v in clip_cal.items()) + f"""

The rule was written after these same calibration seeds had been explored with the same five caps, so read it as a description
of the choice, not as a rule fixed before looking. The choice is also close: {near_miss} Either would have been
a choice made on calibration seeds only; no reporting seed was involved. The number of bootstrap resamples (1,000 in place of
300) was raised by hand; the comparison behind it used calibration seeds and is not kept in this repository.

**Coverage and width, before and after, on the reporting seeds** (per refit round, as the benchmark reports it):

{coverage_round_table(loop)}

![DR interval coverage by refit round](results/figures/dr_coverage_by_round.png)

On the reporting seeds DR's interval covers the truth {ci(dr_cov_new)} of the time, against {ci(dr_cov_old)} for the old settings on
the same seeds and the quoted {ci(dr_cov_quoted, 0)} on the original 100 evaluations. That is at the bottom edge of the 93 to 97%
target, and its own interval stops short of 95%. The price: intervals {e_new['dr']['mean_width'] / e_old['dr']['mean_width'] - 1:.0%} wider and a mean relative
error of {100 * e_new['dr']['mean_relative_error']['value']:.2f}% instead of {100 * e_old['dr']['mean_relative_error']['value']:.2f}%. Part of the earlier 86% was the size of the sample: its own
interval runs from {pct(dr_cov_quoted['low'], 0)} to {pct(dr_cov_quoted['high'], 0)}, and the same settings give {pct(dr_cov_old['rate'])} on {dr_cov_old['n']:,} evaluations.

## 5. Statistical rigor

**Naive against DR, one change with drift** ({lab['estimators']['dr']['coverage']['n']} seeds; the new policy is no better than the old one, the context mix
moves towards easier rounds). True value {lab['mean_truth']:.3f}; true lift {lab['lift']['mean_true_lift']:+.4f}.

{estimator_table(lab, with_rank=False)}

The naive number is further from the truth than DR in {lab['paired']['dr_closer_than_naive']['k']} of {lab['paired']['dr_closer_than_naive']['n']} seeds (mean gap
{val(lab['paired']['mean_gap_naive_minus_dr'], 3)}; Wilcoxon signed-rank p = {lab['paired']['wilcoxon_p']:.0e}). Before/after reports a significant improvement in
{pct(lab['lift']['naive']['claims_improvement']['rate'], 0)} of seeds; its lift interval contains the true lift in {pct(lab['lift']['naive']['interval_covers_true_lift']['rate'], 0)}. DR's does in
{ci(lab['lift']['dr']['interval_covers_true_lift'])}. With the old settings on the same seeds DR is off by {lab_abs(lab_same, 'dr')['value']:.4f} instead of
{lab_abs(lab, 'dr')['value']:.4f}, and its interval covers the truth in {ci(lab_same['estimators']['dr']['coverage'])} instead of {ci(lab['estimators']['dr']['coverage'])}. In a single
logged period the wider cap buys nothing: its gain is in the later refit rounds, where overlap is thinner (section 4).

**Feedback-loop benchmark** ({n_rep} seeds, five refit rounds, {n_eval:,} evaluations):

{estimator_table(new)}

These are not two separate experiments: for the same seed the single change above is round 1 of the feedback loop, with the
same logs and the same estimates. Only the naive number differs, and {n_rep} of the {n_eval:,} evaluations are shared.

**Error growth across refit rounds** (RMSE):

{growth_table(new)}

![Error growth across refit rounds](results/figures/error_growth.png)

Before/after's error falls across rounds only because its error here is the drift, which is constant, on a rising reward level.
The direct method and DR with shrinkage have the lowest error and the worst coverage: their intervals leave out their bias.
{'' if not shrink else f"DR with shrinkage is close to the direct method here because SLOPE chose the strongest shrinkage on the grid ({strongest}) in {pct_of(shrink[strongest], sum(shrink.values()))} of evaluations."}

## 6. Γ sensitivity: how often it triggers with nothing hidden

{g0['datasets']} simulated datasets per row. "Triggers" means the smallest Γ at which the worst-case bound lets the apparent lift reach zero.

{gamma_table(r['gamma'])}

![Triggered Γ against planted Γ](results/figures/gamma_triggered_vs_planted.png)

- With **no hidden confounder** the bound still triggers at Γ ≤ 1.5 in {pct(g0['warns_at_or_below']['1.5']['rate'], 0)} of datasets and at Γ ≤ 1.25 in
  {pct(g0['warns_at_or_below']['1.25']['rate'], 0)} (median {g0['critical_gamma']['median']:.2f}). As a warning that is a false-alarm rate far above 10%, so it has been
  **relabelled a conservative bound** in the engine's output, the report and the tool page, which now quote these rates.
- These rates are for the tool's default scenario, where the apparent lift averages {g0['mean_abs_apparent_lift']:.3f} in size. The triggered Γ follows
  the size of the lift, so a scenario with a larger lift triggers higher; the relabelling does not depend on that, the quoted
  rates do, and the tool now says which scenario they describe.
- The triggered Γ leaves sampling noise out. With nothing hidden, the lift's own interval already includes zero in
  {pct_of(g0['not_significant_even_without_confounding']['k'], g0['not_significant_even_without_confounding']['n'])} of datasets, and in {g0['outcomes']['artefact_and_missed']} the apparent direction is wrong. The tool's headline used to
  say the lift was "guaranteed" below the triggered Γ. It no longer does: it gives the value with sampling noise allowed for
  beside it, and says so when the lift is inside sampling noise to begin with.
- The triggered Γ barely moves with the strength of the confounder: {gamma['weak']['critical_gamma']['median']:.2f}, {gamma['moderate']['critical_gamma']['median']:.2f} and
  {gamma['strong']['critical_gamma']['median']:.2f} for weak, moderate and strong, against largest planted values of {gamma['weak']['planted_gamma_max_median']:.1f},
  {gamma['moderate']['planted_gamma_max_median']:.1f} and {gamma['strong']['planted_gamma_max_median']:.1f} (the planted Γ varies from round to round; 95% of rounds are within {gamma['weak']['planted_gamma_p95_median']:.1f}, {gamma['moderate']['planted_gamma_p95_median']:.1f} and
  {gamma['strong']['planted_gamma_p95_median']:.1f}). It measures how small the apparent lift is, not how much is hidden.
- What it does do: at the planted Γ the bound contains the truth in {pct(contains, 0)} of confounded datasets, while DR's
  ordinary interval contains it in {pct(gamma['weak']['dr_interval_covers_truth']['rate'], 0)}, {pct(gamma['moderate']['dr_interval_covers_truth']['rate'], 0)} and
  {pct(gamma['strong']['dr_interval_covers_truth']['rate'], 0)} (and in {pct(g0['dr_interval_covers_truth']['rate'], 0)} with nothing hidden). The bound is valid. It is just far wider than the
  bias a confounder causes: the estimate needed only Γ = {gamma['moderate']['needed_gamma_median']:.2f} under moderate confounding.

## 7. Misspecification and weak overlap

One logged period of 5,000 rounds, no drift, {r['stress']['seeds']['count']} seeds per row. In every row but one the new policy is truly better than the old
one ({stress['baseline']['mean_true_lift']:+.3f}); the weak-overlap row sharpens the logging policy and uses a different, noisier new policy that is
worse ({weak['mean_true_lift']:+.3f}), so it is a different problem as well as a harder one. Each estimator cell is mean relative error / coverage of the
95% interval.

{stress_table(r['stress'])}

- **Propensity noise** (each recorded propensity multiplied by log-normal noise and capped at 1, so at 50% roughly one
  recorded propensity in eight sits at the cap): DR and SNIPW are unaffected up to 50%. IPW is
  not: at 25% its interval covers {pct(stress['propensity noise 25%']['estimators']['ipw']['coverage']['rate'], 0)}, at 50% {pct(stress['propensity noise 50%']['estimators']['ipw']['coverage']['rate'], 0)}, because the noise
  inflates every weight on average.
- **Systematic propensity error** (the log claims the policy explored more than it did): IPW and SNIPW lose coverage
  ({pct(stress['systematic propensity error']['estimators']['ipw']['coverage']['rate'], 0)} and {pct(stress['systematic propensity error']['estimators']['snipw']['coverage']['rate'], 0)}); DR holds at
  {pct(stress['systematic propensity error']['estimators']['dr']['coverage']['rate'], 0)} because the reward model is right.
- **Wrong reward model, right propensities.** Three ways of being wrong: no shape but the right level (a constant at the
  logged average), the level wrong too (a constant at 0.5), and the fitted model with its actions mixed up. The direct method is
  useless in all three (coverage {pct(max(stress[k]['estimators']['dm']['coverage']['rate'] for k in wrong_models), 0)}; with a constant model its interval has no width at all, so that 0% is
  by construction). DR holds at {", ".join(pct(dr_cov(k), 0) for k in wrong_models)} because the propensities are right.
  DR with shrinkage does not: {", ".join(pct(dros_cov(k), 0) for k in wrong_models)}. It leans on the model.
- **Where DR stops being reliable.** (a) Weak overlap: {pct(weak['mean_ess_ratio'])} effective sample, DR covers {pct(weak['estimators']['dr']['coverage']['rate'], 0)} and misses by
  more than 5% in {pct(weak['estimators']['dr']['failure']['rate'], 0)} of seeds. (b) Both halves wrong, and then how wrong the model is decides. With only its
  shape wrong and random propensity noise DR degrades slowly: {pct(dr_cov('both wrong: noise 10%'), 0)}, {pct(dr_cov('both wrong: noise 25%'), 0)} and {pct(dr_cov('both wrong: noise 50%'), 0)} at 10%, 25% and 50%. That is the
  mildest case, because a model at the right level leaves little for the noisy weights to multiply. With the level wrong too
  it is {pct(dr_cov('both wrong, level too: noise 25%'), 0)} at 25% noise and {pct(dr_cov('both wrong, level too: noise 50%'), 0)} at 50%; with the actions mixed up, {pct(dr_cov('both wrong, actions mixed up: noise 50%'), 0)} at 50%. Under a systematic
  propensity error it is {pct(dr_cov('both wrong: systematic'), 0)} and {pct(dr_cov('both wrong, level too: systematic'), 0)}.
- **Does the flag catch it?** Weak overlap: {pct_of(weak['flag']['unreliable']['k'], weak['flag']['unreliable']['n'])} at unreliable. 50% propensity noise:
  {pct_of(stress['propensity noise 50%']['flag']['flagged']['k'], stress['propensity noise 50%']['flag']['flagged']['n'])} raised, through the mean-weight check. Everything else is raised about as often as the baseline
  ({pct(stress['baseline']['flag']['flagged']['rate'], 0)}): {pct(stress['propensity noise 25%']['flag']['flagged']['rate'], 0)} at 25% noise, {pct(stress['systematic propensity error']['flag']['flagged']['rate'], 0)} under systematic error, {pct(stress['wrong reward model']['flag']['flagged']['rate'], 0)} with a wrong
  model. The flag reads how much usable data the weights leave. It cannot see that a propensity or a model is wrong. (These
  flag columns are on the reporting seeds, which are seen data for the flag; no flag decision was taken from them.)

## Known limitations

{real_limits}
3. **DR coverage is {pct(dr_cov_new['rate'])}, not 95%.** The interval ({pct(dr_cov_new['low'])} to {pct(dr_cov_new['high'])}) sits on the lower edge of the 93 to 97% target,
   and the rule the cap was chosen by (94% overall, 93% in every round) is not met on the reporting seeds (round 1: {pct(e_new['dr']['by_round'][0]['coverage']['rate'])}).
   In the single-change test the new settings cover {pct(lab['estimators']['dr']['coverage']['rate'])} against {pct(lab_same['estimators']['dr']['coverage']['rate'])} for the old.
   The gain came from the weight cap, not from the bootstrap, and it cost width and accuracy. The choice of √n over a cap of 50
   turned on one calibration evaluation in 200.
4. **The direct method's and DR-with-shrinkage's intervals are not confidence intervals for the truth.** They cover
   {pct(e_new['dm']['coverage']['rate'], 0)} and {pct(e_new['dros']['coverage']['rate'], 0)}: sampling noise only, bias left out (obp's are the same).
5. **The flag is a statement of odds, and only about variance.** At the 5,000-round setting its precision is {pct(c_bench['precision'], 0)} where {pct(c_bench['failure_rate'], 0)}
   fail anyway, and its recall is {pct(c_bench['recall'], 0)}. The pooled figures over ten conditions mostly measure telling the conditions
   apart. A green flag leaves IPW failing in {pct(fresh_levels['reliable']['ipw']['rate'], 0)} of evaluations. It is blind to bias: wrong propensities, a wrong reward
   model, hidden confounding (section 7).
6. **The flag's form was revised three times, each time after looking at a scoring run** (section 3). Its thresholds always came
   from calibration seeds, and the numbers quoted for it come from seeds scored once. Its reading on the Open Bandit runs is not
   independent evidence.
7. **The weight cap and the flag's thresholds were chosen in one simulator** (6 actions, 5 context features, logistic rewards,
   reward rates of 0.3 to 0.8), on one Python stack. They are documented choices, not universal constants.
8. **Γ is a conservative bound, not a detector.** It cannot tell confounded data from clean data and triggers near {g0['critical_gamma']['median']:.2f} either way.
9. **The ranking test is easy.** The seven candidate policies are far apart in value, so a Spearman near 1 says little about close
   calls.
10. **The pilot numbers were not reproduced digit for digit.** A drift setting of this simulator gives them closely
    (section 2); whether that is how the pilot was run cannot be settled without its script.
11. **Propensity noise in section 7 is the benign kind** (unrelated to the action or the reward), every stress test is a
    single logged period, and the weak-overlap row changes the new policy as well as the overlap.
12. **DR with shrinkage is not obp's tuned estimator in every case.** It runs the same rule with a wider confidence band, so
    it can shrink where obp would not. On the Open Bandit files the two agree; on logs where the rule stops early they can differ.
    `tune_shrinkage(..., delta=0.2)` gives obp's choice.
13. **Numbers move slightly with library versions.** In the closed loop the logistic solver changes which actions later rounds
    log; the differences are inside seed noise. In the single-change test the true value, the naive number, IPW and SNIPW are
    identical across the two stacks tried, and the model-based estimates move in the fifth decimal. On the Open Bandit files
    the model-based estimates move in the third significant digit. The calibration was run on Python 3.13 only.

## Reproduce

```bash
pip install -r requirements-dev.txt
python scripts/run_validation.py calibrate      # about 6 minutes on 4 cores: chooses the weight cap and the flag's thresholds
python scripts/run_validation.py report         # about 12 minutes: every number above
python scripts/run_validation.py figures        # figures and this file
python scripts/run_open_bandit.py --download-sample data/open_bandit_dataset_small \\
    --out results/open_bandit_sample.json --markdown results/open_bandit_sample.md
# with obp installed (Python 3.8 or 3.9): the estimators against obp's, and the search for the pilot's numbers
python scripts/crosscheck_obp.py --data-dir data/open_bandit_dataset_small \\
    --out results/obp_crosscheck.json --markdown results/obp_crosscheck.md
python scripts/pilot_consistency_obp.py
python scripts/pilot_consistency_lab.py --out results/pilot_consistency_lab.json   # the pilot's numbers in this simulator
```
{alone_note}
`results/flag_history.json` is copied out of this repository's history by `scripts/flag_history.py` and is not regenerated by
the commands above.
"""
    return out
