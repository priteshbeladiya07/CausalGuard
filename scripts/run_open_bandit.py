"""Cross-policy check on ZOZO's real Open Bandit Dataset.

For each campaign (All first, then Men and Women) this does what the abstract describes:

* **bts -> random**: log from the bts policy, estimate the uniform random policy's value from
  the recorded propensities, and compare with the click rate random actually achieved;
* **random -> bts**: log from random, estimate bts's value, compare with bts's observed click rate.

Every estimate comes with its 95% bootstrap interval, its error against the observed click
rate, and the reliability flag.

The full dataset (26.9 million rounds; a 413 MB download, 11.7 GB of CSV once unzipped):

    # 1. download https://research.zozo.com/data.html and unzip it, so that you have
    #    open_bandit_dataset/{bts,random}/{all,men,women}/{all,men,women}.csv
    python scripts/run_open_bandit.py --data-dir /path/to/open_bandit_dataset \
        --out results/open_bandit_full.json --markdown results/open_bandit_full.md

The official 10,000-round sample that ships with obp (real ZOZO rounds, small):

    python scripts/run_open_bandit.py --download-sample data/open_bandit_dataset_small \
        --out results/open_bandit_sample.json --markdown results/open_bandit_sample.md

Add ``--bts-prior path/to/prior_bts.yaml`` (obp's ``obp/policy/conf/prior_bts.yaml``; fetched
with ``--download-sample``) to also evaluate bts the way obp replicates it: the Thompson
sampler frozen at the Beta parameters it started the logging period with.

Time and memory: on the full dataset (the largest file, bts/all, holds 12.4 million rounds) the
whole run took 12 minutes on 4 cores and peaked at 5.0 GB (results/one_off_checks.md).
``--max-rows`` keeps a uniform random sample of each log if that is too much.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from causalguard.engine import params  # noqa: E402
from causalguard.engine.real_logs import (OPEN_BANDIT_CAMPAIGNS, OPEN_BANDIT_ITEMS, OPEN_BANDIT_POLICIES,  # noqa: E402
                                          bts_action_dist, load_open_bandit, open_bandit_file, read_bts_prior,
                                          run_real_log)

SAMPLE_SOURCE = "https://raw.githubusercontent.com/st-tech/zr-obp/master"
SAMPLE_ROWS = 10_000
# SHA-256 of the six campaign files of the official small sample, as published in the obp repository and
# shipped inside the obp 0.5.5 package (the two copies are byte-identical). A folder is called "the official
# sample" only when the files that were read match these; a row count proves nothing.
OFFICIAL_SAMPLE_SHA256 = {
    "bts/all": "0ad874e4dbf6902f0845dd478ad8dde5ef6903583d3ffaace78411bdad064106",
    "bts/men": "db6d1f7ed2d591ba521533e45286d4c1fba7fe57a8ad2e80342210335f43c527",
    "bts/women": "e5d1b49a39b608585a2f3014a3f54970430cd37a495c1b73fceb85cdf428a5b8",
    "random/all": "7168295b6e0a9eabcf3392320a5dd434e542b68e705d5cd9491499af589812f1",
    "random/men": "ede6d08c6877f99cd3770f7d09e26c738e6aa6de4445ccccfb1356ba5d06b1eb",
    "random/women": "e65f3bd3beb17664fa69cc129bf7bf852a775f8ffa630506e505fc905315bb34",
}
HASH_UP_TO_BYTES = 64 * 1024 * 1024             # the sample's files are 3 to 5 MB; full-size ones are not hashed
SHOWN = ("ipw", "snipw", "dr", "dros")          # the estimators the task asks for
CONTEXT_ROWS = ("naive", "dm")                  # shown underneath for context


def file_sha256(path: Path):
    """SHA-256 of a small file; ``None`` for one too large to be the sample."""
    import hashlib
    if path.stat().st_size > HASH_UP_TO_BYTES:
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_sample(target: Path) -> None:
    """Fetch the official small sample (and obp's bts prior) from the obp repository."""
    wanted = [(f"obd/{policy}/{campaign}/{name}", target / policy / campaign / name)
              for policy in OPEN_BANDIT_POLICIES for campaign in OPEN_BANDIT_CAMPAIGNS
              for name in (f"{campaign}.csv", "item_context.csv")]
    wanted.append(("obp/policy/conf/prior_bts.yaml", target / "prior_bts.yaml"))
    wanted.append(("obd/README.md", target / "README_obd.md"))
    for remote, local in wanted:
        if local.exists() and local.stat().st_size > 0:
            continue
        local.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(f"{SAMPLE_SOURCE}/{remote}", timeout=120) as response:
                    local.write_bytes(response.read())
                break
            except OSError as exc:                       # includes URLError and timeouts
                if attempt == 3:
                    raise SystemExit(f"Could not download {remote}: {exc}")
                time.sleep(2 ** (attempt + 1))
        print(f"downloaded {local.relative_to(target)}", file=sys.stderr)


def peak_memory_gb():
    """Largest resident memory this process reached, where the platform reports it."""
    try:
        import resource
    except ImportError:                                  # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2), 2)


def parse_clip(text: str):
    """``--clip``: 0 for the square root of the number of rounds, "none" for no cap, or a cap of at least 1."""
    if str(text).strip().lower() in ("none", "off", "no"):
        return None
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError('give 0 (automatic), "none" (no cap, obp\'s default) or a cap of at least 1')
    if value != 0 and not (np.isfinite(value) and value >= 1):
        raise argparse.ArgumentTypeError('give 0 (automatic), "none" (no cap, obp\'s default) or a cap of at least 1')
    return value


def settings(args, **overrides) -> dict:
    # The cap is checked by parse_clip and set after validation: the site limits a typed cap to 1,000, which is
    # below the automatic cap of a full-size log (the square root of 12 million rounds is about 3,500).
    raw = {**params.defaults("real_log"), "seed": args.seed, "clip": 0, "n_folds": args.n_folds,
           "n_bootstrap": args.n_bootstrap, "ci_level": f"{args.ci_level:.2f}", **overrides}
    clean, errors = params.validate("real_log", raw)
    if errors:
        raise SystemExit("Invalid settings: " + "; ".join(errors.values()))
    clean["clip"] = args.clip
    return clean


def trim(result: dict) -> dict:
    """The parts of a run worth keeping in the results file."""
    diagnostics = {k: v for k, v in result["diagnostics"].items() if k != "histogram"}
    return {
        "target": result["target"], "model_kind": result["model_kind"], "observed": result["observed"],
        "estimates": result["estimates"], "diagnostics": diagnostics,
        "shrinkage_lambda": result["shrinkage_lambda"], "contract": result["contract"],
        "verdict": result["verdict"], "elapsed_ms": result["elapsed_ms"],
    }


def evaluate_campaign(args, campaign: str, logs: dict, prior_path) -> dict:
    n_items = OPEN_BANDIT_ITEMS[campaign]
    out = {}
    print(f"[{campaign}] bts -> random", file=sys.stderr)
    out["bts_to_random"] = trim(run_real_log(settings(args, target_policy="uniform", n_items=n_items),
                                             logs["bts"], logs["random"]))
    print(f"[{campaign}] random -> bts (bts's item mix over the logging week)", file=sys.stderr)
    out["random_to_bts"] = trim(run_real_log(settings(args, target_policy="reference", n_items=n_items),
                                             logs["random"], logs["bts"]))
    if prior_path is not None:
        print(f"[{campaign}] random -> bts (obp's replication: sampler frozen at its starting prior)", file=sys.stderr)
        alpha, beta = read_bts_prior(prior_path, campaign)
        table = bts_action_dist(alpha, beta, n_sim=args.bts_simulations,
                                rng=np.random.default_rng([args.seed, 9201]))
        out["random_to_bts_prior"] = trim(run_real_log(
            settings(args, target_policy="uniform", n_items=n_items), logs["random"], logs["bts"],
            target_item_probs=table,
            target_label="bts frozen at the Beta parameters it started the logging period with (as obp replicates it)"))
    return out


# ------------------------------------------------------------------------------ reporting
def pct(value, digits=1) -> str:
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def rate(value) -> str:
    return "n/a" if value is None else f"{100 * value:.4f}%"


def direction_table(title: str, run: dict, level: float, frozen_prior: bool = False) -> str:
    observed, d = run["observed"], run["diagnostics"]
    flag = d["flag"]
    # The frozen-prior sampler was never deployed. What it is compared with is the click rate of the bts
    # policy that was, whose item mix moved away from the prior's as it learned.
    compared = ("Compared with the observed click rate of the bts policy that was deployed (the frozen-prior sampler "
                "has no log of its own, and the deployed policy's item mix differs from it)"
                if frozen_prior else "Observed click rate of that policy in its own log")
    capped = (f"{pct(d['clipped_share'], 2)} of weights above the cap of {d['clip']:,.0f}" if d["clip"] is not None
              else "weights not capped")
    lines = [
        f"**{title}**",
        "",
        f"Policy evaluated: {run['target']['label']}. "
        f"Logged rounds: {d['n']:,}. {compared}: "
        f"**{rate(observed['value'])}** ({level:.0%} interval {rate(observed['low'])} to {rate(observed['high'])}, "
        f"{observed['n']:,} rounds).",
        "",
        f"Overlap: effective sample size {d['ess']:,.0f} ({pct(d['ess_ratio'])} of rounds), largest weight "
        f"{d['max_weight']:,.1f}, {capped}, mean weight "
        f"{d['mean_weight']:.3f}. Flag: **{flag['label']}**.",
        "",
        f"| Estimator | Estimate | {level:.0%} bootstrap interval | Error vs observed | Relative error | "
        f"{level:.0%} interval of (estimate − observed) | Consistent |",
        "|---|---|---|---|---|---|---|",
    ]
    by_key = {e["key"]: e for e in run["estimates"]}
    for key in SHOWN + CONTEXT_ROWS:
        e = by_key[key]
        name = e["label"] if key in SHOWN else f"_{e['label']} (for context)_"
        points = 100 * e["error"]
        lines.append(
            f"| {name} | {rate(e['value'])} | {rate(e['low'])} to {rate(e['high'])} | "
            f"{points:+.4f} pt | {pct(e['relative_error'])} | "
            f"{100 * e['gap_low']:+.4f} to {100 * e['gap_high']:+.4f} pt | {'yes' if e['consistent'] else 'no'} |")
    return "\n".join(lines)


def report(results: dict) -> str:
    level = results["settings"]["ci_level"]
    data = results["dataset"]
    lines = [
        "# Open Bandit Dataset: cross-policy check",
        "",
        f"Data: {data['description']}. Seed {results['settings']['seed']}, "
        f"{results['settings']['n_bootstrap']:,} bootstrap resamples, IPW and DR weights "
        + ("not capped" if results['settings']['clip'] is None else
           f"capped at {results['settings']['clip']:g}" if results['settings']['clip'] else
           "capped at the square root of the number of logged rounds")
        + f", {results['settings']['n_folds']}-fold cross-fitted additive logistic reward model.",
        "",
        "The direct method is shown for context. Its interval is the sampling noise of the model's average only: "
        "it is not a confidence interval for the policy's value.",
        "",
        "| Log | Rounds | Clicks | Click rate |",
        "|---|---|---|---|",
    ]
    for name, f in data["files"].items():
        lines.append(f"| {name} | {f['rows']:,} | {f['clicks']:,} | {rate(f['click_rate'])} |")
    titles = {
        "bts_to_random": "bts → random: log from bts, estimate the random policy",
        "random_to_bts": "random → bts: log from random, estimate bts (its item mix over the logging week)",
        "random_to_bts_prior": "random → bts, obp's replication: bts frozen at its starting prior",
    }
    for campaign, runs in results["campaigns"].items():
        lines += ["", f"## Campaign: {campaign.capitalize()}", ""]
        for key, title in titles.items():
            if key in runs:
                lines += [direction_table(title, runs[key], level, frozen_prior=key.endswith("_prior")), ""]
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Cross-policy check on the real Open Bandit Dataset.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--data-dir", type=Path, help="folder holding bts/ and random/ (the unzipped dataset)")
    where.add_argument("--download-sample", type=Path, metavar="DIR",
                       help="fetch the official 10,000-round sample into DIR and run on it")
    parser.add_argument("--campaigns", nargs="+", default=list(OPEN_BANDIT_CAMPAIGNS), choices=OPEN_BANDIT_CAMPAIGNS)
    parser.add_argument("--bts-prior", type=Path, help="obp's prior_bts.yaml, to also evaluate bts as obp replicates it")
    parser.add_argument("--bts-simulations", type=int, default=200_000, help="Monte Carlo draws for that policy")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--clip", type=parse_clip, default=0.0,
                        help='cap on IPW and DR weights: 0 (default) uses the square root of the number of logged rounds, '
                             '"none" applies no cap (obp\'s default), any other value of at least 1 is used as given')
    parser.add_argument("--n-folds", type=int, default=3)
    parser.add_argument("--ci-level", type=float, default=0.95, choices=(0.90, 0.95, 0.99))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-rows", type=int,
                        help="keep a uniform random sample of this many rounds per log (at least 100). Both logs are "
                             "sampled, so the observed click rate is then the sample's, not the full log's")
    parser.add_argument("--out", type=Path, help="write the full results as JSON")
    parser.add_argument("--markdown", type=Path, help="write the report as Markdown (it is also printed)")
    args = parser.parse_args(argv)

    data_dir = args.data_dir
    prior_path = args.bts_prior
    if args.download_sample is not None:
        data_dir = args.download_sample
        download_sample(data_dir)
        if prior_path is None and (data_dir / "prior_bts.yaml").exists():
            prior_path = data_dir / "prior_bts.yaml"
    campaigns = [c for c in OPEN_BANDIT_CAMPAIGNS if c in args.campaigns]     # All first, as in the plan

    # Everything that can be wrong with the request is said now, not after the first twelve million rounds.
    problems = []
    if prior_path is not None and not Path(prior_path).is_file():
        problems.append(f"--bts-prior: no file at {prior_path}. It is optional: leave it out, or fetch it with "
                        "--download-sample, or point at obp's obp/policy/conf/prior_bts.yaml.")
    for campaign in campaigns:
        for policy in OPEN_BANDIT_POLICIES:
            if not open_bandit_file(data_dir, policy, campaign).is_file():
                problems.append(f"no file at {open_bandit_file(data_dir, policy, campaign)} (campaign {campaign!r}; "
                                "use --campaigns to run only the ones you have)")
    _, errors = params.validate("real_log", {**params.defaults("real_log"), "clip": 0, "n_folds": args.n_folds,
                                             "n_bootstrap": args.n_bootstrap, "ci_level": f"{args.ci_level:.2f}"})
    problems += [f"invalid setting: {message}" for message in errors.values()]
    if args.max_rows is not None and args.max_rows < 100:
        problems.append("--max-rows must be at least 100")
    if problems:
        parser.error("\n  ".join(["cannot start:"] + problems))

    def save(complete: bool) -> None:
        """Write what is finished so far, so that a late failure does not cost the campaigns already done."""
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps({**results, "complete": complete}, indent=1), encoding="utf-8")

    import pandas
    import sklearn
    results = {
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                     "pandas": pandas.__version__},
        "dataset": {"root": str(data_dir), "files": {}},
        "settings": {"seed": args.seed, "clip": args.clip, "n_folds": args.n_folds, "n_bootstrap": args.n_bootstrap,
                     "ci_level": args.ci_level, "max_rows": args.max_rows,
                     "bts_prior": str(prior_path) if prior_path else None},
        "campaigns": {},
    }
    started = time.perf_counter()
    largest = 0
    for campaign in campaigns:
        logs = {}
        for policy in OPEN_BANDIT_POLICIES:
            path = open_bandit_file(data_dir, policy, campaign)
            print(f"[{campaign}] reading {path}", file=sys.stderr)
            log = load_open_bandit(data_dir, policy, campaign, max_rows=args.max_rows, seed=args.seed)
            logs[policy] = log
            largest = max(largest, log.rows_read)
            # How many (item, position) pairs were logged, and in how many the recorded propensity changes.
            pair = log.action_code * (len(log.position_labels) or 1) + (log.position_code if log.position_code is not None else 0)
            order = np.argsort(pair, kind="stable")
            starts = np.r_[0, np.nonzero(np.diff(pair[order]))[0] + 1]
            low = np.minimum.reduceat(log.pscore[order], starts)
            high = np.maximum.reduceat(log.pscore[order], starts)
            results["dataset"]["files"][f"{policy}/{campaign}"] = {
                "sha256": file_sha256(path),
                "rows": int(log.n), "rows_in_file": int(log.rows_read), "clicks": int(log.reward.sum()),
                "click_rate": float(log.reward.mean()), "items": len(log.action_labels),
                "pscore_min": float(log.pscore.min()), "pscore_max": float(log.pscore.max()),
                "item_position_pairs": int(len(starts)),
                "pairs_with_varying_propensity": int(np.sum(high > low * (1 + 1e-9))),
            }
        results["campaigns"][campaign] = evaluate_campaign(args, campaign, logs, prior_path)
        del logs
        save(complete=False)
    official = all(f["sha256"] is not None and f["sha256"] == OFFICIAL_SAMPLE_SHA256.get(name)
                   for name, f in results["dataset"]["files"].items())
    results["dataset"]["official_sample"] = official
    if official:
        kind = (f"the official small sample of ZOZO's Open Bandit Dataset ({SAMPLE_ROWS:,} real rounds per "
                "policy and campaign, as shipped with obp; recognised by checksum)")
    else:
        # Nothing here can vouch for where other files came from: say what was read, not what it is.
        kind = (f"files in the Open Bandit Dataset layout, {largest:,} rounds in the largest log (their source "
                "is not verified)")
    if args.max_rows:
        kind += f", each log subsampled to at most {args.max_rows:,} rounds"
    results["dataset"]["description"] = kind
    results["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    results["peak_memory_gb"] = peak_memory_gb()
    print(f"done in {results['elapsed_seconds']:.0f} s" +
          (f", peak memory {results['peak_memory_gb']:.1f} GB" if results["peak_memory_gb"] else ""), file=sys.stderr)

    results["complete"] = True
    text = report(results)
    print(text)
    save(complete=True)
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
