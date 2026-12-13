"""Can this repository's own simulator give the pilot quoted in the abstract, at another setting?

The abstract's pilot: 20 seeds of 5,000 logged rounds, true value of the new policy 0.710, naive
average off by 0.126, doubly robust off by 0.010. The lab's default scenario gives 0.701, 0.104 and
0.008 on seeds 2026 to 2045. scripts/pilot_consistency_obp.py asks whether obp's generator gives the
pilot's numbers (it does not, in 252 configurations). This script asks the other question the
request raised: is it the configuration, or the seeds, of this simulator?

    python scripts/pilot_consistency_lab.py --out results/pilot_consistency_lab.json

Two steps, both with the weight cap the earlier numbers used (20):

1. The naive error as a function of the drift setting, averaged over 200 seeds. In this simulator
   that number is set by the drift, so this finds the drift at which it is 0.126.
2. At that drift, the true value and the doubly robust error over 100 blocks of 20 seeds: how far
   those two move with the draw of seeds, and the block closest to the pilot.

This is a search, so the closest block is an existence proof and not the pilot's own configuration:
it shows that the pilot's three numbers are within what this simulator produces at a drift of
about 0.76 instead of 0.6. See "Pilot consistency" in RESULTS.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from causalguard.engine import params  # noqa: E402
from causalguard.engine.simulation import simulate  # noqa: E402

PILOT = np.array([0.710, 0.126, 0.010])
DRIFTS = (0.60, 0.70, 0.74, 0.76, 0.78, 0.80)
GRID_SEEDS = range(70_000, 70_200)             # used for nothing else
BLOCK_SEEDS = range(0, 2_000)                  # 100 blocks of 20


def one(job):
    """True value, naive error and doubly robust error of the lab's default scenario at one drift and seed."""
    drift, seed = job
    cfg, errors = params.validate("simulation", {**params.defaults("simulation"), "drift": drift, "clip": 20,
                                                 "n_bootstrap": 100})
    assert not errors, errors
    r = simulate(cfg, seed=seed)[0]
    rows = {e["key"]: e for e in r["estimates"]}
    truth = r["truth"]["target"]
    return truth, abs(rows["naive"]["value"] - truth), abs(rows["dr"]["value"] - truth)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="also write the numbers as JSON (RESULTS.md quotes that file)")
    args = parser.parse_args(argv)
    workers = max(1, min(4, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        print(f"pilot: true value {PILOT[0]:.3f}, naive off by {PILOT[1]:.3f}, doubly robust off by {PILOT[2]:.3f}")
        print(f"\n1. by drift, {len(GRID_SEEDS)} seeds each (weights capped at 20):")
        by_drift = {}
        for drift in DRIFTS:
            rows = np.array(list(pool.map(one, [(drift, s) for s in GRID_SEEDS], chunksize=10)))
            by_drift[drift] = rows.mean(axis=0)
            print(f"   drift {drift:.2f}: true value {by_drift[drift][0]:.3f}, naive off by {by_drift[drift][1]:.3f}, "
                  f"doubly robust off by {by_drift[drift][2]:.3f}")
        best = min(by_drift, key=lambda d: abs(by_drift[d][1] - PILOT[1]))
        print(f"   the naive error is closest to the pilot's at a drift of {best:.2f}")

        rows = np.array(list(pool.map(one, [(best, s) for s in BLOCK_SEEDS], chunksize=20)))
    blocks = rows.reshape(-1, 20, 3).mean(axis=1)
    print(f"\n2. at drift {best:.2f}, {len(blocks)} blocks of 20 seeds (seeds {BLOCK_SEEDS[0]} to {BLOCK_SEEDS[-1]}):")
    for name, col in (("true value", 0), ("naive off by", 1), ("doubly robust off by", 2)):
        print(f"   {name}: {blocks[:, col].min():.3f} to {blocks[:, col].max():.3f} across blocks "
              f"(pilot {PILOT[col]:.3f}, lab default {('0.701', '0.104', '0.008')[col]})")
    gap = np.abs(blocks - PILOT).sum(axis=1)
    order = np.argsort(gap)
    print("   closest blocks to the pilot:")
    for i in order[:5]:
        print(f"      seeds {20 * i} to {20 * i + 19}: {blocks[i][0]:.3f} / {blocks[i][1]:.3f} / {blocks[i][2]:.3f}")
    rounded = np.round(blocks, 3)
    exact = int(np.sum(np.all(np.abs(rounded - PILOT) < 5e-4, axis=1)))
    near = int(np.sum(np.all(np.abs(blocks - PILOT) <= np.array([0.005, 0.003, 0.002]), axis=1)))
    print(f"   blocks that give the pilot's three numbers to three decimals: {exact} of {len(blocks)}")
    print(f"   blocks within 0.005 / 0.003 / 0.002 of them: {near} of {len(blocks)}")
    if args.out is not None:
        names = ("true_value", "naive_off_by", "dr_off_by")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "pilot": dict(zip(names, PILOT.tolist())), "weight_cap": 20, "rounds": 5000,
            "by_drift": {"seeds": {"first": GRID_SEEDS[0], "count": len(GRID_SEEDS)},
                         "rows": [{"drift": d, **dict(zip(names, map(float, by_drift[d])))} for d in DRIFTS]},
            "closest_drift": best,
            "blocks_at_closest_drift": {
                "seeds": {"first": BLOCK_SEEDS[0], "count": len(BLOCK_SEEDS)}, "block_size": 20, "count": int(len(blocks)),
                "range": {name: [float(blocks[:, i].min()), float(blocks[:, i].max())] for i, name in enumerate(names)},
                "closest": [{"first_seed": int(20 * i), "last_seed": int(20 * i + 19), **dict(zip(names, map(float, blocks[i])))}
                            for i in order[:5]],
                "match_to_three_decimals": exact, "within_tolerance": near, "tolerance": [0.005, 0.003, 0.002]},
        }, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
