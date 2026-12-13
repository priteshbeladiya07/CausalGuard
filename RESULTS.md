# CausalGuard: validation results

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
| 50000 to 50099 | The flag's reporting set. Scored once, with the flag as shipped. |

What was not decided blind: which conditions to calibrate the flag over, and which score it reads. Both were settled after
looking at reporting seeds and at the Open Bandit sample, and section 3 gives the order in which that happened. The threshold
values themselves always came from calibration seeds.

"Old settings" means weights capped at 20 and 300 bootstrap resamples, as before. Intervals after a rate are exact
(Clopper-Pearson) 95% intervals; intervals after an average come from resampling whole seeds. A feedback-loop "evaluation" is one
refit round of one seed: 200 seeds give 1,000. Exact intervals treat evaluations as independent; for DR's coverage the
design effect within seeds is 0.87, so that is fair there.

## Summary

| Test | Old | New |
|---|---|---|
| Open Bandit test | Synthetic files in the Open Bandit layout only | Run on ZOZO's full dataset, 26,892,285 real rounds: All, Men and Women, both directions. Error against the observed click rate: logged average 24% to 43% (agrees within noise in 0 of 6 runs); IPW 0.6% to 8.3% (5 of 6); SNIPW 0.8% to 8.0% (5 of 6); DR 0.8% to 6.8% (6 of 6); DR with shrinkage 0.1% to 11.6% (3 of 6). Bootstrap intervals about ±5% of the click rate; every estimate and interval is in section 1. Also run on the official 10,000-round sample, which is too small to tell anything apart |
| Name of the synthetic-file test | "Open Bandit test" | "Format/plumbing test" in the UI, API, docs, sample files and tests |
| Estimators against obp | Never compared | The same numbers at a given shrinkage level: largest difference 1.7e-18 over 45 comparisons on the real files (obp 0.5.5). The level is chosen by the same rule (SLOPE) with a wider band than obp's default; the two pick the same level in 9 of 9 cases on these files |
| Pilot consistency (0.701 / 0.104 / 0.008 against the abstract's 0.710 / 0.126 / 0.010) | Unexplained | Cause: the drift setting, plus the draw of seeds. This simulator's naive error is 0.127 at a drift of 0.76 (the lab's default is 0.6), and 20 of 100 blocks of 20 seeds there land within 0.005 / 0.003 / 0.002 of the pilot's three numbers (closest 0.710 / 0.125 / 0.009). Not library versions. obp's generator does not give them in 252 configurations (section 2) |
| Naive against DR, one change with drift: true value | 0.701 (20 seeds) | 0.702 (200 seeds) |
| Naive off by | 0.104 | 0.105 (0.103 to 0.106) |
| DR off by | 0.008 | 0.009 (0.008 to 0.010); closer than naive in 200 of 200 seeds. To four places 0.0093, against 0.0086 with the old settings on the same seeds |
| Feedback loop: DR mean relative error | 1.6% (20 seeds) | 1.67% (1.58 to 1.76) (200 seeds). Same seeds, old settings: 1.40% |
| Feedback loop: SNIPW mean relative error | 2.5% | 2.15% (2.04 to 2.27) |
| Feedback loop: IPW misses by more than 5% | 56% (46 to 66) | 25.2% (22.5 to 28.0). Same seeds, old settings: 59.6% |
| DR 95% interval coverage | 86% (78 to 92), 100 evaluations | 93.2% (91.5 to 94.7), 1,000 evaluations. Same seeds, old settings: 90.1% (88.1 to 91.9) |
| DR mean interval width | 0.044 | 0.060 (old settings on the same seeds: 0.043) |
| Naive 95% interval coverage | 1% (0 to 5) | 2.1% (1.3 to 3.2) |
| Spearman, DR | 0.999 | 0.9953 (0.9938 to 0.9966) |
| True best policy picked, DR | 100% (96 to 100) | 98.2% (97.2 to 98.9) |
| Baselines in the benchmark | Not reported with intervals | Direct method 1.38% (1.28 to 1.49), DR with shrinkage 1.36% (1.27 to 1.46) relative error; their own intervals cover 35% and 72% |
| DR error growth, round 1 to round 5 (RMSE) | 0.0093 to 0.0224 | 0.0119 to 0.0193, a factor of 1.62 (1.42 to 1.87) |
| Bootstrap by refit round (one DR estimate pooled over five rounds): coverage, width | Not tested | Before (cap 20): standard 88.5%, 0.0195; rows inside each round 87.5%, 0.0195; whole rounds 99.0%, 0.0632. After (cap √n): standard 95.5%, 0.0276; rows inside each round 96.0%, 0.0277; whole rounds 99.5%, 0.0671. The block bootstrap changes nothing; the cluster bootstrap over-covers at about three times the width |
| Flag: how its thresholds were chosen | By eye | Highest F1 on calibration seeds 20000 to 20099, in eight conditions. Scored once on seeds 50000 to 50099, which nothing else used. The flag's form was revised three times on the way, each time after looking at a scoring run (section 3) |
| Flag: share of evaluations flagged | 89% | 40% at 5,000 rounds, the setting of the earlier numbers (untouched seeds, 500 evaluations). From 0% to 96% across ten conditions |
| Flag: precision (failed, among flagged) | 64% ("64% bad among flagged") | 43% at 5,000 rounds, where 29% fail at all |
| Flag: recall (flagged, among failed) | 100% | 59% at 5,000 rounds |
| Flag: failed among unflagged | 0% (0 of 11). The old flag on 200 seeds: 10% (12 of 124) | 20% (59 of 301) at 5,000 rounds; in 52 of those 59 only IPW failed |
| Flag levels: SNIPW or DR fails at reliable / caution / unreliable | 0% / 7% / 41% (100 evaluations) | At 5,000 rounds, like for like: 2% (7 of 301) / 16% (31 of 193) / 17% (1 of 6). Over ten conditions: 6% / 23% / 53% (5,000 evaluations, untouched seeds) |
| Flag: ESS and clipped-weight share, separately and combined | Not evaluated | Out of sample, for "IPW, SNIPW or DR fails" (F1 over ten conditions): predicted relative standard error of IPW 0.713, predicted relative standard error 0.695, effective rounds 0.694, clipped share 0.650, clipped rounds 0.635, effective rounds as a share of the log 0.618. Adding a clipped-weight threshold to the chosen score changes F1 by less than 0.001 |
| Γ: where it triggers with no confounder | Not tested (one confounded dataset: Γ = 1.11 against a planted 3.6) | Median 1.15 on 200 unconfounded datasets; at Γ ≤ 1.5 in 100%, at Γ ≤ 1.25 in 87%. Far above 10%, so it is relabelled a conservative bound |
| Γ: triggered against planted (the largest in the log) | 1.11 against up to 3.6 | weak: 1.15 against 1.8; moderate: 1.14 against 3.6; strong: 1.10 against 16.0 |
| Misspecification and weak overlap | Not tested | With one half wrong DR holds: coverage 98% under 50% random propensity noise, 94% to 95% under three wrong reward models. It stops being reliable under weak overlap (coverage 83%, 23% miss by more than 5%) and with both halves wrong: at 50% noise from 90% down to 29% depending on how wrong the model is, and 78% to 81% under a systematic propensity error. The flag catches weak overlap and large random noise, nothing else |

## 1. Real Open Bandit run

**What was run.** ZOZO's full Open Bandit Dataset: 26,892,285 real rounds in six logs (two policies, three campaigns),
2,321 to 61,208 clicks per log. All first, then Men and Women, both directions. The files were downloaded from
`research.zozo.com`; where they came from and their checksums are recorded in `results/one_off_checks.md`, because the script
itself only vouches for the small sample.

**bts → random (log from bts, estimate the random policy, compare with random's observed click rate)**

| Campaign | Observed click rate | Effective rounds | Flag | IPW | SNIPW | Doubly robust | DR with shrinkage |
|---|---|---|---|---|---|---|---|
| All | 0.347% (0.337 to 0.357); 4,768 clicks | 19,910 of 12,357,200 | Unreliable | 0.343% (0.328 to 0.360); error -0.004 pt (1.0%) | 0.330% (0.315 to 0.346); error -0.017 pt (5.0%) | 0.341% (0.325 to 0.358); error -0.006 pt (1.6%) | 0.326% (0.310 to 0.343); error -0.021 pt (6.0%) |
| Men | 0.512% (0.492 to 0.534); 2,321 clicks | 1,513 of 4,077,727 | Unreliable | 0.525% (0.502 to 0.550); error +0.013 pt (2.5%) | 0.477% (0.443 to 0.510); error -0.036 pt (7.0%) | 0.529% (0.505 to 0.554); error +0.017 pt (3.3%) | 0.453% (0.403 to 0.499); error -0.059 pt (11.6%) |
| Women | 0.482% (0.467 to 0.496); 4,163 clicks | 6,009 of 7,765,497 | Unreliable | 0.460% (0.444 to 0.478); error -0.021 pt (4.4%) | 0.443% (0.424 to 0.463); error -0.039 pt (8.0%) | 0.470% (0.453 to 0.488); error -0.012 pt (2.4%) | 0.436% (0.414 to 0.460); error -0.046 pt (9.5%) |

**random → bts (log from random, estimate bts, compare with bts's observed click rate)**

| Campaign | Observed click rate | Effective rounds | Flag | IPW | SNIPW | Doubly robust | DR with shrinkage |
|---|---|---|---|---|---|---|---|
| All | 0.495% (0.491 to 0.499); 61,208 clicks | 367,933 of 1,374,327 | Reliable | 0.504% (0.482 to 0.528); error +0.008 pt (1.7%) | 0.503% (0.481 to 0.528); error +0.008 pt (1.6%) | 0.503% (0.481 to 0.528); error +0.008 pt (1.6%) | 0.496% (0.480 to 0.514); error +0.000 pt (0.1%) |
| Men | 0.674% (0.666 to 0.682); 27,495 clicks | 126,479 of 452,949 | Reliable | 0.618% (0.576 to 0.665); error -0.056 pt (8.3%) | 0.628% (0.586 to 0.675); error -0.047 pt (6.9%) | 0.629% (0.588 to 0.675); error -0.046 pt (6.8%) | 0.624% (0.593 to 0.659); error -0.050 pt (7.4%) |
| Women | 0.638% (0.632 to 0.644); 49,539 clicks | 303,457 of 864,585 | Reliable | 0.642% (0.614 to 0.672); error +0.004 pt (0.6%) | 0.643% (0.615 to 0.674); error +0.005 pt (0.8%) | 0.643% (0.614 to 0.673); error +0.005 pt (0.8%) | 0.639% (0.615 to 0.665); error +0.001 pt (0.2%) |

Each estimate is shown with its 95% bootstrap interval, then its error against the observed click rate in percentage points and
as a share of that rate. The observed click rate is a plain count, so its interval is the exact one. Settings: 1,000
resamples, IPW and DR weights capped at the square root of the number of rounds, 3-fold cross-fitted additive logistic reward
model, seed 2026. The run took 710 seconds and 5.0 GB of memory on 4 cores. Full tables, with obp's own replication
of bts, are in `results/open_bandit_full.md`.

**Relative error of every estimator in every run** (✗ marks an estimate whose gap to the observed click rate is outside
sampling noise):

| Campaign, direction | Flag | Logged average | Direct method | IPW | SNIPW | Doubly robust | DR with shrinkage |
|---|---|---|---|---|---|---|---|
| All, bts → random | Unreliable | 42.8% ✗ | 26.1% ✗ | 1.0% | 5.0% | 1.6% | 6.0% |
| All, random → bts | Reliable | 30.0% ✗ | 7.1% ✗ | 1.7% | 1.6% | 1.6% | 0.1% |
| Men, bts → random | Unreliable | 31.6% ✗ | 19.0% ✗ | 2.5% | 7.0% | 3.3% | 11.6% ✗ |
| Men, random → bts | Reliable | 24.0% ✗ | 11.6% ✗ | 8.3% ✗ | 6.9% | 6.8% | 7.4% ✗ |
| Women, bts → random | Unreliable | 32.5% ✗ | 27.9% ✗ | 4.4% | 8.0% ✗ | 2.4% | 9.5% ✗ |
| Women, random → bts | Reliable | 24.5% ✗ | 4.9% ✗ | 0.6% | 0.8% | 0.8% | 0.2% |

**How to read it.**

- **The logged average is off by 24% to 43% in every run, and the direct method by 5% to 28%.** Neither agrees with the observed
  click rate once (0 and 0 of 6). This is the gap the abstract is about, on real traffic.
- **Doubly robust is off by 0.8% to 6.8% and agrees within sampling noise in 6 of 6 runs.** IPW: 0.6% to 8.3%, 5 of 6.
  SNIPW: 0.8% to 8.0%, 5 of 6. DR with shrinkage: 0.1% to 11.6%, 3 of 6. In all, 19 of 24 estimates
  agree; the intervals are about ±5% of the click rate, so unlike the small sample this can fail, and does.
- **The yardstick has noise of its own.** The observed click rate is known to about ±4% for random (the smaller log) and
  ±1% for bts, so from bts's logs an error smaller than that cannot be told from zero.
- **From random's logs "bts" is its average item mix over the week,** estimated from how often bts showed each item at each
  position, because bts kept learning while it logged (every item-position pair carries more than one recorded propensity).
  That target is built from the same bts log whose click rate it is compared with. obp's replication of bts (the sampler frozen at its starting prior) is the alternative target: there DR is off by 0.4% to 9.0% and agrees in 2 of 3 campaigns (`results/open_bandit_full.md`).
- **The flag, on the only real runs it was not shaped on** (the full files were first read after its code and thresholds
  were fixed). It read reliable on 3 runs (All, random → bts; Men, random → bts; Women, random → bts). There IPW and DR were off by 0.6% to 8.3% and SNIPW by 0.8% to 6.9%; at least one of the three missed by more than 5% in 1 (Men, random → bts). It read unreliable on 3 runs (All, bts → random; Men, bts → random; Women, bts → random). There IPW and DR were off by 1.0% to 4.4% and SNIPW by 5.0% to 8.0%; at least one of the three missed by more than 5% in 2 (Men, bts → random; Women, bts → random). In Men, random → bts all three were off by 6.8% to 8.3% under a green flag, in the same direction. The flag sees variance only. Whether that miss is a bias (the average item mix is not exactly what bts did) or an unlucky draw cannot be settled from one run. Six runs are an anecdote, not a test.
- **The weight cap mattered on real data.** From bts's logs the tuning rule chose no shrinkage in 3 of 3 runs, so DR with shrinkage is there DR without the cap: off by 6.0% to 11.6%, against 1.6% to 3.3% for DR with the cap. The cap (√n, 2,019 to 3,515 on these logs, where single rounds carry weights up to 29,412) was chosen in the simulator before these files were read.

### The official 10,000-round sample

This was run first, while `research.zozo.com` could not be reached from where this was built. It stays as the small check that `--download-sample` reproduces in seconds, and it is what the comparison with obp uses. The sample is the one ZOZO publishes in the obp repository and ships inside the obp package (byte-identical in both places): real ZOZO rounds, small.

**bts → random (log from bts, estimate the random policy, compare with random's observed click rate)**

| Campaign | Observed click rate | Effective rounds | Flag | IPW | SNIPW | Doubly robust | DR with shrinkage |
|---|---|---|---|---|---|---|---|
| All | 0.380% (0.269 to 0.521); 38 clicks | 340 of 10,000 | Unreliable | 0.236% (0.102 to 0.443); error -0.144 pt (37.9%) | 0.233% (0.100 to 0.452); error -0.147 pt (38.6%) | 0.259% (0.117 to 0.476); error -0.121 pt (31.8%) | 0.375% (0.271 to 0.518); error -0.005 pt (1.4%) |
| Men | 0.460% (0.337 to 0.613); 46 clicks | 656 of 10,000 | Unreliable | 0.301% (0.158 to 0.461); error -0.159 pt (34.6%) | 0.319% (0.170 to 0.493); error -0.141 pt (30.7%) | 0.327% (0.181 to 0.493); error -0.133 pt (28.9%) | 0.466% (0.339 to 0.605); error +0.006 pt (1.3%) |
| Women | 0.460% (0.337 to 0.613); 46 clicks | 2 of 10,000 | Unreliable | 0.744% (0.167 to 1.596); error +0.284 pt (61.7%) | 0.237% (0.042 to 1.457); error -0.223 pt (48.4%) | 0.774% (0.199 to 1.617); error +0.314 pt (68.2%) | 0.456% (0.311 to 0.634); error -0.004 pt (0.9%) |

**random → bts (log from random, estimate bts, compare with bts's observed click rate)**

| Campaign | Observed click rate | Effective rounds | Flag | IPW | SNIPW | Doubly robust | DR with shrinkage |
|---|---|---|---|---|---|---|---|
| All | 0.420% (0.303 to 0.567); 42 clicks | 2,639 of 10,000 | Unreliable | 0.504% (0.281 to 0.805); error +0.084 pt (19.9%) | 0.525% (0.294 to 0.832); error +0.105 pt (25.1%) | 0.520% (0.295 to 0.819); error +0.100 pt (23.8%) | 0.516% (0.327 to 0.768); error +0.096 pt (22.8%) |
| Men | 0.690% (0.537 to 0.872); 69 clicks | 2,869 of 10,000 | Unreliable | 0.566% (0.304 to 0.870); error -0.124 pt (18.0%) | 0.574% (0.309 to 0.884); error -0.116 pt (16.8%) | 0.579% (0.317 to 0.887); error -0.111 pt (16.2%) | 0.580% (0.360 to 0.839); error -0.110 pt (16.0%) |
| Women | 0.460% (0.337 to 0.613); 46 clicks | 3,492 of 10,000 | Unreliable | 0.581% (0.365 to 0.828); error +0.121 pt (26.2%) | 0.583% (0.369 to 0.828); error +0.123 pt (26.8%) | 0.580% (0.362 to 0.829); error +0.120 pt (26.1%) | 0.585% (0.390 to 0.815); error +0.125 pt (27.1%) |

Each estimate is shown with its 95% bootstrap interval, then its error against the observed click rate in percentage points and
as a share of that rate. The observed click rate is a plain count, so its interval is the exact one. Settings:
1,000 resamples, IPW and DR weights capped at the square root of the number of rounds (100), 3-fold cross-fitted
additive logistic reward model, seed 2026; run on Python 3.13.18 with scikit-learn 1.9.1. Full tables, with the logged average,
the direct method and obp's own replication of bts, are in `results/open_bandit_sample.md`.

**How to read the sample.**

- 24 of 24 estimates agree with the other policy's observed click rate within sampling noise. That is weak evidence:
  each log holds 38 to 69 clicks, the intervals are about ±46% of the click rate,
  and the logged average, which estimates nothing, also "agrees" in 4 of 6 runs. This sample shows that
  the pipeline runs on ZOZO's files and matches obp. It cannot show that the estimates are accurate.
- The flag reads unreliable on 6 of 6 runs, with a predicted standard error for SNIPW and DR of 25% to 83% of the
  value, and of 10 times the value for Women, bts → random. The effective rounds and the predicted errors describe
  the weights before the cap, which is what SNIPW uses: in that run one round would carry a weight of 21,739. The
  estimators' own intervals are narrower than that prediction, and not because they are safer. In these runs the rounds with
  the heaviest weights happen to hold no click, so resampling them barely moves IPW (the cap changes neither IPW nor its
  interval here); and DR's weights are capped at 100, which obp's default would not do (below).
  **The flag's reading here is by construction, not a test of the flag.** These runs were looked at before the flag took
  its present form. The flag as uploaded read reliable on 3 of them (2,639 to 3,492 effective rounds,
  estimates off by 16% to 27%), and the flag's score was changed because of that (section 3).
- "DR with shrinkage" looks best from bts because it shrinks towards the reward model, which here is close to
  the logged average, and the two policies happen to have similar click rates in this sample. It is not evidence of accuracy.
- bts's recorded propensities are not constant: in the All sample 232 of 239 item-position pairs carry more than one value, from 0.000045 to 0.95,
  because the sampler kept learning during the logging week. From random's logs,
  "bts" is therefore evaluated as its average item mix over the week, estimated from how often it showed each item at each
  position. That target is built from the same bts log whose click rate it is compared with; obp's own replication of bts (the
  sampler frozen at its starting prior) is the alternative, and `results/open_bandit_sample.md` shows both.
- The estimates that use the reward model (direct method, DR, DR with shrinkage) move in the third significant digit between
  scikit-learn versions on these files; IPW and SNIPW do not. `results/obp_crosscheck.md` was produced on the obp stack
  (Python 3.9, scikit-learn 1.0.2), so its CausalGuard column differs from the table above in those digits.

**The same estimators as obp.** Largest difference 1.7e-18 over 45 comparisons on the real files (obp 0.5.5): handed identical rewards, actions, propensities, policy,
reward-model predictions and shrinkage level, CausalGuard's NumPy estimators and obp's return the same numbers
(`results/obp_crosscheck.md`). Three differences are deliberate and visible there. **IPW and DR are capped**: both sides of that
comparison use CausalGuard's cap (the square root of the number of rounds), while obp's own default is no cap. With obp at its default, IPW is unchanged on these files and DR differs wherever a weight exceeds the cap: All, bts → random: 0.259% capped against 0.250% uncapped; Men, bts → random: 0.327% capped against 0.317% uncapped; Women, bts → random: 0.773% capped against 0.489% uncapped. `--clip none` runs CausalGuard uncapped as well. For SNIPW
obp bootstraps with the weight total
held fixed; CausalGuard recomputes the ratio in every resample, which gives a wider and more honest interval when one round
dominates. And DR with shrinkage chooses its level by the same rule as obp (SLOPE) with a wider confidence band than obp's
default, so it shrinks more readily: on these files the two pick the same level in 9 of 9 cases, and with obp's band CausalGuard picks obp's level in 9 of 9.

**To run the full dataset yourself** (the command behind the tables above, which also had `--bts-prior`):

```bash
# download https://research.zozo.com/data.html and unzip it, giving open_bandit_dataset/{bts,random}/{all,men,women}/
python scripts/run_open_bandit.py --data-dir /path/to/open_bandit_dataset \
    --out results/open_bandit_full.json --markdown results/open_bandit_full.md
```

Add `--bts-prior path/to/prior_bts.yaml` for obp's replication of bts as well. The file is obp's
`obp/policy/conf/prior_bts.yaml`; `--download-sample DIR` fetches a copy to `DIR/prior_bts.yaml`. The script checks every input
before it reads a log and saves each campaign as it finishes. It reads only the columns it needs, in chunks. On the full dataset the run above took 710 seconds and 5.0 GB of memory on 4 cores, with 1,000 resamples.

## 2. Pilot consistency

**Cause, in one line:** the naive error is set by the scenario's drift setting, and the pilot's 0.126 is what this simulator
gives at a drift of about 0.76 where the lab's default is 0.6; the other two gaps (0.710 against 0.701, 0.010 against
0.008) are inside what another draw of 20 seeds gives. It is the configuration and the seeds, not the library versions.

The evidence:

- **Not library versions.** The lab's three numbers are identical to six decimals on Python 3.13 with NumPy 2.5 and scikit-learn 1.9
  and on Python 3.9 with NumPy 1.22 and scikit-learn 1.0.2 (the stack obp 0.5.5 installs).
- **Not seeds alone.** At the default drift, over 10 blocks of 20 seeds, the true value averages 0.696 to 0.709, the naive
  error 0.101 to 0.107 and the DR error 0.007 to 0.011. Seeds can account for 0.710 against 0.701 and for
  0.010 against 0.008. They cannot account for a naive error of 0.126.
- **The drift setting does.** `scripts/pilot_consistency_lab.py`, 200 seeds per row, weights capped at 20 as they were then:

  | Drift | True value | Naive off by | DR off by |
  |---|---|---|---|
  | 0.6 (default) | 0.702 | 0.104 | 0.008 |
  | 0.7 | 0.702 | 0.119 | 0.008 |
  | 0.74 | 0.702 | 0.124 | 0.008 |
  | 0.76 | 0.702 | 0.127 | 0.008 |
  | 0.78 | 0.702 | 0.130 | 0.008 |
  | 0.8 | 0.702 | 0.132 | 0.008 |

  At a drift of 0.76, over 100 blocks of 20 seeds, the true value runs from 0.679 to 0.719 and the DR error
  from 0.005 to 0.013. 20 of the 100 blocks are within 0.005 / 0.003 / 0.002 of the pilot's three numbers; the
  closest (seeds 1800 to 1819) gives 0.710 / 0.125 / 0.009. None of them gives all three to three decimals,
  and the search was not pushed until one did: that would be matching digits.
- **obp's own generator does not.** The home page says the pilot ran on the Open Bandit Pipeline's synthetic data.
  `scripts/pilot_consistency_obp.py` runs obp's generator in 252 natural configurations (3 to 10 actions, behaviour-policy
  temperatures from -3 to 3, nine kinds of new policy). None gives the three pilot numbers; the closest are 0.686 / 0.130 / 0.009
  and 0.697 / 0.149 / 0.010, and no configuration reaches a true value above 0.697.

Which of the two the pilot actually was cannot be settled without its script, which is not in this repository. The simpler
reading is the first: this simulator, a larger drift, another 20 seeds. To see numbers in the pilot's range in the lab, set
"Context drift per period" to 0.76 (and the weight cap to 20, as it was then). The lab's default was left at 0.6, because
every "Old" number in the request was produced there and changing it would move all of them.

## 3. Reliability flag

Failure means an estimate misses the true value by more than 5%.

**What the flag reads.** Two numbers, both worked out from the weights and the logged rewards before any estimate is read:

- **SNIPW's and DR's predicted relative standard error:** sd(reward) / (mean(reward) × √(effective sample size)).
- **IPW's:** the same with the spread of the weights added, √(that² + 1/effective sample size − 1/rounds). IPW does not divide by
  the weight total, so it also pays for how much the weights themselves vary.

The flag turns to **caution when IPW's is above 5%** (target: IPW, SNIPW or DR fails) and to **unreliable when SNIPW's and DR's
is above 4.25%** (target: SNIPW or DR fails). Each threshold is the highest-F1 rule over 4,000 calibration evaluations in
eight conditions. Four floors are not calibrated. Two are the original code's: a mean weight far from 1, and a new policy that
asks about actions the log never took. Two were added in review: fewer than 100 effective rounds, or a log with no reward at
all, is always unreliable. On the untouched seeds the floors together changed the level of 31 of 5,000 evaluations
(20 from reliable to caution, 11 from caution to unreliable).

**How it got here, in the order it happened.** In fairness to the split between seeds:

1. **As uploaded.** Effective sample size as a share of the log, with thresholds set by eye.
2. **First calibrated version.** The same score, with thresholds chosen on calibration seeds at 5,000 rounds. A full reporting
   run was made with it and read: on seeds 10000 to 10199 it was raised on 59.1% of evaluations, precision 41.3%, recall 82.2%. Scored at 1,000
   and at 20,000 rounds on the first 100 of those seeds, its precision was 88% and 11%: at 20,000 rounds it was
   raised on 60% of evaluations where 7% had a failing estimate. A share of the log does not carry over between log
   sizes. **This is why seeds 10000 to 10199 count as seen data for the flag.**
3. **A count of effective rounds** was calibrated next, over five log sizes. Before any reporting run with it was read, the Open
   Bandit sample showed what was wrong with it: 2,639 to 3,492 effective rounds read as plenty on logs that hold 38 to 69
   clicks. A count does not carry over between reward rates. (A reporting run with this version was started on seeds 30000 to
   30099 and stopped before it wrote any result.)
4. **Previous version.** The predicted relative standard error of SNIPW and DR, for both levels (caution above 2.5%, unreliable
   above 4.25%), calibrated over eight conditions. It was scored on seeds 30000 to 30099: raised on 68.1% of evaluations, precision 57.5%, recall 88.9%,
   over ten conditions. An independent review of that scoring found two things. The score is SNIPW's and DR's standard error, not
   IPW's, so a green flag under-warned for IPW (measured below). And at the 5,000-round setting it ranked failures worse than a
   plain count of effective rounds. **This is why seeds 30000 to 30099 count as seen data too.**
5. **As shipped.** IPW's own predicted standard error was added to the candidate scores, and the same calibration rule (highest
   F1 on the calibration seeds) chose it for the caution level. Two floors that are not calibrated were added in the same review.
   (A six-seed trial of this code scored seeds 40000 to 40005; those seeds are used for nothing here.)
   This version has been scored once, on seeds 50000 to 50099, which nothing had touched.

**ESS and clipped-weight share, separately and combined.** Each rule's threshold is the one with the best F1 on the calibration
seeds. The third column is that in-sample F1; the columns after it score the same rule, threshold fixed, on the untouched seeds.

| Rule | Threshold(s) from calibration | Calibration seeds: F1 at that threshold (in-sample) | Untouched seeds, ten conditions: flagged / precision / recall | F1 | Untouched seeds, 5,000 rounds only: F1 |
|---|---|---|---|---|---|
| **Target: IPW, SNIPW or DR fails** (41% of calibration evaluations, 44% of the untouched ones) | | | | | |
| predicted relative standard error of IPW **(chosen)** | predicted relative standard error of IPW > 0.05 | 0.718 | 55% / 64% / 80% | 0.713 | 0.491 |
| predicted relative standard error | predicted relative standard error > 0.025 | 0.693 | 68% / 57% / 89% | 0.695 | 0.449 |
| effective rounds | effective rounds < 700 | 0.691 | 54% / 63% / 78% | 0.694 | 0.532 |
| clipped share | clipped share > 0.0002 | 0.646 | 47% / 63% / 67% | 0.650 | 0.499 |
| clipped rounds | clipped rounds > 0 | 0.621 | 69% / 52% / 82% | 0.635 | 0.503 |
| effective rounds as a share of the log | effective rounds as a share of the log < 0.14 | 0.612 | 63% / 52% / 76% | 0.618 | 0.532 |
| predicted relative standard error of IPW + clipped share | predicted relative standard error of IPW > 0.05; clipped share > 0.0008 | 0.718 | 55% / 64% / 80% | 0.713 | 0.491 |
| predicted relative standard error of IPW + clipped rounds | predicted relative standard error of IPW > 0.05; clipped rounds > 12 | 0.718 | 55% / 64% / 80% | 0.713 | 0.491 |
| predicted relative standard error + clipped share | predicted relative standard error > 0.0325; clipped share > 0.0006 | 0.697 | 57% / 62% / 81% | 0.699 | 0.405 |
| predicted relative standard error + clipped rounds | predicted relative standard error > 0.025; clipped rounds > 13 | 0.693 | 68% / 57% / 89% | 0.695 | 0.449 |
| effective rounds + clipped rounds | effective rounds < 700; clipped rounds > 6 | 0.691 | 55% / 62% / 78% | 0.694 | 0.532 |
| effective rounds + clipped share | effective rounds < 700; clipped share > 0.0006 | 0.691 | 54% / 63% / 78% | 0.694 | 0.532 |
| effective rounds as a share of the log + clipped share | effective rounds as a share of the log < 0.065; clipped share > 0.0002 | 0.647 | 50% / 61% / 70% | 0.653 | 0.503 |
| effective rounds as a share of the log + clipped rounds | effective rounds as a share of the log < 0.07; clipped rounds > 0 | 0.621 | 69% / 52% / 82% | 0.635 | 0.503 |
| **Target: SNIPW or DR fails** (23% of calibration evaluations, 27% of the untouched ones) | | | | | |
| predicted relative standard error **(chosen)** | predicted relative standard error > 0.0425 | 0.611 | 36% / 53% / 73% | 0.615 | 0.044 |
| predicted relative standard error of IPW | predicted relative standard error of IPW > 0.0625 | 0.586 | 39% / 50% / 73% | 0.592 | 0.303 |
| effective rounds | effective rounds < 375 | 0.528 | 34% / 46% / 60% | 0.524 | 0.301 |
| clipped share | clipped share > 0.0004 | 0.513 | 32% / 48% / 58% | 0.523 | 0.333 |
| clipped rounds | clipped rounds > 1 | 0.456 | 47% / 39% / 68% | 0.495 | 0.251 |
| effective rounds as a share of the log | effective rounds as a share of the log < 0.1 | 0.453 | 47% / 39% / 69% | 0.498 | 0.287 |
| predicted relative standard error + clipped share | predicted relative standard error > 0.0425; clipped share > 0.002 | 0.613 | 37% / 53% / 73% | 0.613 | 0.043 |
| predicted relative standard error + clipped rounds | predicted relative standard error > 0.0425; clipped rounds > 13 | 0.611 | 36% / 53% / 73% | 0.614 | 0.044 |
| predicted relative standard error of IPW + clipped share | predicted relative standard error of IPW > 0.0625; clipped share > 0.0012 | 0.586 | 39% / 50% / 73% | 0.592 | 0.301 |
| predicted relative standard error of IPW + clipped rounds | predicted relative standard error of IPW > 0.0625; clipped rounds > 12 | 0.586 | 39% / 50% / 73% | 0.592 | 0.303 |
| effective rounds + clipped rounds | effective rounds < 375; clipped rounds > 12 | 0.529 | 34% / 46% / 60% | 0.524 | 0.301 |
| effective rounds + clipped share | effective rounds < 375; clipped share > 0.001 | 0.528 | 34% / 46% / 60% | 0.524 | 0.301 |
| effective rounds as a share of the log + clipped share | effective rounds as a share of the log < 0.04; clipped share > 0.0004 | 0.521 | 33% / 47% / 59% | 0.524 | 0.333 |
| effective rounds as a share of the log + clipped rounds | effective rounds as a share of the log < 0.07; clipped rounds > 1 | 0.462 | 48% / 39% / 70% | 0.498 | 0.263 |

Out of sample the order among single scores for "IPW, SNIPW or DR fails" is predicted relative standard error of IPW, predicted relative standard error, effective rounds, clipped share, clipped rounds, effective rounds as a share of the log. At the 5,000-round
setting alone it is effective rounds, effective rounds as a share of the log, clipped rounds, clipped share, predicted relative standard error of IPW, predicted relative standard error. The clipped-weight share is still reported beside the flag. It does not move
it: added to the chosen score it changes F1 by less than 0.001 out of sample.

**The flag on untouched seeds, at 5,000 rounds per period** (seeds 50000 to 50099, 500 evaluations; 29% have a failing
estimate). This is the setting the earlier numbers came from. Flagged 39.8%, precision
43.2% (36.2 to 50.4), recall 59.3% (50.8 to 67.4).

| | IPW, SNIPW or DR failed | Did not | Total |
|---|---|---|---|
| **Flag raised (caution or unreliable)** | 86 | 113 | 199 |
| **Not raised** | 59 | 242 | 301 |
| **Total** | 145 | 355 | 500 |

When the flag is not raised here, a failing estimate turns up in 20% (59 of 301) of evaluations; in 52 of those 59 it
is IPW alone, and SNIPW or DR fails in 2% (7 of 301).

**In every condition** (two were never calibrated on):

| Condition (100 seeds, 500 evaluations each) | Reward rate | Median effective rounds | Any of IPW, SNIPW, DR fails | Flag raised | Precision | Precision over the failure rate | Recall | Fails when not flagged | Rank of failures by IPW's score (AUC) |
|---|---|---|---|---|---|---|---|---|---|
| 1,000 rounds | 0.78 | 107 | 79% | 96% (479 of 500) | 80% | +1 pt | 97% (382 of 393) | 52% (11 of 21) | 0.65 |
| 2,500 rounds | 0.78 | 293 | 47% | 72% (358 of 500) | 55% | +8 pt | 83% (197 of 237) | 28% (40 of 142) | 0.69 |
| 5,000 rounds | 0.79 | 593 | 29% | 40% (199 of 500) | 43% | +14 pt | 59% (86 of 145) | 20% (59 of 301) | 0.71 |
| 10,000 rounds | 0.79 | 1,150 | 16% | 10% (49 of 500) | 33% | +17 pt | 20% (16 of 79) | 14% (63 of 451) | 0.73 |
| 20,000 rounds | 0.79 | 2,306 | 6% | 0.4% (2 of 500) | 50% | +44 pt | 3% (1 of 29) | 6% (28 of 498) | 0.81 |
| 5,000 rounds, rarer reward | 0.57 | 559 | 47% | 58% (292 of 500) | 58% | +11 pt | 72% (170 of 235) | 31% (65 of 208) | 0.67 |
| 5,000 rounds, rare reward | 0.34 | 440 | 68% | 93% (465 of 500) | 71% | +3 pt | 97% (331 of 340) | 26% (9 of 35) | 0.73 |
| 20,000 rounds, rare reward | 0.34 | 1,675 | 30% | 26% (128 of 500) | 54% | +24 pt | 46% (69 of 149) | 22% (80 of 372) | 0.75 |
| 2,500 rounds, rarer reward (never calibrated on) | 0.56 | 276 | 68% | 90% (450 of 500) | 72% | +4 pt | 95% (322 of 339) | 34% (17 of 50) | 0.67 |
| 10,000 rounds, rare reward (never calibrated on) | 0.34 | 863 | 47% | 70% (350 of 500) | 58% | +11 pt | 86% (203 of 235) | 21% (32 of 150) | 0.75 |
| **All ten together** | | | **44%** | **55% (2,772 of 5,000)** | **64%** | **+20 pt** | **81% (1,777 of 2,181)** | **18% (404 of 2,228)** | **0.81** |

Read the last row with care. In 5 of the ten conditions the flag is raised on at least 90% or at most 10% of evaluations, so
inside a condition it is close to a constant, and the pooled precision and recall mostly measure telling the conditions apart
(a large log with a common reward from a small one with a rare reward), not skill inside one. The column "precision over the
failure rate" is what the flag adds inside one condition. The pooled exact intervals also treat 5,000 evaluations as independent, while
the same 100 seeds run in every condition.

Failure rate by flag level, all ten conditions together:

| Flag | Evaluations | IPW fails | SNIPW fails | DR fails | SNIPW or DR fails | Any of the three fails |
|---|---|---|---|---|---|---|
| Reliable | 2,228 | 15% (13 to 16) | 5% (4 to 6) | 3% (2 to 4) | 6% (5 to 7) | 18% (17 to 20) |
| Caution | 941 | 41% (38 to 45) | 20% (17 to 22) | 12% (10 to 14) | 23% (21 to 26) | 52% (49 to 55) |
| Unreliable | 1,831 | 52% (50 to 54) | 46% (44 to 49) | 31% (29 to 33) | 53% (51 to 55) | 70% (68 to 72) |

Pooled over the ten conditions, when the flag is green SNIPW or DR misses by more than 5% in 6% of evaluations; at caution in
23%; at unreliable in 53% (resampling whole seeds: 5% to 7%, 20% to 26% and 51% to 56%). IPW still fails in
15% of green evaluations: the caution threshold sits where a 5% miss is a one-standard-error event for IPW, so just under
it such a miss is still common. These are pooled figures too. At 5,000 rounds alone the three levels read
2% (7 of 301) / 16% (31 of 193) / 17% (1 of 6): there the unreliable level is almost never reached, and the
separation is between green and caution. In 2 of the 10 conditions (10,000 rounds; 20,000 rounds) it is not reached once.

**Whose error the scores predict.** Each estimator's own bootstrap standard error, as a share of its value, divided by the score
(medians over the 5,000 untouched evaluations; 1 means the score describes that estimator):

| Estimator | Its bootstrap error over SNIPW's and DR's predicted error | Over IPW's predicted error |
|---|---|---|
| IPW | 1.37 (10th to 90th percentile 0.91 to 2.13) | 0.88 (0.63 to 1.03) |
| SNIPW | 1.07 (0.85 to 1.37) | |
| Doubly robust | 0.88 (0.63 to 1.12) | |

This is what the review of the previous version turned on: one score for both levels described SNIPW and DR and under-warned
for IPW.

**Every version of the flag on the same untouched evaluations.** All ten conditions together:

| Version of the flag | Raised | Precision | Recall | F1 | Fails when not flagged | SNIPW or DR fails at reliable / caution / unreliable |
|---|---|---|---|---|---|---|
| As uploaded (share of the log, thresholds by eye) | 79% | 49% | 89% | 0.629 | 24% | 12% / 23% / 52% |
| First calibrated (share of the log, chosen at 5,000 rounds) | 62% | 53% | 76% | 0.625 | 28% | 13% / 26% / 53% |
| Previous (SNIPW's and DR's predicted error for both levels) | 68% | 57% | 89% | 0.698 | 14% | 3% / 20% / 53% |
| **As shipped** (IPW's predicted error for caution, SNIPW's and DR's for unreliable) | 55% | 64% | 81% | 0.718 | 18% | 6% / 23% / 53% |

At 5,000 rounds only:

| Version of the flag | Raised | Precision | Recall | F1 | Fails when not flagged | SNIPW or DR fails at reliable / caution / unreliable |
|---|---|---|---|---|---|---|
| As uploaded (share of the log, thresholds by eye) | 77% | 35% | 92% | 0.507 | 9% | 0% / 7% / 25% |
| First calibrated (share of the log, chosen at 5,000 rounds) | 57% | 39% | 77% | 0.521 | 15% | 0% / 11% / 24% |
| Previous (SNIPW's and DR's predicted error for both levels) | 30% | 45% | 47% | 0.459 | 22% | 4% / 17% / 17% |
| **As shipped** (IPW's predicted error for caution, SNIPW's and DR's for unreliable) | 40% | 43% | 59% | 0.500 | 20% | 2% / 16% / 17% |

The first calibrated version was chosen for the 5,000-round setting alone, which is where to compare its two rows. A version
that is raised nearly everywhere has high recall for that reason and no other. Against the previous version, the shipped one
is raised less often over the ten conditions (55% against 68%) with higher precision (64% against 57%) and lower
recall (81% against 89%), and it leaves SNIPW or DR failing a little more often when green (6% against
3%). At the 5,000-round setting alone a plain count of effective rounds has an F1 of 0.532, against 0.500 for the
flag as shipped: the shipped score earns its place across log sizes and reward rates, not inside that one setting.

![Precision and recall of the flag](results/figures/flag_precision_recall.png)

**The earlier numbers, re-measured.** "64% bad among flagged, 0% among unflagged" came from 100 evaluations in which the old flag
was raised on 89% of them, so "0% among unflagged" was 0 of 11. On the 200 reporting seeds
with the old settings, the old flag is raised on 88% of evaluations with precision 68% and recall
98%, and 10% of unflagged evaluations fail (12 of 124). Its precision was high because
60% of all evaluations had a failing estimate: IPW capped at 20 failed 60% of the time, predictably. With the cap at
√n that drops to 25%, and what is left is mostly chance, which no gate can call one by one.

**On the reporting seeds** (seen data for the flag, shown for completeness): the flag as shipped is raised on 42.1% of the
1,000 evaluations, with precision 44.4% and recall 63.0%.

## 4. DR interval coverage, and the bootstrap by refit round

**The comparison asked for.** One doubly robust estimate pooled over a seed's five refit rounds, with four ways to resample,
before (weights capped at 20, the setting the 86% came from) and after (capped at √n), on the same 200 reporting seeds:

| Resampling unit | Before (cap 20): DR coverage | Before: width | After (cap √n): DR coverage | After: width | SNIPW (never capped): coverage | SNIPW: width |
|---|---|---|---|---|---|---|
| Rows, all rounds pooled (standard bootstrap) | 88.5% (83.2 to 92.6) | 0.0195 | 95.5% (91.6 to 97.9) | 0.0276 | 92.5% (87.9 to 95.7) | 0.0363 |
| Rows inside each refit round (block) | 87.5% (82.1 to 91.7) | 0.0195 | 96.0% (92.3 to 98.3) | 0.0277 | 92.0% (87.3 to 95.4) | 0.0365 |
| Whole refit rounds (cluster) | 99.0% (96.4 to 99.9) | 0.0632 | 99.5% (97.2 to 100.0) | 0.0671 | 100.0% (98.2 to 100.0) | 0.0709 |
| Rounds, then rows (two-stage) | 99.0% (96.4 to 99.9) | 0.0664 | 99.5% (97.2 to 100.0) | 0.0727 | 100.0% (98.2 to 100.0) | 0.0804 |

![Coverage and width under four resampling schemes](results/figures/bootstrap_schemes.png)

(The figure shows the "after" columns.)

- **At a cap of 20 the standard bootstrap under-covers here too:** 88.5% (83.2 to 92.6). Resampling rows inside each refit round
  leaves it at 87.5%, with the same width. The refit structure is not what the row bootstrap misses.
- **Resampling whole refit rounds reaches 99.0% at a cap of 20, but by making the interval 3.2 times as wide.** It
  over-covers at both caps (99.5% after), because with five rounds it treats the drift between them as sampling error. It
  is not a repair: it would hide the problem at three times the width.
- **The pooled estimate's error is the same at both caps** (RMSE 0.0071 before, 0.0072 after). What the new cap changes
  is the interval, 0.0195 to 0.0276 wide, which now matches that error.

This table is about one estimate pooled over the five rounds. The 86% in the request, and the table further down, are about
each round's own estimate; the pooled estimate was needed to have rounds to resample at all.

**Why refits were not the cause.** A refit makes the next round's logging policy depend on earlier data. But that policy and its
propensities are known when the round is evaluated, so within a round the logged rounds are independent draws. The data agree:
the DR errors of one seed's rounds are uncorrelated (mean correlation -0.013 between rounds), and
the coverage indicator's design effect within seeds is 0.87.

**What the cause was.** At a cap of 20 the interval is narrower than the error it has to cover, and more so with each refit. An
interval that covers 95% has to be about 3.92 times the root-mean-square error wide. Per round, with the old settings it is
81% of that on the reporting seeds (97% in round 1, 69% in round 5); with the new ones 95%.
A cap removes variance, which the bootstrap sees, and adds bias, which it cannot see. The average bias is small: the mean
error is -0.0015 (-0.0025 to -0.0006) at a cap of 20 against -0.0004 (-0.0014 to +0.0006) now, beside an RMSE of
0.0136. So a constant offset explains little of the gap. What fits these numbers is a bias that differs from one
refit policy to the next; that reading was not tested directly.

The cap was chosen on the calibration seeds by this rule: DR coverage of at least 94% overall and 93% in every round, then
the narrowest interval.

| Cap on weights | DR coverage (calibration) | Lowest round | Mean width | RMSE | Passes |
|---|---|---|---|---|---|
| 20 | 92.2% (90.4 to 93.8) | 89.0% | 0.0430 | 0.0123 | no |
| 50 | 94.5% (92.9 to 95.8) | 92.5% | 0.0550 | 0.0144 | no |
| √n (71 at 5,000 rounds) | 94.8% (93.2 to 96.1) | 93.5% | 0.0594 | 0.0155 | yes **(chosen)** |
| 100 | 94.8% (93.2 to 96.1) | 94.0% | 0.0630 | 0.0166 | yes |
| none | 94.8% (93.2 to 96.1) | 94.0% | 0.0681 | 0.0184 | yes |

The rule was written after these same calibration seeds had been explored with the same five caps, so read it as a description
of the choice, not as a rule fixed before looking. The choice is also close: a cap of 50 covers 94.5% overall and fails only the 93% bar in round 5, by 1 evaluation (185 of 200 where 186 were needed), with intervals 0.055 wide against 0.059. Either would have been
a choice made on calibration seeds only; no reporting seed was involved. The number of bootstrap resamples (1,000 in place of
300) was raised by hand; the comparison behind it used calibration seeds and is not kept in this repository.

**Coverage and width, before and after, on the reporting seeds** (per refit round, as the benchmark reports it):

| Refit round | Mean effective sample | Before: coverage | Before: width | After: coverage | After: width |
|---|---|---|---|---|---|
| 1 | 24.2% | 93.5% (89.1 to 96.5) | 0.0406 | 92.0% (87.3 to 95.4) | 0.0475 |
| 2 | 16.5% | 89.0% (83.8 to 93.0) | 0.0430 | 93.0% (88.5 to 96.1) | 0.0566 |
| 3 | 13.2% | 91.5% (86.7 to 95.0) | 0.0430 | 93.5% (89.1 to 96.5) | 0.0592 |
| 4 | 8.8% | 88.5% (83.2 to 92.6) | 0.0443 | 93.5% (89.1 to 96.5) | 0.0684 |
| 5 | 6.5% | 88.0% (82.7 to 92.2) | 0.0437 | 94.0% (89.8 to 96.9) | 0.0702 |
| **All** | | **90.1% (88.1 to 91.9)** | **0.0429** | **93.2% (91.5 to 94.7)** | **0.0604** |

![DR interval coverage by refit round](results/figures/dr_coverage_by_round.png)

On the reporting seeds DR's interval covers the truth 93.2% (91.5 to 94.7) of the time, against 90.1% (88.1 to 91.9) for the old settings on
the same seeds and the quoted 86% (78 to 92) on the original 100 evaluations. That is at the bottom edge of the 93 to 97%
target, and its own interval stops short of 95%. The price: intervals 41% wider and a mean relative
error of 1.67% instead of 1.40%. Part of the earlier 86% was the size of the sample: its own
interval runs from 78% to 92%, and the same settings give 90.1% on 1,000 evaluations.

## 5. Statistical rigor

**Naive against DR, one change with drift** (200 seeds; the new policy is no better than the old one, the context mix
moves towards easier rounds). True value 0.702; true lift +0.0013.

| Estimator | RMSE | Mean relative error | Misses by >5% | 95% interval coverage | Mean width |
|---|---|---|---|---|---|
| Naive before/after | 0.1053 (0.1038 to 0.1070) | 14.99% (14.70 to 15.30) | 100.0% (98.2 to 100.0) | 0.0% (0.0 to 1.8) | 0.0217 |
| Direct method | 0.0110 (0.0099 to 0.0121) | 1.24% (1.11 to 1.39) | 1.0% (0.1 to 3.6) | 44.5% (37.5 to 51.7) | 0.0124 |
| IPW | 0.0224 (0.0198 to 0.0249) | 2.49% (2.22 to 2.78) | 10.0% (6.2 to 15.0) | 93.5% (89.1 to 96.5) | 0.0830 |
| SNIPW | 0.0147 (0.0132 to 0.0162) | 1.63% (1.45 to 1.82) | 1.5% (0.3 to 4.3) | 94.0% (89.8 to 96.9) | 0.0559 |
| Doubly robust | 0.0119 (0.0106 to 0.0132) | 1.32% (1.18 to 1.47) | 0.5% (0.0 to 2.8) | 92.0% (87.3 to 95.4) | 0.0475 |
| DR with shrinkage | 0.0102 (0.0092 to 0.0111) | 1.17% (1.05 to 1.29) | 0.0% (0.0 to 1.8) | 83.0% (77.1 to 87.9) | 0.0294 |

The naive number is further from the truth than DR in 200 of 200 seeds (mean gap
0.095 (0.093 to 0.097); Wilcoxon signed-rank p = 7e-35). Before/after reports a significant improvement in
100% of seeds; its lift interval contains the true lift in 0%. DR's does in
94.0% (89.8 to 96.9). With the old settings on the same seeds DR is off by 0.0086 instead of
0.0093, and its interval covers the truth in 94.0% (89.8 to 96.9) instead of 92.0% (87.3 to 95.4). In a single
logged period the wider cap buys nothing: its gain is in the later refit rounds, where overlap is thinner (section 4).

**Feedback-loop benchmark** (200 seeds, five refit rounds, 1,000 evaluations):

| Estimator | RMSE | Mean relative error | Misses by >5% | 95% interval coverage | Mean width | Spearman | Picks the true best policy |
|---|---|---|---|---|---|---|---|
| Naive before/after | 0.0263 (0.0258 to 0.0268) | 3.38% (3.31 to 3.46) | 8.0% (6.4 to 9.9) | 2.1% (1.3 to 3.2) | 0.0226 | n/a | n/a |
| Direct method | 0.0138 (0.0127 to 0.0149) | 1.38% (1.28 to 1.49) | 2.2% (1.4 to 3.3) | 35.3% (32.3 to 38.4) | 0.0110 | 0.9983 (0.9974 to 0.9990) | 99.8% (99.3 to 100.0) |
| IPW | 0.0364 (0.0343 to 0.0383) | 3.60% (3.42 to 3.80) | 25.2% (22.5 to 28.0) | 89.7% (87.6 to 91.5) | 0.1171 | 0.9614 (0.9555 to 0.9665) | 83.6% (81.2 to 85.8) |
| SNIPW | 0.0210 (0.0199 to 0.0221) | 2.15% (2.04 to 2.27) | 6.8% (5.3 to 8.5) | 93.0% (91.2 to 94.5) | 0.0755 | 0.9878 (0.9853 to 0.9902) | 96.0% (94.6 to 97.1) |
| Doubly robust | 0.0162 (0.0153 to 0.0172) | 1.67% (1.58 to 1.76) | 2.7% (1.8 to 3.9) | 93.2% (91.5 to 94.7) | 0.0604 | 0.9953 (0.9938 to 0.9966) | 98.2% (97.2 to 98.9) |
| DR with shrinkage | 0.0135 (0.0124 to 0.0146) | 1.36% (1.27 to 1.46) | 1.7% (1.0 to 2.7) | 72.2% (69.3 to 75.0) | 0.0262 | 0.9983 (0.9974 to 0.9990) | 99.8% (99.3 to 100.0) |

These are not two separate experiments: for the same seed the single change above is round 1 of the feedback loop, with the
same logs and the same estimates. Only the naive number differs, and 200 of the 1,000 evaluations are shared.

**Error growth across refit rounds** (RMSE):

| Estimator | Round 1 | Round 2 | Round 3 | Round 4 | Round 5 | Round 5 ÷ round 1 | Relative error added per round |
|---|---|---|---|---|---|---|---|
| Naive before/after | 0.0296 | 0.0289 | 0.0256 | 0.0244 | 0.0224 | 0.76 (0.72 to 0.80) | -0.37 pt (-0.41 to -0.33) |
| Direct method | 0.0110 | 0.0153 | 0.0129 | 0.0140 | 0.0153 | 1.39 (1.18 to 1.65) | 0.00 pt (-0.04 to 0.06) |
| IPW | 0.0224 | 0.0260 | 0.0328 | 0.0395 | 0.0529 | 2.36 (2.03 to 2.73) | 0.67 pt (0.52 to 0.80) |
| SNIPW | 0.0147 | 0.0196 | 0.0202 | 0.0231 | 0.0256 | 1.74 (1.51 to 1.99) | 0.21 pt (0.13 to 0.29) |
| Doubly robust | 0.0119 | 0.0155 | 0.0161 | 0.0172 | 0.0193 | 1.62 (1.42 to 1.87) | 0.13 pt (0.08 to 0.19) |
| DR with shrinkage | 0.0102 | 0.0140 | 0.0128 | 0.0140 | 0.0158 | 1.54 (1.30 to 1.80) | 0.04 pt (-0.01 to 0.10) |

![Error growth across refit rounds](results/figures/error_growth.png)

Before/after's error falls across rounds only because its error here is the drift, which is constant, on a rising reward level.
The direct method and DR with shrinkage have the lowest error and the worst coverage: their intervals leave out their bias.
DR with shrinkage is close to the direct method here because SLOPE chose the strongest shrinkage on the grid (100) in 100% (1,000 of 1,000) of evaluations.

## 6. Γ sensitivity: how often it triggers with nothing hidden

200 simulated datasets per row. "Triggers" means the smallest Γ at which the worst-case bound lets the apparent lift reach zero.

| Planted confounder | Γ planted (largest, median) | Γ where the bound triggers: median (5% to 95%) | Γ the estimate actually needed | Triggers at Γ ≤ 1.1 | Triggers at Γ ≤ 1.25 | Triggers at Γ ≤ 1.5 | Triggers at Γ ≤ 2.0 | Triggers at Γ ≤ 3.0 | Apparent lift is real |
|---|---|---|---|---|---|---|---|---|---|
| None | 1.00 | 1.15 (1.03 to 1.28) | 1.03 | 25% | 87% | 100% | 100% | 100% | 97% |
| Weak | 1.77 | 1.15 (1.03 to 1.30) | 1.05 | 23% | 88% | 100% | 100% | 100% | 95% |
| Moderate | 3.59 | 1.14 (1.04 to 1.31) | 1.19 | 23% | 90% | 100% | 100% | 100% | 26% |
| Strong | 15.96 | 1.10 (1.01 to 1.24) | 1.81 | 51% | 96% | 100% | 100% | 100% | 9% |

![Triggered Γ against planted Γ](results/figures/gamma_triggered_vs_planted.png)

- With **no hidden confounder** the bound still triggers at Γ ≤ 1.5 in 100% of datasets and at Γ ≤ 1.25 in
  87% (median 1.15). As a warning that is a false-alarm rate far above 10%, so it has been
  **relabelled a conservative bound** in the engine's output, the report and the tool page, which now quote these rates.
- These rates are for the tool's default scenario, where the apparent lift averages 0.034 in size. The triggered Γ follows
  the size of the lift, so a scenario with a larger lift triggers higher; the relabelling does not depend on that, the quoted
  rates do, and the tool now says which scenario they describe.
- The triggered Γ leaves sampling noise out. With nothing hidden, the lift's own interval already includes zero in
  21% (41 of 200) of datasets, and in 7 the apparent direction is wrong. The tool's headline used to
  say the lift was "guaranteed" below the triggered Γ. It no longer does: it gives the value with sampling noise allowed for
  beside it, and says so when the lift is inside sampling noise to begin with.
- The triggered Γ barely moves with the strength of the confounder: 1.15, 1.14 and
  1.10 for weak, moderate and strong, against largest planted values of 1.8,
  3.6 and 16.0 (the planted Γ varies from round to round; 95% of rounds are within 1.6, 2.7 and
  6.8). It measures how small the apparent lift is, not how much is hidden.
- What it does do: at the planted Γ the bound contains the truth in 100% of confounded datasets, while DR's
  ordinary interval contains it in 77%, 5% and
  0% (and in 95% with nothing hidden). The bound is valid. It is just far wider than the
  bias a confounder causes: the estimate needed only Γ = 1.19 under moderate confounding.

## 7. Misspecification and weak overlap

One logged period of 5,000 rounds, no drift, 200 seeds per row. In every row but one the new policy is truly better than the old
one (+0.027); the weak-overlap row sharpens the logging policy and uses a different, noisier new policy that is
worse (-0.043), so it is a different problem as well as a harder one. Each estimator cell is mean relative error / coverage of the
95% interval.

| Scenario | True lift | Direct method | IPW | SNIPW | Doubly robust | DR with shrinkage | Flag raised | Flag at unreliable |
|---|---|---|---|---|---|---|---|---|
| baseline | +0.027 | 0.9% / 55% | 1.9% / 94% | 1.2% / 95% | 1.0% / 95% | 0.9% / 90% | 1% (1 of 200) | 0% (0 of 200) |
| propensity noise 10% | +0.027 | 0.9% / 55% | 1.8% / 93% | 1.2% / 95% | 1.0% / 96% | 0.9% / 90% | 1% (2 of 200) | 0% (0 of 200) |
| propensity noise 25% | +0.027 | 0.9% / 55% | 3.9% / 62% | 1.2% / 96% | 1.1% / 97% | 0.9% / 91% | 2% (4 of 200) | 0% (0 of 200) |
| propensity noise 50% | +0.027 | 0.9% / 55% | 15.4% / 1% | 1.4% / 93% | 1.2% / 98% | 1.0% / 90% | 98% (196 of 200) | 0% (0 of 200) |
| systematic propensity error | +0.027 | 0.9% / 55% | 2.9% / 62% | 1.5% / 79% | 0.9% / 94% | 0.9% / 92% | 2% (3 of 200) | 0% (0 of 200) |
| weak overlap | -0.043 | 3.0% / 23% | 23.1% / 13% | 11.9% / 80% | 3.5% / 83% | 2.9% / 40% | 100% (200 of 200) | 99.5% (199 of 200) |
| wrong reward model, shape only (a constant at the logged average) | +0.027 | 3.8% / 0% | 1.9% / 94% | 1.2% / 95% | 1.2% / 95% | 1.0% / 89% | 1% (1 of 200) | 0% (0 of 200) |
| both wrong, shape only: noise 10% | +0.027 | 3.8% / 0% | 1.8% / 93% | 1.2% / 95% | 1.2% / 95% | 1.0% / 90% | 1% (2 of 200) | 0% (0 of 200) |
| both wrong, shape only: noise 25% | +0.027 | 3.8% / 0% | 3.9% / 62% | 1.2% / 96% | 1.3% / 93% | 1.0% / 87% | 2% (4 of 200) | 0% (0 of 200) |
| both wrong, shape only: noise 50% | +0.027 | 3.8% / 0% | 15.4% / 1% | 1.4% / 93% | 1.6% / 90% | 1.2% / 85% | 98% (196 of 200) | 0% (0 of 200) |
| both wrong, shape only: systematic | +0.027 | 3.8% / 0% | 2.9% / 62% | 1.5% / 79% | 1.4% / 81% | 1.4% / 74% | 2% (3 of 200) | 0% (0 of 200) |
| wrong reward model, level too (a constant at 0.5) | +0.027 | 31.2% / 0% | 1.9% / 94% | 1.2% / 95% | 1.2% / 94% | 2.5% / 45% | 1% (1 of 200) | 0% (0 of 200) |
| wrong reward model, actions mixed up (fitted, columns moved by one) | +0.027 | 21.4% / 0% | 1.9% / 94% | 1.2% / 95% | 1.2% / 94% | 1.9% / 64% | 1% (1 of 200) | 0% (0 of 200) |
| both wrong, level too: noise 25% | +0.027 | 31.2% / 0% | 3.9% / 62% | 1.2% / 96% | 1.7% / 87% | 1.7% / 71% | 2% (4 of 200) | 0% (0 of 200) |
| both wrong, level too: noise 50% | +0.027 | 31.2% / 0% | 15.4% / 1% | 1.4% / 93% | 4.9% / 29% | 2.0% / 63% | 98% (196 of 200) | 0% (0 of 200) |
| both wrong, level too: systematic | +0.027 | 31.2% / 0% | 2.9% / 62% | 1.5% / 79% | 1.6% / 78% | 1.5% / 79% | 2% (3 of 200) | 0% (0 of 200) |
| both wrong, actions mixed up: noise 50% | +0.027 | 21.4% / 0% | 15.4% / 1% | 1.4% / 93% | 3.6% / 48% | 1.7% / 71% | 98% (196 of 200) | 0% (0 of 200) |

- **Propensity noise** (each recorded propensity multiplied by log-normal noise and capped at 1, so at 50% roughly one
  recorded propensity in eight sits at the cap): DR and SNIPW are unaffected up to 50%. IPW is
  not: at 25% its interval covers 62%, at 50% 1%, because the noise
  inflates every weight on average.
- **Systematic propensity error** (the log claims the policy explored more than it did): IPW and SNIPW lose coverage
  (62% and 79%); DR holds at
  94% because the reward model is right.
- **Wrong reward model, right propensities.** Three ways of being wrong: no shape but the right level (a constant at the
  logged average), the level wrong too (a constant at 0.5), and the fitted model with its actions mixed up. The direct method is
  useless in all three (coverage 0%; with a constant model its interval has no width at all, so that 0% is
  by construction). DR holds at 95%, 94%, 94% because the propensities are right.
  DR with shrinkage does not: 89%, 45%, 64%. It leans on the model.
- **Where DR stops being reliable.** (a) Weak overlap: 1.2% effective sample, DR covers 83% and misses by
  more than 5% in 23% of seeds. (b) Both halves wrong, and then how wrong the model is decides. With only its
  shape wrong and random propensity noise DR degrades slowly: 95%, 93% and 90% at 10%, 25% and 50%. That is the
  mildest case, because a model at the right level leaves little for the noisy weights to multiply. With the level wrong too
  it is 87% at 25% noise and 29% at 50%; with the actions mixed up, 48% at 50%. Under a systematic
  propensity error it is 81% and 78%.
- **Does the flag catch it?** Weak overlap: 99.5% (199 of 200) at unreliable. 50% propensity noise:
  98% (196 of 200) raised, through the mean-weight check. Everything else is raised about as often as the baseline
  (1%): 2% at 25% noise, 2% under systematic error, 1% with a wrong
  model. The flag reads how much usable data the weights leave. It cannot see that a propensity or a model is wrong. (These
  flag columns are on the reporting seeds, which are seen data for the flag; no flag decision was taken from them.)

## Known limitations

1. **The real-data check is one dataset: one week, two policies, six runs.** DR agrees with the observed click rate in all six,
   but in Men, random → bts every estimator is 6.8% to 8.3% low under a green flag, and IPW, SNIPW and DR with shrinkage
   fall outside sampling noise in 1, 1 and 3 of the 6 runs. "bts" as evaluated from random's logs is its average item mix over the
   week, built from the bts log it is then compared with.
2. **bts → random rests on a handful of rounds.** bts's recorded propensities go down to 0.000001 and are themselves
   Monte Carlo estimates, so single rounds carry weights in the thousands. Capped IPW and DR came within 4.4% there; the
   estimators without a cap did not, and the bootstrap interval cannot see a heavy round that happened to hold no click.
3. **DR coverage is 93.2%, not 95%.** The interval (91.5% to 94.7%) sits on the lower edge of the 93 to 97% target,
   and the rule the cap was chosen by (94% overall, 93% in every round) is not met on the reporting seeds (round 1: 92.0%).
   In the single-change test the new settings cover 92.0% against 94.0% for the old.
   The gain came from the weight cap, not from the bootstrap, and it cost width and accuracy. The choice of √n over a cap of 50
   turned on one calibration evaluation in 200.
4. **The direct method's and DR-with-shrinkage's intervals are not confidence intervals for the truth.** They cover
   35% and 72%: sampling noise only, bias left out (obp's are the same).
5. **The flag is a statement of odds, and only about variance.** At the 5,000-round setting its precision is 43% where 29%
   fail anyway, and its recall is 59%. The pooled figures over ten conditions mostly measure telling the conditions
   apart. A green flag leaves IPW failing in 15% of evaluations. It is blind to bias: wrong propensities, a wrong reward
   model, hidden confounding (section 7).
6. **The flag's form was revised three times, each time after looking at a scoring run** (section 3). Its thresholds always came
   from calibration seeds, and the numbers quoted for it come from seeds scored once. Its reading on the Open Bandit runs is not
   independent evidence.
7. **The weight cap and the flag's thresholds were chosen in one simulator** (6 actions, 5 context features, logistic rewards,
   reward rates of 0.3 to 0.8), on one Python stack. They are documented choices, not universal constants.
8. **Γ is a conservative bound, not a detector.** It cannot tell confounded data from clean data and triggers near 1.15 either way.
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
python scripts/run_open_bandit.py --download-sample data/open_bandit_dataset_small \
    --out results/open_bandit_sample.json --markdown results/open_bandit_sample.md
# with obp installed (Python 3.8 or 3.9): the estimators against obp's, and the search for the pilot's numbers
python scripts/crosscheck_obp.py --data-dir data/open_bandit_dataset_small \
    --out results/obp_crosscheck.json --markdown results/obp_crosscheck.md
python scripts/pilot_consistency_obp.py
python scripts/pilot_consistency_lab.py --out results/pilot_consistency_lab.json   # the pilot's numbers in this simulator
```

Two blocks of `results/validation.json` were added after the full `report` run and computed on their own, so that the flag's reporting seeds were not run a second time: the stress tests of section 7 (`report --only stress`) and the bootstrap comparison at the earlier cap in section 4 (`report --only pooled_old`). A full `report` run computes the same blocks.

`results/flag_history.json` is copied out of this repository's history by `scripts/flag_history.py` and is not regenerated by
the commands above.
