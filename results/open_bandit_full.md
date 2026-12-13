# Open Bandit Dataset: cross-policy check

Data: files in the Open Bandit Dataset layout, 12,357,200 rounds in the largest log (their source is not verified). Seed 2026, 1,000 bootstrap resamples, IPW and DR weights capped at the square root of the number of logged rounds, 3-fold cross-fitted additive logistic reward model.

The direct method is shown for context. Its interval is the sampling noise of the model's average only: it is not a confidence interval for the policy's value.

| Log | Rounds | Clicks | Click rate |
|---|---|---|---|
| bts/all | 12,357,200 | 61,208 | 0.4953% |
| random/all | 1,374,327 | 4,768 | 0.3469% |
| bts/men | 4,077,727 | 27,495 | 0.6743% |
| random/men | 452,949 | 2,321 | 0.5124% |
| bts/women | 7,765,497 | 49,539 | 0.6379% |
| random/women | 864,585 | 4,163 | 0.4815% |

## Campaign: All

**bts → random: log from bts, estimate the random policy**

Policy evaluated: Uniform random over 80 items. Logged rounds: 12,357,200. Observed click rate of that policy in its own log: **0.3469%** (95% interval 0.3367% to 0.3573%, 1,374,327 rounds).

Overlap: effective sample size 19,910 (0.2% of rounds), largest weight 12,500.0, 0.00% of weights above the cap of 3,515, mean weight 1.041. Flag: **Unreliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.3434% | 0.3279% to 0.3605% | -0.0036 pt | 1.0% | -0.0215 to +0.0167 pt | yes |
| Self-normalized IPW | 0.3297% | 0.3147% to 0.3463% | -0.0172 pt | 5.0% | -0.0348 to +0.0028 pt | yes |
| Doubly robust | 0.3412% | 0.3253% to 0.3579% | -0.0057 pt | 1.6% | -0.0239 to +0.0144 pt | yes |
| DR with shrinkage | 0.3263% | 0.3103% to 0.3434% | -0.0207 pt | 6.0% | -0.0391 to +0.0001 pt | yes |
| _Logged average (for context)_ | 0.4953% | 0.4915% to 0.4991% | +0.1484 pt | 42.8% | +0.1381 to +0.1592 pt | no |
| _Direct method (for context)_ | 0.4376% | 0.4376% to 0.4377% | +0.0907 pt | 26.1% | +0.0804 to +0.1010 pt | no |

**random → bts: log from random, estimate bts (its item mix over the logging week)**

Policy evaluated: The reference log's policy (item frequencies per position). Logged rounds: 1,374,327. Observed click rate of that policy in its own log: **0.4953%** (95% interval 0.4913% to 0.4990%, 12,357,200 rounds).

Overlap: effective sample size 367,933 (26.8% of rounds), largest weight 9.6, 0.00% of weights above the cap of 1,172, mean weight 1.001. Flag: **Reliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.5037% | 0.4817% to 0.5282% | +0.0084 pt | 1.7% | -0.0149 to +0.0329 pt | yes |
| Self-normalized IPW | 0.5030% | 0.4811% to 0.5279% | +0.0077 pt | 1.6% | -0.0154 to +0.0318 pt | yes |
| Doubly robust | 0.5032% | 0.4815% to 0.5278% | +0.0079 pt | 1.6% | -0.0151 to +0.0320 pt | yes |
| DR with shrinkage | 0.4958% | 0.4797% to 0.5143% | +0.0004 pt | 0.1% | -0.0166 to +0.0197 pt | yes |
| _Logged average (for context)_ | 0.3469% | 0.3368% to 0.3563% | -0.1484 pt | 30.0% | -0.1591 to -0.1380 pt | no |
| _Direct method (for context)_ | 0.4599% | 0.4597% to 0.4601% | -0.0354 pt | 7.1% | -0.0391 to -0.0314 pt | no |

**random → bts, obp's replication: bts frozen at its starting prior**

Policy evaluated: bts frozen at the Beta parameters it started the logging period with (as obp replicates it). Logged rounds: 1,374,327. Compared with the observed click rate of the bts policy that was deployed (the frozen-prior sampler has no log of its own, and the deployed policy's item mix differs from it): **0.4953%** (95% interval 0.4913% to 0.4990%, 12,357,200 rounds).

Overlap: effective sample size 222,509 (16.2% of rounds), largest weight 19.6, 0.00% of weights above the cap of 1,172, mean weight 1.000. Flag: **Reliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.4694% | 0.4393% to 0.5005% | -0.0259 pt | 5.2% | -0.0556 to +0.0048 pt | yes |
| Self-normalized IPW | 0.4694% | 0.4400% to 0.5007% | -0.0259 pt | 5.2% | -0.0554 to +0.0046 pt | yes |
| Doubly robust | 0.4694% | 0.4400% to 0.5010% | -0.0259 pt | 5.2% | -0.0555 to +0.0047 pt | yes |
| DR with shrinkage | 0.4544% | 0.4383% to 0.4692% | -0.0409 pt | 8.3% | -0.0565 to -0.0255 pt | no |
| _Logged average (for context)_ | 0.3469% | 0.3368% to 0.3563% | -0.1484 pt | 30.0% | -0.1591 to -0.1380 pt | no |
| _Direct method (for context)_ | 0.4352% | 0.4350% to 0.4353% | -0.0602 pt | 12.1% | -0.0639 to -0.0561 pt | no |


## Campaign: Men

**bts → random: log from bts, estimate the random policy**

Policy evaluated: Uniform random over 34 items. Logged rounds: 4,077,727. Observed click rate of that policy in its own log: **0.5124%** (95% interval 0.4919% to 0.5323%, 452,949 rounds).

Overlap: effective sample size 1,513 (0.0% of rounds), largest weight 29,411.8, 0.00% of weights above the cap of 2,019, mean weight 1.102. Flag: **Unreliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.5253% | 0.5023% to 0.5501% | +0.0128 pt | 2.5% | -0.0182 to +0.0449 pt | yes |
| Self-normalized IPW | 0.4768% | 0.4428% to 0.5101% | -0.0356 pt | 7.0% | -0.0725 to +0.0022 pt | yes |
| Doubly robust | 0.5291% | 0.5052% to 0.5539% | +0.0167 pt | 3.3% | -0.0148 to +0.0482 pt | yes |
| DR with shrinkage | 0.4530% | 0.4030% to 0.4990% | -0.0594 pt | 11.6% | -0.1126 to -0.0085 pt | no |
| _Logged average (for context)_ | 0.6743% | 0.6663% to 0.6820% | +0.1619 pt | 31.6% | +0.1404 to +0.1830 pt | no |
| _Direct method (for context)_ | 0.6097% | 0.6096% to 0.6099% | +0.0973 pt | 19.0% | +0.0775 to +0.1179 pt | no |

**random → bts: log from random, estimate bts (its item mix over the logging week)**

Policy evaluated: The reference log's policy (item frequencies per position). Logged rounds: 452,949. Observed click rate of that policy in its own log: **0.6743%** (95% interval 0.6661% to 0.6818%, 4,077,727 rounds).

Overlap: effective sample size 126,479 (27.9% of rounds), largest weight 8.1, 0.00% of weights above the cap of 673, mean weight 0.985. Flag: **Reliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.6183% | 0.5764% to 0.6649% | -0.0560 pt | 8.3% | -0.0982 to -0.0088 pt | no |
| Self-normalized IPW | 0.6277% | 0.5863% to 0.6748% | -0.0466 pt | 6.9% | -0.0899 to +0.0011 pt | yes |
| Doubly robust | 0.6285% | 0.5880% to 0.6751% | -0.0458 pt | 6.8% | -0.0886 to +0.0010 pt | yes |
| DR with shrinkage | 0.6244% | 0.5928% to 0.6594% | -0.0499 pt | 7.4% | -0.0837 to -0.0132 pt | no |
| _Logged average (for context)_ | 0.5124% | 0.4921% to 0.5330% | -0.1619 pt | 24.0% | -0.1836 to -0.1392 pt | no |
| _Direct method (for context)_ | 0.5961% | 0.5956% to 0.5967% | -0.0782 pt | 11.6% | -0.0859 to -0.0697 pt | no |

**random → bts, obp's replication: bts frozen at its starting prior**

Policy evaluated: bts frozen at the Beta parameters it started the logging period with (as obp replicates it). Logged rounds: 452,949. Compared with the observed click rate of the bts policy that was deployed (the frozen-prior sampler has no log of its own, and the deployed policy's item mix differs from it): **0.6743%** (95% interval 0.6661% to 0.6818%, 4,077,727 rounds).

Overlap: effective sample size 112,255 (24.8% of rounds), largest weight 10.6, 0.00% of weights above the cap of 673, mean weight 0.981. Flag: **Reliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.6005% | 0.5523% to 0.6502% | -0.0738 pt | 10.9% | -0.1226 to -0.0226 pt | no |
| Self-normalized IPW | 0.6121% | 0.5633% to 0.6622% | -0.0622 pt | 9.2% | -0.1123 to -0.0113 pt | no |
| Doubly robust | 0.6137% | 0.5657% to 0.6626% | -0.0606 pt | 9.0% | -0.1103 to -0.0097 pt | no |
| DR with shrinkage | 0.6036% | 0.5723% to 0.6354% | -0.0707 pt | 10.5% | -0.1035 to -0.0361 pt | no |
| _Logged average (for context)_ | 0.5124% | 0.4921% to 0.5330% | -0.1619 pt | 24.0% | -0.1836 to -0.1392 pt | no |
| _Direct method (for context)_ | 0.5872% | 0.5867% to 0.5877% | -0.0871 pt | 12.9% | -0.0948 to -0.0787 pt | no |


## Campaign: Women

**bts → random: log from bts, estimate the random policy**

Policy evaluated: Uniform random over 46 items. Logged rounds: 7,765,497. Observed click rate of that policy in its own log: **0.4815%** (95% interval 0.4675% to 0.4960%, 864,585 rounds).

Overlap: effective sample size 6,009 (0.1% of rounds), largest weight 21,739.1, 0.00% of weights above the cap of 2,787, mean weight 1.040. Flag: **Unreliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.4603% | 0.4441% to 0.4778% | -0.0212 pt | 4.4% | -0.0431 to +0.0021 pt | yes |
| Self-normalized IPW | 0.4427% | 0.4242% to 0.4632% | -0.0388 pt | 8.0% | -0.0631 to -0.0132 pt | no |
| Doubly robust | 0.4698% | 0.4531% to 0.4877% | -0.0117 pt | 2.4% | -0.0331 to +0.0116 pt | yes |
| DR with shrinkage | 0.4356% | 0.4137% to 0.4599% | -0.0459 pt | 9.5% | -0.0737 to -0.0171 pt | no |
| _Logged average (for context)_ | 0.6379% | 0.6330% to 0.6436% | +0.1564 pt | 32.5% | +0.1414 to +0.1725 pt | no |
| _Direct method (for context)_ | 0.6160% | 0.6159% to 0.6160% | +0.1345 pt | 27.9% | +0.1201 to +0.1484 pt | no |

**random → bts: log from random, estimate bts (its item mix over the logging week)**

Policy evaluated: The reference log's policy (item frequencies per position). Logged rounds: 864,585. Observed click rate of that policy in its own log: **0.6379%** (95% interval 0.6322% to 0.6432%, 7,765,497 rounds).

Overlap: effective sample size 303,457 (35.1% of rounds), largest weight 6.6, 0.00% of weights above the cap of 930, mean weight 0.998. Flag: **Reliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.6420% | 0.6137% to 0.6721% | +0.0041 pt | 0.6% | -0.0247 to +0.0351 pt | yes |
| Self-normalized IPW | 0.6433% | 0.6150% to 0.6738% | +0.0054 pt | 0.8% | -0.0238 to +0.0370 pt | yes |
| Doubly robust | 0.6431% | 0.6145% to 0.6734% | +0.0052 pt | 0.8% | -0.0241 to +0.0367 pt | yes |
| DR with shrinkage | 0.6394% | 0.6148% to 0.6647% | +0.0015 pt | 0.2% | -0.0235 to +0.0284 pt | yes |
| _Logged average (for context)_ | 0.4815% | 0.4666% to 0.4967% | -0.1564 pt | 24.5% | -0.1719 to -0.1402 pt | no |
| _Direct method (for context)_ | 0.6064% | 0.6061% to 0.6067% | -0.0315 pt | 4.9% | -0.0370 to -0.0258 pt | no |

**random → bts, obp's replication: bts frozen at its starting prior**

Policy evaluated: bts frozen at the Beta parameters it started the logging period with (as obp replicates it). Logged rounds: 864,585. Compared with the observed click rate of the bts policy that was deployed (the frozen-prior sampler has no log of its own, and the deployed policy's item mix differs from it): **0.6379%** (95% interval 0.6322% to 0.6432%, 7,765,497 rounds).

Overlap: effective sample size 172,137 (19.9% of rounds), largest weight 12.5, 0.00% of weights above the cap of 930, mean weight 1.000. Flag: **Reliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.6409% | 0.6026% to 0.6820% | +0.0030 pt | 0.5% | -0.0365 to +0.0441 pt | yes |
| Self-normalized IPW | 0.6407% | 0.6021% to 0.6809% | +0.0027 pt | 0.4% | -0.0367 to +0.0435 pt | yes |
| Doubly robust | 0.6405% | 0.6023% to 0.6807% | +0.0026 pt | 0.4% | -0.0366 to +0.0433 pt | yes |
| DR with shrinkage | 0.6298% | 0.6059% to 0.6548% | -0.0081 pt | 1.3% | -0.0338 to +0.0167 pt | yes |
| _Logged average (for context)_ | 0.4815% | 0.4666% to 0.4967% | -0.1564 pt | 24.5% | -0.1719 to -0.1402 pt | no |
| _Direct method (for context)_ | 0.6045% | 0.6042% to 0.6048% | -0.0334 pt | 5.2% | -0.0389 to -0.0277 pt | no |
