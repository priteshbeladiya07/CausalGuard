# Open Bandit Dataset: cross-policy check

Data: the official small sample of ZOZO's Open Bandit Dataset (10,000 real rounds per policy and campaign, as shipped with obp; recognised by checksum). Seed 2026, 1,000 bootstrap resamples, IPW and DR weights capped at the square root of the number of logged rounds, 3-fold cross-fitted additive logistic reward model.

The direct method is shown for context. Its interval is the sampling noise of the model's average only: it is not a confidence interval for the policy's value.

| Log | Rounds | Clicks | Click rate |
|---|---|---|---|
| bts/all | 10,000 | 42 | 0.4200% |
| random/all | 10,000 | 38 | 0.3800% |
| bts/men | 10,000 | 69 | 0.6900% |
| random/men | 10,000 | 46 | 0.4600% |
| bts/women | 10,000 | 46 | 0.4600% |
| random/women | 10,000 | 46 | 0.4600% |

## Campaign: All

**bts → random: log from bts, estimate the random policy**

Policy evaluated: Uniform random over 80 items. Logged rounds: 10,000. Observed click rate of that policy in its own log: **0.3800%** (95% interval 0.2700% to 0.5100%, 10,000 rounds).

Overlap: effective sample size 340 (3.4% of rounds), largest weight 277.8, 0.09% of weights above the cap of 100, mean weight 1.011. Flag: **Unreliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.2360% | 0.1019% to 0.4428% | -0.1440 pt | 37.9% | -0.3401 to +0.0979 pt | yes |
| Self-normalized IPW | 0.2334% | 0.0997% to 0.4516% | -0.1466 pt | 38.6% | -0.3453 to +0.0902 pt | yes |
| Doubly robust | 0.2590% | 0.1174% to 0.4755% | -0.1210 pt | 31.8% | -0.3185 to +0.1179 pt | yes |
| DR with shrinkage | 0.3748% | 0.2710% to 0.5185% | -0.0052 pt | 1.4% | -0.1777 to +0.1781 pt | yes |
| _Logged average (for context)_ | 0.4200% | 0.3000% to 0.5502% | +0.0400 pt | 10.5% | -0.1302 to +0.2102 pt | yes |
| _Direct method (for context)_ | 0.4106% | 0.4063% to 0.4145% | +0.0306 pt | 8.1% | -0.0999 to +0.1414 pt | yes |

**random → bts: log from random, estimate bts (its item mix over the logging week)**

Policy evaluated: The reference log's policy (item frequencies per position). Logged rounds: 10,000. Observed click rate of that policy in its own log: **0.4200%** (95% interval 0.3000% to 0.5500%, 10,000 rounds).

Overlap: effective sample size 2,639 (26.4% of rounds), largest weight 9.6, 0.00% of weights above the cap of 100, mean weight 0.959. Flag: **Unreliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.5035% | 0.2813% to 0.8048% | +0.0835 pt | 19.9% | -0.1732 to +0.3881 pt | yes |
| Self-normalized IPW | 0.5253% | 0.2937% to 0.8320% | +0.1053 pt | 25.1% | -0.1547 to +0.4186 pt | yes |
| Doubly robust | 0.5198% | 0.2954% to 0.8191% | +0.0998 pt | 23.8% | -0.1521 to +0.4028 pt | yes |
| DR with shrinkage | 0.5157% | 0.3273% to 0.7676% | +0.0957 pt | 22.8% | -0.1329 to +0.3499 pt | yes |
| _Logged average (for context)_ | 0.3800% | 0.2698% to 0.5000% | -0.0400 pt | 9.5% | -0.2100 to +0.1202 pt | yes |
| _Direct method (for context)_ | 0.4188% | 0.4156% to 0.4222% | -0.0012 pt | 0.3% | -0.1327 to +0.1197 pt | yes |

**random → bts, obp's replication: bts frozen at its starting prior**

Policy evaluated: bts frozen at the Beta parameters it started the logging period with (as obp replicates it). Logged rounds: 10,000. Compared with the observed click rate of the bts policy that was deployed (the frozen-prior sampler has no log of its own, and the deployed policy's item mix differs from it): **0.4200%** (95% interval 0.3000% to 0.5500%, 10,000 rounds).

Overlap: effective sample size 1,645 (16.4% of rounds), largest weight 19.6, 0.00% of weights above the cap of 100, mean weight 0.953. Flag: **Unreliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.4571% | 0.1553% to 0.9740% | +0.0371 pt | 8.8% | -0.2947 to +0.5911 pt | yes |
| Self-normalized IPW | 0.4794% | 0.1634% to 1.0122% | +0.0594 pt | 14.1% | -0.2806 to +0.6308 pt | yes |
| Doubly robust | 0.4855% | 0.1854% to 1.0009% | +0.0655 pt | 15.6% | -0.2618 to +0.6192 pt | yes |
| DR with shrinkage | 0.4077% | 0.2686% to 0.5894% | -0.0123 pt | 2.9% | -0.2026 to +0.1971 pt | yes |
| _Logged average (for context)_ | 0.3800% | 0.2698% to 0.5000% | -0.0400 pt | 9.5% | -0.2100 to +0.1202 pt | yes |
| _Direct method (for context)_ | 0.3976% | 0.3943% to 0.4009% | -0.0224 pt | 5.3% | -0.1539 to +0.0981 pt | yes |


## Campaign: Men

**bts → random: log from bts, estimate the random policy**

Policy evaluated: Uniform random over 34 items. Logged rounds: 10,000. Observed click rate of that policy in its own log: **0.4600%** (95% interval 0.3200% to 0.5902%, 10,000 rounds).

Overlap: effective sample size 656 (6.6% of rounds), largest weight 178.3, 0.02% of weights above the cap of 100, mean weight 0.943. Flag: **Unreliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.3009% | 0.1580% to 0.4615% | -0.1591 pt | 34.6% | -0.3670 to +0.0372 pt | yes |
| Self-normalized IPW | 0.3189% | 0.1696% to 0.4926% | -0.1411 pt | 30.7% | -0.3572 to +0.0745 pt | yes |
| Doubly robust | 0.3268% | 0.1814% to 0.4929% | -0.1332 pt | 28.9% | -0.3413 to +0.0800 pt | yes |
| DR with shrinkage | 0.4662% | 0.3386% to 0.6048% | +0.0062 pt | 1.3% | -0.1877 to +0.1920 pt | yes |
| _Logged average (for context)_ | 0.6900% | 0.5300% to 0.8500% | +0.2300 pt | 50.0% | +0.0200 to +0.4400 pt | no |
| _Direct method (for context)_ | 0.5550% | 0.5493% to 0.5611% | +0.0950 pt | 20.6% | -0.0404 to +0.2328 pt | yes |

**random → bts: log from random, estimate bts (its item mix over the logging week)**

Policy evaluated: The reference log's policy (item frequencies per position). Logged rounds: 10,000. Observed click rate of that policy in its own log: **0.6900%** (95% interval 0.5300% to 0.8500%, 10,000 rounds).

Overlap: effective sample size 2,869 (28.7% of rounds), largest weight 7.5, 0.00% of weights above the cap of 100, mean weight 0.985. Flag: **Unreliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.5656% | 0.3042% to 0.8698% | -0.1244 pt | 18.0% | -0.4295 to +0.2091 pt | yes |
| Self-normalized IPW | 0.5740% | 0.3086% to 0.8838% | -0.1160 pt | 16.8% | -0.4214 to +0.2236 pt | yes |
| Doubly robust | 0.5786% | 0.3175% to 0.8874% | -0.1114 pt | 16.2% | -0.4169 to +0.2179 pt | yes |
| DR with shrinkage | 0.5797% | 0.3604% to 0.8392% | -0.1103 pt | 16.0% | -0.3787 to +0.1808 pt | yes |
| _Logged average (for context)_ | 0.4600% | 0.3398% to 0.6000% | -0.2300 pt | 33.3% | -0.4400 to -0.0398 pt | no |
| _Direct method (for context)_ | 0.5352% | 0.5291% to 0.5416% | -0.1548 pt | 22.4% | -0.3093 to +0.0069 pt | yes |

**random → bts, obp's replication: bts frozen at its starting prior**

Policy evaluated: bts frozen at the Beta parameters it started the logging period with (as obp replicates it). Logged rounds: 10,000. Compared with the observed click rate of the bts policy that was deployed (the frozen-prior sampler has no log of its own, and the deployed policy's item mix differs from it): **0.6900%** (95% interval 0.5300% to 0.8500%, 10,000 rounds).

Overlap: effective sample size 2,477 (24.8% of rounds), largest weight 10.6, 0.00% of weights above the cap of 100, mean weight 0.985. Flag: **Unreliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.4533% | 0.2516% to 0.7349% | -0.2367 pt | 34.3% | -0.4863 to +0.0520 pt | yes |
| Self-normalized IPW | 0.4603% | 0.2531% to 0.7515% | -0.2297 pt | 33.3% | -0.4794 to +0.0691 pt | yes |
| Doubly robust | 0.4640% | 0.2615% to 0.7521% | -0.2260 pt | 32.7% | -0.4688 to +0.0684 pt | yes |
| DR with shrinkage | 0.4869% | 0.3260% to 0.7061% | -0.2031 pt | 29.4% | -0.4240 to +0.0350 pt | yes |
| _Logged average (for context)_ | 0.4600% | 0.3398% to 0.6000% | -0.2300 pt | 33.3% | -0.4400 to -0.0398 pt | no |
| _Direct method (for context)_ | 0.4866% | 0.4811% to 0.4925% | -0.2034 pt | 29.5% | -0.3584 to -0.0424 pt | no |


## Campaign: Women

**bts → random: log from bts, estimate the random policy**

Policy evaluated: Uniform random over 46 items. Logged rounds: 10,000. Observed click rate of that policy in its own log: **0.4600%** (95% interval 0.3400% to 0.6100%, 10,000 rounds).

Overlap: effective sample size 2 (0.0% of rounds), largest weight 21,739.1, 0.06% of weights above the cap of 100, mean weight 3.134. Flag: **Unreliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.7438% | 0.1673% to 1.5956% | +0.2838 pt | 61.7% | -0.3279 to +1.1208 pt | yes |
| Self-normalized IPW | 0.2373% | 0.0419% to 1.4572% | -0.2227 pt | 48.4% | -0.4876 to +0.9811 pt | yes |
| Doubly robust | 0.7735% | 0.1988% to 1.6173% | +0.3135 pt | 68.2% | -0.2964 to +1.1493 pt | yes |
| DR with shrinkage | 0.4559% | 0.3110% to 0.6338% | -0.0041 pt | 0.9% | -0.2236 to +0.2019 pt | yes |
| _Logged average (for context)_ | 0.4600% | 0.3200% to 0.5900% | +0.0000 pt | 0.0% | -0.2000 to +0.1800 pt | yes |
| _Direct method (for context)_ | 0.4249% | 0.4185% to 0.4314% | -0.0351 pt | 7.6% | -0.1825 to +0.0818 pt | yes |

**random → bts: log from random, estimate bts (its item mix over the logging week)**

Policy evaluated: The reference log's policy (item frequencies per position). Logged rounds: 10,000. Observed click rate of that policy in its own log: **0.4600%** (95% interval 0.3200% to 0.5900%, 10,000 rounds).

Overlap: effective sample size 3,492 (34.9% of rounds), largest weight 6.4, 0.00% of weights above the cap of 100, mean weight 0.995. Flag: **Unreliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.5806% | 0.3651% to 0.8282% | +0.1206 pt | 26.2% | -0.1214 to +0.4082 pt | yes |
| Self-normalized IPW | 0.5833% | 0.3687% to 0.8278% | +0.1233 pt | 26.8% | -0.1177 to +0.4073 pt | yes |
| Doubly robust | 0.5801% | 0.3621% to 0.8293% | +0.1201 pt | 26.1% | -0.1242 to +0.4050 pt | yes |
| DR with shrinkage | 0.5848% | 0.3897% to 0.8146% | +0.1248 pt | 27.1% | -0.1018 to +0.3873 pt | yes |
| _Logged average (for context)_ | 0.4600% | 0.3300% to 0.6100% | +0.0000 pt | 0.0% | -0.1800 to +0.2000 pt | yes |
| _Direct method (for context)_ | 0.5291% | 0.5234% to 0.5354% | +0.0691 pt | 15.0% | -0.0587 to +0.2060 pt | yes |

**random → bts, obp's replication: bts frozen at its starting prior**

Policy evaluated: bts frozen at the Beta parameters it started the logging period with (as obp replicates it). Logged rounds: 10,000. Compared with the observed click rate of the bts policy that was deployed (the frozen-prior sampler has no log of its own, and the deployed policy's item mix differs from it): **0.4600%** (95% interval 0.3200% to 0.5900%, 10,000 rounds).

Overlap: effective sample size 1,958 (19.6% of rounds), largest weight 12.5, 0.00% of weights above the cap of 100, mean weight 1.001. Flag: **Unreliable**.

| Estimator | Estimate | 95% bootstrap interval | Error vs observed | Relative error | 95% interval of (estimate − observed) | Consistent |
|---|---|---|---|---|---|---|
| Inverse propensity weighting | 0.6795% | 0.3474% to 1.0671% | +0.2195 pt | 47.7% | -0.1178 to +0.6208 pt | yes |
| Self-normalized IPW | 0.6791% | 0.3498% to 1.0609% | +0.2191 pt | 47.6% | -0.1138 to +0.6199 pt | yes |
| Doubly robust | 0.6757% | 0.3411% to 1.0571% | +0.2157 pt | 46.9% | -0.1189 to +0.6181 pt | yes |
| DR with shrinkage | 0.6613% | 0.4253% to 0.9189% | +0.2013 pt | 43.8% | -0.0531 to +0.4996 pt | yes |
| _Logged average (for context)_ | 0.4600% | 0.3300% to 0.6100% | +0.0000 pt | 0.0% | -0.1800 to +0.2000 pt | yes |
| _Direct method (for context)_ | 0.5643% | 0.5576% to 0.5712% | +0.1043 pt | 22.7% | -0.0240 to +0.2410 pt | yes |
