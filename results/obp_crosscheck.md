# CausalGuard against obp 0.5.5

Python 3.9.25, NumPy 1.22.4. Click rates in percent.

## Same inputs, two implementations

Largest absolute difference between the two implementations over every case and estimator: **1.73e-18**.

For IPW and DR both sides use the same cap on the weights, CausalGuard's default: the square root of the number of logged rounds. **obp's own default is no cap.** The last column is obp left at that default, which is what `InverseProbabilityWeighting()` and `DoublyRobust()` return when called as they come; it differs wherever a weight exceeds the cap.

| Case | Estimator | CausalGuard | obp, same cap | Difference | CausalGuard 95% interval | obp 95% interval | obp at its default (no cap) |
|---|---|---|---|---|---|---|---|
| all/bts_to_random | Direct method | 0.405033 | 0.405033 | 1.7e-18 | 0.4006 to 0.4089 | 0.4007 to 0.4095 |  |
| all/bts_to_random | IPW | 0.235964 | 0.235964 | 0.0e+00 | 0.1019 to 0.4428 | 0.1011 to 0.4379 | 0.235964 |
| all/bts_to_random | SNIPW | 0.233371 | 0.233371 | 4.3e-19 | 0.0997 to 0.4516 | 0.1000 to 0.4331 |  |
| all/bts_to_random | Doubly robust | 0.259410 | 0.259410 | 0.0e+00 | 0.1188 to 0.4760 | 0.1150 to 0.4711 | 0.249948 |
| all/bts_to_random | DR with shrinkage | 0.371956 | 0.371956 | 4.3e-19 | 0.2680 to 0.5154 | 0.2655 to 0.5088 |  |
| all/random_to_bts | Direct method | 0.410487 | 0.410487 | 0.0e+00 | 0.4074 to 0.4136 | 0.4075 to 0.4136 |  |
| all/random_to_bts | IPW | 0.503537 | 0.503537 | 0.0e+00 | 0.2813 to 0.8048 | 0.2758 to 0.7894 | 0.503537 |
| all/random_to_bts | SNIPW | 0.525307 | 0.525307 | 0.0e+00 | 0.2937 to 0.8320 | 0.2877 to 0.8235 |  |
| all/random_to_bts | Doubly robust | 0.519684 | 0.519684 | 0.0e+00 | 0.2949 to 0.8187 | 0.2911 to 0.8076 | 0.519684 |
| all/random_to_bts | DR with shrinkage | 0.514707 | 0.514707 | 0.0e+00 | 0.3263 to 0.7666 | 0.3227 to 0.7475 |  |
| all/random_to_bts_prior | Direct method | 0.392893 | 0.392893 | 0.0e+00 | 0.3898 to 0.3960 | 0.3898 to 0.3960 |  |
| all/random_to_bts_prior | IPW | 0.453792 | 0.453792 | 0.0e+00 | 0.1540 to 0.9664 | 0.1545 to 0.9240 | 0.453792 |
| all/random_to_bts_prior | SNIPW | 0.475942 | 0.475942 | 0.0e+00 | 0.1625 to 1.0046 | 0.1620 to 0.9691 |  |
| all/random_to_bts_prior | Doubly robust | 0.481707 | 0.481707 | 0.0e+00 | 0.1838 to 0.9935 | 0.1863 to 0.9465 | 0.481707 |
| all/random_to_bts_prior | DR with shrinkage | 0.404540 | 0.404540 | 0.0e+00 | 0.2663 to 0.5862 | 0.2679 to 0.5706 |  |
| men/bts_to_random | Direct method | 0.560991 | 0.560991 | 0.0e+00 | 0.5552 to 0.5674 | 0.5551 to 0.5672 |  |
| men/bts_to_random | IPW | 0.300863 | 0.300863 | 0.0e+00 | 0.1580 to 0.4615 | 0.1635 to 0.4619 | 0.300863 |
| men/bts_to_random | SNIPW | 0.318942 | 0.318942 | 0.0e+00 | 0.1696 to 0.4926 | 0.1733 to 0.4897 |  |
| men/bts_to_random | Doubly robust | 0.327011 | 0.327011 | 0.0e+00 | 0.1824 to 0.4938 | 0.1796 to 0.4873 | 0.317271 |
| men/bts_to_random | DR with shrinkage | 0.468976 | 0.468976 | 0.0e+00 | 0.3414 to 0.6072 | 0.3455 to 0.6079 |  |
| men/random_to_bts | Direct method | 0.523941 | 0.523941 | 0.0e+00 | 0.5180 to 0.5301 | 0.5180 to 0.5299 |  |
| men/random_to_bts | IPW | 0.565627 | 0.565627 | 0.0e+00 | 0.3042 to 0.8698 | 0.3169 to 0.8843 | 0.565627 |
| men/random_to_bts | SNIPW | 0.573986 | 0.573986 | 1.7e-18 | 0.3086 to 0.8838 | 0.3216 to 0.8973 |  |
| men/random_to_bts | Doubly robust | 0.578991 | 0.578991 | 0.0e+00 | 0.3185 to 0.8876 | 0.3320 to 0.8991 | 0.578991 |
| men/random_to_bts | DR with shrinkage | 0.578213 | 0.578213 | 0.0e+00 | 0.3602 to 0.8371 | 0.3656 to 0.8458 |  |
| men/random_to_bts_prior | Direct method | 0.480194 | 0.480194 | 0.0e+00 | 0.4748 to 0.4857 | 0.4749 to 0.4857 |  |
| men/random_to_bts_prior | IPW | 0.452265 | 0.452265 | 0.0e+00 | 0.2485 to 0.7348 | 0.2525 to 0.6927 | 0.452265 |
| men/random_to_bts_prior | SNIPW | 0.459233 | 0.459233 | 8.7e-19 | 0.2522 to 0.7513 | 0.2564 to 0.7034 |  |
| men/random_to_bts_prior | Doubly robust | 0.464037 | 0.464037 | 0.0e+00 | 0.2595 to 0.7528 | 0.2659 to 0.7099 | 0.464037 |
| men/random_to_bts_prior | DR with shrinkage | 0.485771 | 0.485771 | 0.0e+00 | 0.3255 to 0.7073 | 0.3198 to 0.6762 |  |
| women/bts_to_random | Direct method | 0.419126 | 0.419126 | 8.7e-19 | 0.4131 to 0.4252 | 0.4135 to 0.4249 |  |
| women/bts_to_random | IPW | 0.743758 | 0.743758 | 0.0e+00 | 0.1673 to 1.5956 | 0.1783 to 1.7242 | 0.743758 |
| women/bts_to_random | SNIPW | 0.237305 | 0.237305 | 0.0e+00 | 0.0419 to 1.4572 | 0.0569 to 0.5501 |  |
| women/bts_to_random | Doubly robust | 0.772847 | 0.772847 | 8.7e-19 | 0.1967 to 1.6152 | 0.2123 to 1.7356 | 0.488799 |
| women/bts_to_random | DR with shrinkage | 0.452632 | 0.452632 | 8.7e-19 | 0.3079 to 0.6305 | 0.3124 to 0.6277 |  |
| women/random_to_bts | Direct method | 0.520370 | 0.520370 | 8.7e-19 | 0.5145 to 0.5266 | 0.5147 to 0.5261 |  |
| women/random_to_bts | IPW | 0.580569 | 0.580569 | 0.0e+00 | 0.3651 to 0.8282 | 0.3713 to 0.8340 | 0.580569 |
| women/random_to_bts | SNIPW | 0.583304 | 0.583304 | 8.7e-19 | 0.3687 to 0.8278 | 0.3730 to 0.8379 |  |
| women/random_to_bts | Doubly robust | 0.580689 | 0.580689 | 0.0e+00 | 0.3631 to 0.8304 | 0.3716 to 0.8341 | 0.580689 |
| women/random_to_bts | DR with shrinkage | 0.584766 | 0.584766 | 0.0e+00 | 0.3896 to 0.8146 | 0.3938 to 0.8149 |  |
| women/random_to_bts_prior | Direct method | 0.554671 | 0.554671 | 1.7e-18 | 0.5478 to 0.5615 | 0.5482 to 0.5614 |  |
| women/random_to_bts_prior | IPW | 0.680253 | 0.680253 | 0.0e+00 | 0.3485 to 1.0671 | 0.3630 to 1.0925 | 0.680253 |
| women/random_to_bts_prior | SNIPW | 0.679699 | 0.679699 | 1.7e-18 | 0.3512 to 1.0591 | 0.3627 to 1.0916 |  |
| women/random_to_bts_prior | Doubly robust | 0.677020 | 0.677020 | 0.0e+00 | 0.3425 to 1.0590 | 0.3527 to 1.0878 | 0.677020 |
| women/random_to_bts_prior | DR with shrinkage | 0.659313 | 0.659313 | 0.0e+00 | 0.4233 to 0.9169 | 0.4346 to 0.9393 |  |

## How the shrinkage level is chosen

Both run SLOPE over the same grid. obp accepts a candidate inside a one-sided confidence band at delta = 0.1; CausalGuard uses a two-sided band at 0.05, which is wider, so it shrinks more readily. The two pick the same level in **9 of 9** cases here. Asked for obp's band (`tune_shrinkage(..., delta=0.2)`), CausalGuard picks obp's level in **9 of 9**.

| Case | CausalGuard's level | obp's level | CausalGuard with obp's band | CausalGuard estimate | obp tuned estimate |
|---|---|---|---|---|---|
| all/bts_to_random | 100 | 100 | 100 | 0.371956 | 0.371956 |
| all/random_to_bts | 100 | 100 | 100 | 0.514707 | 0.514707 |
| all/random_to_bts_prior | 100 | 100 | 100 | 0.404540 | 0.404540 |
| men/bts_to_random | 100 | 100 | 100 | 0.468976 | 0.468976 |
| men/random_to_bts | 100 | 100 | 100 | 0.578213 | 0.578213 |
| men/random_to_bts_prior | 100 | 100 | 100 | 0.485771 | 0.485771 |
| women/bts_to_random | 100 | 100 | 100 | 0.452632 | 0.452632 |
| women/random_to_bts | 100 | 100 | 100 | 0.584766 | 0.584766 |
| women/random_to_bts_prior | 100 | 100 | 100 | 0.659313 | 0.659313 |

## Two independent pipelines

obp end to end (its loader, its per-position logistic reward model, its bootstrap) beside CausalGuard end to end (additive logistic reward model). obp's IPW and DR are given CausalGuard's cap here too, and obp's shrinkage level is fixed at 100; CausalGuard's is chosen by SLOPE and shown.

| Case | Estimator | CausalGuard | obp | CausalGuard 95% interval | obp 95% interval |
|---|---|---|---|---|---|
| all/bts_to_random | Direct method | 0.4050 | 0.3972 | 0.4006 to 0.4089 | 0.3924 to 0.4018 |
| all/bts_to_random | IPW | 0.2360 | 0.2360 | 0.1019 to 0.4428 | 0.1011 to 0.4379 |
| all/bts_to_random | SNIPW | 0.2334 | 0.2334 | 0.0997 to 0.4516 | 0.1000 to 0.4331 |
| all/bts_to_random | Doubly robust | 0.2594 | 0.2589 | 0.1188 to 0.4760 | 0.1194 to 0.4684 |
| all/bts_to_random | DR with shrinkage (λ = 100 / 100) | 0.3720 | 0.3652 | 0.2680 to 0.5154 | 0.2603 to 0.5012 |
| all/random_to_bts_prior | Direct method | 0.3929 | 0.3942 | 0.3898 to 0.3960 | 0.3899 to 0.3983 |
| all/random_to_bts_prior | IPW | 0.4538 | 0.4538 | 0.1540 to 0.9664 | 0.1545 to 0.9240 |
| all/random_to_bts_prior | SNIPW | 0.4759 | 0.4759 | 0.1625 to 1.0046 | 0.1620 to 0.9691 |
| all/random_to_bts_prior | Doubly robust | 0.4817 | 0.4695 | 0.1838 to 0.9935 | 0.1716 to 0.9331 |
| all/random_to_bts_prior | DR with shrinkage (λ = 100 / 100) | 0.4045 | 0.3994 | 0.2663 to 0.5862 | 0.2618 to 0.5657 |
| men/bts_to_random | Direct method | 0.5610 | 0.6166 | 0.5552 to 0.5674 | 0.6091 to 0.6242 |
| men/bts_to_random | IPW | 0.3009 | 0.3009 | 0.1580 to 0.4615 | 0.1635 to 0.4619 |
| men/bts_to_random | SNIPW | 0.3189 | 0.3189 | 0.1696 to 0.4926 | 0.1733 to 0.4897 |
| men/bts_to_random | Doubly robust | 0.3270 | 0.3368 | 0.1824 to 0.4938 | 0.1861 to 0.4969 |
| men/bts_to_random | DR with shrinkage (λ = 100 / 100) | 0.4690 | 0.5023 | 0.3414 to 0.6072 | 0.3781 to 0.6422 |
| men/random_to_bts_prior | Direct method | 0.4802 | 0.4527 | 0.4748 to 0.4857 | 0.4466 to 0.4584 |
| men/random_to_bts_prior | IPW | 0.4523 | 0.4523 | 0.2485 to 0.7348 | 0.2525 to 0.6927 |
| men/random_to_bts_prior | SNIPW | 0.4592 | 0.4592 | 0.2522 to 0.7513 | 0.2564 to 0.7034 |
| men/random_to_bts_prior | Doubly robust | 0.4640 | 0.4607 | 0.2595 to 0.7528 | 0.2621 to 0.7088 |
| men/random_to_bts_prior | DR with shrinkage (λ = 100 / 100) | 0.4858 | 0.4762 | 0.3255 to 0.7073 | 0.3133 to 0.6685 |
| women/bts_to_random | Direct method | 0.4191 | 0.4338 | 0.4131 to 0.4252 | 0.4286 to 0.4402 |
| women/bts_to_random | IPW | 0.7438 | 0.7438 | 0.1673 to 1.5956 | 0.1783 to 1.7242 |
| women/bts_to_random | SNIPW | 0.2373 | 0.2373 | 0.0419 to 1.4572 | 0.0569 to 0.5501 |
| women/bts_to_random | Doubly robust | 0.7728 | 0.7675 | 0.1967 to 1.6152 | 0.2046 to 1.7353 |
| women/bts_to_random | DR with shrinkage (λ = 100 / 100) | 0.4526 | 0.4586 | 0.3079 to 0.6305 | 0.3176 to 0.6343 |
| women/random_to_bts_prior | Direct method | 0.5547 | 0.5083 | 0.5478 to 0.5615 | 0.5014 to 0.5164 |
| women/random_to_bts_prior | IPW | 0.6803 | 0.6803 | 0.3485 to 1.0671 | 0.3630 to 1.0925 |
| women/random_to_bts_prior | SNIPW | 0.6797 | 0.6797 | 0.3512 to 1.0591 | 0.3627 to 1.0916 |
| women/random_to_bts_prior | Doubly robust | 0.6770 | 0.6988 | 0.3425 to 1.0590 | 0.3661 to 1.1052 |
| women/random_to_bts_prior | DR with shrinkage (λ = 100 / 100) | 0.6593 | 0.6542 | 0.4233 to 0.9169 | 0.4254 to 0.9283 |
