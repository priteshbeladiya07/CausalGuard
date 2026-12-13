# Format/plumbing-test logs

These files are **synthetic**. They are not ZOZO's Open Bandit Dataset.

They exist for one job: a **format/plumbing test**. Uploading them shows that a file in the
Open Bandit column layout is read into the logged-data contract and flows through the gate,
the estimators and the cross-policy check. A pass says the plumbing works. It says nothing
about how the estimators behave on real logs.

| File | What it is |
|---|---|
| `plumbing_test_bts_like_obd_layout.csv` | 5,000 simulated rounds from a policy that favours items it believes are good, in Open Bandit column layout |
| `plumbing_test_random_obd_layout.csv` | 5,000 simulated rounds from a uniform random policy on the same simulated shoppers |
| `contract_template.csv` | The minimal "contract" layout: `action`, `reward`, `pscore`, optional `position` and `x_*` context columns |

Regenerate them with `python scripts/make_sample_data.py`.

For the real dataset, see "Real Open Bandit Dataset" in the top-level README:
`python scripts/run_open_bandit.py --download-sample data/open_bandit_dataset_small` runs the
official 10,000-round sample, and `--data-dir` runs the full download.
