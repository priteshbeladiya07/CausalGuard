# CausalGuard

**Did the policy actually work, or did it just look like it did?**

CausalGuard is an off-policy evaluation and counterfactual verification engine, built as a web
application from the Round 1 abstract for the Perceptron Hackathon 2026 (IITB-Optiver AI
Innovation Lab, Problem 3, Theme 2).

It is two things in one codebase:

- **The project's site**: the problem, the approach, the architecture, the team, the milestones
  and a contact form, all rendered from the abstract's own content.
- **A working engine** behind four tools: a simulation lab, a multi-seed benchmark, a Γ
  sensitivity analysis and real-log evaluation. Every run is queued, saved to a database, and can
  be reopened, shared by link, exported or repeated on a fresh seed.

## Run it

Python 3.9 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

Open <http://127.0.0.1:5000>. The database, a signing key and two built-in logs for the
format/plumbing test are created on first start in `instance/`. There is no build step and nothing to
install for the front end.

What was tested, on which seeds, and what it showed is in [RESULTS.md](RESULTS.md).

To read the contact inbox, make yourself a team member. Either set the address before you
register:

```bash
cp .env.example .env               # then set CAUSALGUARD_ADMIN_EMAILS=you@example.com
```

or promote or create an account from the command line:

```bash
flask --app causalguard create-admin
```

## What is on the site

| Page | Address | What it does |
|---|---|---|
| Home | `/` | The question, plus a live check: a small lab run on a fresh seed, computed by the server as the page loads |
| Approach | `/approach` | The abstract, section by section, with links to where each part runs |
| Architecture | `/architecture` | The system diagram rebuilt in HTML; each stage links to its tool |
| Team | `/team` | Workstreams, milestones with today's status, risks |
| Simulation lab | `/lab` | One change or a closed loop with refits, scored against the exact counterfactual |
| Benchmark | `/benchmark` | Up to 200 seeds; RMSE, coverage with exact intervals, width, Spearman rank, error growth, the flag as a classifier, and a test of each claim |
| Γ sensitivity | `/sensitivity` | A planted confounder, a conservative Γ bound on how much hidden confounding the lift is guaranteed against, and a check against the truth |
| Real logs | `/real-logs` | Upload Open Bandit CSVs; estimate one policy from another's logs and cross-check. The two built-in logs are a format/plumbing test |
| Saved runs | `/runs` | Every run with its settings and seed; filter, search, open, repeat |
| Contact | `/contact` | Stored in the database; team members read it at `/team-inbox` |
| Account | `/account` | Name, password, account deletion |
| API reference | `/api-reference` | The JSON API the pages use |

Anyone can run the engine without an account; their runs are kept in the browser session and
move into their account when they create one. Uploading logs needs an account.

## How the code maps to the abstract

| In the abstract | In the code | On the site |
|---|---|---|
| Closed-loop synthetic world: drift, refit, exact truth | `engine/world.py`, `engine/policies.py`, `engine/simulation.py` | Simulation lab |
| Shared logged-data contract | `engine/pipeline.py` (`LoggedData`) | Every tool |
| Overlap diagnostics, reliability flag | `engine/diagnostics.py` | "Data quality and overlap gate" in every report |
| Naive, DM, IPW, SNIPW, DR, DR with shrinkage | `engine/estimators.py`, `engine/reward_model.py` | Every report |
| Bootstrap intervals, by row or by refit round | `engine/bootstrap.py` | Every estimate |
| Feedback-loop benchmark, evaluation plan, claim tested | `engine/benchmark.py`, `engine/validation.py` | Benchmark |
| Planted-confounder test, Γ bound | `engine/sensitivity.py` | Γ sensitivity |
| Open Bandit Dataset, cross-policy check | `engine/real_logs.py`, `scripts/run_open_bandit.py` | Real logs |
| The reported numbers | `scripts/run_validation.py` | [RESULTS.md](RESULTS.md) |
| Reproducible demo on a fresh seed | saved runs, `?from=<run>&fresh=1` | "Run again on a fresh seed" |

The engine package imports nothing from the web app, so it works from a notebook too:

```python
from causalguard.engine import params
from causalguard.engine.simulation import run_simulation

config, errors = params.validate("simulation", {"mode": "closed_loop", "seed": 7})
result = run_simulation(config)
for r in result["rounds"]:
    print(r["round"], r["verdict"]["headline"], r["diagnostics"]["flag"]["level"])
```

## Real Open Bandit Dataset

One script runs the cross-policy check the abstract describes, per campaign and in both directions
(log from bts and estimate random; log from random and estimate bts), and reports the estimate,
its error against the observed click rate and its bootstrap interval for IPW, SNIPW, DR and DR with
shrinkage.

The official 10,000-round sample that ZOZO publishes with obp (real rounds, small):

```bash
python scripts/run_open_bandit.py --download-sample data/open_bandit_dataset_small \
    --out results/open_bandit_sample.json --markdown results/open_bandit_sample.md
```

The full dataset (26.9 million rounds; a 413 MB download, 11.7 GB of CSV once unzipped; from
<https://research.zozo.com/data.html>):

```bash
python scripts/run_open_bandit.py --data-dir /path/to/open_bandit_dataset \
    --out results/open_bandit_full.json --markdown results/open_bandit_full.md
```

It checks every input before it reads a log, reads only the columns it needs, in chunks, never
holds a rounds-by-items matrix, and saves each campaign as it finishes: on the full dataset the whole
run took 12 minutes on 4 cores and peaked at 5.0 GB (`results/open_bandit_full.md`).
`--max-rows` keeps a uniform random sample of each log. From random's logs, bts is evaluated as its
average item mix over the logging week. `--bts-prior path/to/prior_bts.yaml` adds obp's replication
(the sampler frozen at the Beta parameters it started with); the file is obp's
`obp/policy/conf/prior_bts.yaml`, and `--download-sample DIR` fetches a copy to `DIR/prior_bts.yaml`.
A folder is described as ZOZO's official sample only when its files match the sample's checksums.

`scripts/crosscheck_obp.py` compares the estimators with obp's, number for number, on the same files.
It needs obp, which installs on Python 3.8 or 3.9:

```bash
python3.9 -m venv .venv-obp && .venv-obp/bin/pip install obp==0.5.5
.venv-obp/bin/python scripts/crosscheck_obp.py --data-dir data/open_bandit_dataset_small
```

The Real logs page takes the same campaign files by upload, up to 400,000 rows per file.

### The format/plumbing test

The two logs built into the site, and the files in `sample_data/`, are **synthetic** files in the
Open Bandit column layout. Running on them is a **format/plumbing test**: it shows that the layout
loads and flows through the gate, the estimators and the cross-policy check. It is labelled that
way in the interface and in every saved run, and it says nothing about ZOZO's data.

## Project layout

```
run.py                     start the development server
wsgi.py                    entry point for a WSGI server
causalguard/
  __init__.py              application factory
  config.py                settings, .env loading
  content.py               the abstract's text as data (team, milestones, pipeline, ...)
  db.py, schema.sql        SQLite access and schema
  security.py              API errors, CSRF, rate limits, response headers, identity
  jobs.py                  background queue: run the engine, record progress, save the run
  views.py                 page routes
  cli.py                   init-db, create-admin, purge-anonymous
  api/                     JSON API: accounts, runs and jobs, datasets, contact, admin
  engine/                  the estimation engine (NumPy, scikit-learn; no web imports)
    params.py              every setting: label, range, default, presets (forms and validation use it)
    validation.py          exact intervals, seed-level resampling, the flag scored as a classifier
  templates/               Jinja pages; tools/ holds the four tool pages
  static/
    css/                   tokens, base, components, pages
    js/lib/                fetch wrapper, DOM helpers, forms, job polling, toasts
    js/charts/             SVG charts: interval, line, bar, band, scatter
    js/report/             renders a saved run, one module per tool
    js/pages/              one small controller per page
    fonts/                 self-hosted Bitter and Fira Sans (SIL Open Font License)
tests/                     engine, API and page tests; tests/e2e drives a real browser
sample_data/               format/plumbing-test logs (synthetic) and a CSV template
scripts/
  run_open_bandit.py       the cross-policy check on the real dataset
  crosscheck_obp.py        the estimators against obp's, number for number
  run_validation.py        calibrate / report / figures: every number in RESULTS.md
  pilot_consistency_obp.py the search for the abstract's pilot numbers in obp's generator
  pilot_consistency_lab.py the same search in this simulator: by drift setting, then by seeds
  make_sample_data.py, build_fonts.py
results/                   saved results (JSON), figures, the Open Bandit report
RESULTS.md                 what was tested, old against new, and known limitations
docs/ARCHITECTURE.md       how the pieces fit, and why
```

## Configuration

Set these in the environment or in a `.env` file (see `.env.example`).

| Variable | Default | Purpose |
|---|---|---|
| `CAUSALGUARD_SECRET_KEY` | generated once, kept in `instance/secret_key` | Signs session cookies |
| `CAUSALGUARD_ADMIN_EMAILS` | none | Addresses that become team members on registration |
| `CAUSALGUARD_INSTANCE_DIR` | `./instance` | Database and uploaded logs |
| `CAUSALGUARD_HOST`, `CAUSALGUARD_PORT` | `127.0.0.1`, `5000` | Development server |
| `CAUSALGUARD_DEBUG` | `0` | Flask debug mode and reloader |
| `CAUSALGUARD_SECURE_COOKIES` | `0` | Set to `1` behind HTTPS |
| `CAUSALGUARD_JOB_WORKERS` | `2` | Engine runs worked on at once |
| `CAUSALGUARD_MAX_UPLOAD_MB` | `48` | Largest upload |

## Tests

```bash
pip install -r requirements-dev.txt
pytest                      # engine, API, pages and the saved results: about a minute
```

The tests in `tests/test_open_bandit.py` that run on ZOZO's real rounds are skipped until the sample
is on disk (`python scripts/run_open_bandit.py --download-sample data/open_bandit_dataset_small`, or
point `CAUSALGUARD_OBD_DIR` at a copy). `tests/test_real_logs_format_plumbing.py` is the
format/plumbing test on synthetic files.

The browser tests in `tests/e2e` start the app on a local port and drive it with headless
Chromium at desktop, tablet and phone widths. They are skipped unless Playwright is installed:

```bash
pip install playwright && playwright install chromium
pytest tests/e2e
```

## Putting it on a server

`wsgi.py` exposes the app for any WSGI server, for example `gunicorn --threads 8 wsgi:app`.

- **Run one server process** (threads are fine). The job queue and the rate limiter live inside
  the process. Progress is stored in the database, but a second process would not see the
  first one's queue limits, and a restart fails any run that was in progress.
- Serve it over HTTPS and set `CAUSALGUARD_SECURE_COOKIES=1` and your own `CAUSALGUARD_SECRET_KEY`.
- `flask --app causalguard purge-anonymous` deletes old runs from visitors who never registered.
- SQLite is a good fit for a demo or a team. The SQL is all in `db.py`, `jobs.py` and `api/`.

## What to know before relying on it

[RESULTS.md](RESULTS.md) has the evidence and the full list of known limitations. In short:

- **The estimators are implemented here, not called from `obp`**, and they return the same numbers:
  handed identical inputs on the real Open Bandit files, the largest difference from obp 0.5.5 over
  45 comparisons is 2e-18. Two things differ on purpose. IPW and DR cap weights at the square root
  of the number of logged rounds unless a threshold is set (obp's default is no cap). And DR with
  shrinkage picks its level by the same rule as obp (SLOPE) with a wider confidence band, so it can
  shrink where obp would not; on the Open Bandit files the two pick the same level.
- **The real-log path has been run on ZOZO's full Open Bandit Dataset** (26.9 million rounds), all
  three campaigns, both directions: the logged average is 24% to 43% off the observed click rate,
  doubly robust 0.8% to 6.8% off and inside sampling noise in 6 of 6 runs (RESULTS.md, section 1).
  It is one dataset and six runs; in one of them (Men, random → bts) every estimator is about 7% low
  under a green flag. The official 10,000-round sample is also run, and is too small to tell
  anything apart.
- **The synthetic world is this project's own**, in the spirit of obp's generator (logistic rewards,
  softmax logging policy) with drift, refit and a hidden feature added. Its numbers are not the
  pilot numbers quoted from the abstract (0.710, 0.126, 0.010). The gap is the drift setting and the
  draw of seeds, not library versions: at a drift of 0.76 instead of the default 0.6 this simulator's
  naive error is 0.127, and 20 of 100 blocks of 20 seeds land within 0.005 / 0.003 / 0.002 of the
  three pilot numbers (`scripts/pilot_consistency_lab.py`). obp's own generator does not give them in 252 configurations
  (`scripts/pilot_consistency_obp.py`); the pilot's script is not in this repository.
- **The reliability flag is a statement of odds about variance.** It reads two predicted standard
  errors, worked out from the effective sample size and the spread of the logged rewards before any
  estimate is read: IPW's (caution above 5%) and SNIPW's and DR's (unreliable above 4.25%), with
  thresholds chosen on calibration seeds. Its form was revised three times after looking at
  scoring runs; the numbers quoted for it come from seeds scored once. It does not see wrong
  propensities, a wrong reward model or hidden confounding.
- **The Γ analysis is a conservative bound, not a detector.** It bounds the self-normalized IPW
  estimate under an odds-ratio (marginal sensitivity) model, in the worst case. On data with no
  hidden confounder it still comes out near 1.15.
- **Intervals from the direct method and from DR with shrinkage leave out their bias** and cover the
  truth far less often than 95%.
- Developed on Python 3.13 with Flask 3.1, NumPy 2.5, pandas 3.1, scikit-learn 1.9 and SciPy 1.18.
  The test suite also passes on Python 3.9 with NumPy 1.22, pandas 1.5 and scikit-learn 1.0.2, the
  stack obp 0.5.5 installs.

## Fonts

Bitter and Fira Sans are bundled as subsetted WOFF files under the SIL Open Font License. The
licence texts are in `causalguard/static/fonts/`. `scripts/build_fonts.py` rebuilds them.
