# How CausalGuard is put together

This note is for whoever maintains the code next. It explains the shape of the system and the
reasons behind the choices that are not obvious from reading a single file.

## The request path

```
browser ── page request ──▶ views.py ──▶ Jinja template (+ a JSON block of page data)
   │
   └── fetch /api/... ──▶ api/*.py ──▶ db.py (SQLite)
                              │
                              └─ POST /api/runs ──▶ jobs.py ──▶ worker thread ──▶ engine/*
                                                                     │
                                                    progress + result written to SQLite
```

Pages are rendered on the server. Anything interactive is a small ES module that talks to the
JSON API. There is no bundler and no framework: `static/js` is served as written.

## The engine

`causalguard/engine` knows nothing about Flask. Each tool has one entry point that takes a
validated config dict and returns a plain dict that is stored as JSON:

| Tool | Entry point |
|---|---|
| Simulation lab | `simulation.run_simulation` |
| Benchmark | `benchmark.run_benchmark` |
| Γ sensitivity | `sensitivity.run_sensitivity` |
| Real logs | `real_logs.run_real_log` |

Real logs take a second route through the same pipeline: `fit_reward_model_rows` and
`evaluate_rows` reduce the reward model's predictions block by block, so a log with millions of
rounds and dozens of items never needs a rounds-by-items matrix. The synthetic world keeps the
matrix form (`fit_reward_model`, `evaluate_target`); a test checks the two give the same numbers.

All four share `pipeline.py`, which is the abstract's "one estimation pipeline":

```
LoggedData (x, a, r, p)  →  fit_reward_model  →  evaluate_target
                                                   ├─ diagnostics.overlap_diagnostics  (the gate and the flag)
                                                   ├─ estimators.build_terms           (per-round terms)
                                                   └─ bootstrap.bootstrap_estimators   (intervals)
```

Things worth knowing:

- **Estimators are per-round terms.** Each estimator is written as a column of per-round
  contributions (`build_terms`). The bootstrap draws a matrix of resample counts once and
  multiplies it by all the columns, so every estimator shares the same resamples and the lift
  intervals are paired.
- **Truth is computed, not simulated.** `Deployment.value_of` averages the known reward
  function over the logged contexts, so the "true counterfactual" has no sampling noise of its
  own.
- **Random streams are named.** `simulation.stream(seed, *tags)` gives every purpose (world
  structure, policy noise, each period's draws, cross-fitting, bootstrap) its own generator.
  Changing one setting does not reshuffle the randomness of the others, which keeps "same seed,
  same numbers" true as the code grows.
- **The naive number needs a second period.** For each round, the new policy is also run on the
  next period's drifted contexts. Its realised average there is the "after" in before/after.
- **The reliability flag's thresholds are calibrated constants** at the top of `diagnostics.py`.
  The flag reads two predicted relative standard errors: SNIPW's and DR's (the spread of the logged
  rewards over their mean, divided by the square root of the effective sample size) and IPW's (the
  same with the spread of the weights added). Read this way a level means the same for a small log
  and a large one, and for a common reward and a rare one. The two thresholds were chosen by
  `scripts/run_validation.py calibrate` on calibration seeds and are scored on other seeds; the
  comment above them records what was tried and why. Change them only by re-running that script:
  `tests/test_results_consistency.py` fails if the constants and `results/calibration.json` disagree.
- **Weights are capped at the square root of the log size** unless a threshold is set
  (`estimators.resolve_clip`). A fixed cap of 20 biased the doubly robust estimate in late refit
  rounds and pulled its interval's coverage under 90%; this rule was chosen on calibration seeds.
- **Resampling can respect refit rounds.** `bootstrap.block_count_chunks` offers four schemes and
  `pipeline.pooled_estimate` uses the one that fits a closed loop (rows resampled inside each
  round). Within a single round the plain bootstrap is already right, because the logging policy
  is fixed and known there.
- **Chosen on one set of seeds, scored on another.** `scripts/run_validation.py` keeps calibration
  seeds (20000 on) apart from reporting seeds (10000 on; 50000 on for the flag). Anything tuned
  must be tuned in its `calibrate` stage. That discipline held for every threshold value. It did
  not hold for the flag's form, which was revised after looking at scoring runs; the script's
  header and RESULTS.md, section 3, say which seeds became seen data that way, and a `--seeds`
  trial run now scores the flag on seeds of its own so that trying the code out cannot do it again.
- **The hidden feature is a coin flip.** With a bounded confounder, the distance between true
  and recorded propensities (the planted Γ) is finite and can be reported exactly.
- **Γ bounds.** With 0/1 rewards the extreme of the self-normalized estimate always splits
  between the zeros and the ones, so each bound is four weighted sums and a batch of bootstrap
  resamples is one matrix product (`SensitivityProblem.grid_bounds_many`). The general
  sort-and-scan solver is kept for non-binary rewards and is what the tests compare against.

## Settings: one definition, three uses

`engine/params.py` defines every setting once (label, help, type, range, default, group, and
which other setting makes it relevant). That definition is used to:

1. render the form (`templates/macros.html`),
2. validate in the browser (`static/js/pages/tool.js`),
3. validate on the server (`params.validate`), which is the one that counts.

To add a setting, add a `Param` and read `cfg["your_key"]` in the engine. To add a starting
point, add a preset; presets are validated when the module is imported.

## Jobs

Every engine run goes through `jobs.JobRunner`, a thread pool inside the web process.

- The API inserts a `jobs` row and returns its id; the browser polls `/api/jobs/<id>`.
- The worker writes stage, progress and a heartbeat to the row (at most four times a second).
- Cancelling sets a flag on the row; the engine checks it between seeds, rounds and resamples.
- On success the result is written to `runs` and the job row points at it.
- At start-up every unfinished job is marked failed (the queue cannot have survived). While
  running, a job silent for `JOB_STALE_SECONDS` is failed when someone polls it.

This is deliberately simple. Its limit is that it is one process: to scale out, replace
`JobRunner.submit` with a real queue and keep everything else.

## Ownership

A run belongs to a user, or to a visitor. Visitors are identified by a random token in their
signed session cookie (`security.visitor_token`). On registration or sign-in, the visitor's runs
are moved to the account (`api/accounts._start_session`). `security.owner_filter` returns the
right SQL condition for whoever is asking, and `api/runs.find_run` treats "not yours and not
shared" exactly like "does not exist".

## Security

- **CSRF**: every non-GET API call must echo the session's token in `X-CSRF-Token`.
- **Content Security Policy**: scripts, styles, fonts and images from this origin only. That
  is why templates contain no inline scripts or `style` attributes, and why charts set colours
  through attributes and the CSSOM.
- **Passwords**: PBKDF2-SHA256 through Werkzeug. A dummy hash is checked when the email is
  unknown so both failures take the same time and return the same message.
- **Uploads**: parsed with pandas into arrays and stored as `.npz`; the uploaded file itself is
  never kept or served.
- **Rate limits**: an in-memory sliding window per client on sign-in, registration, contact,
  uploads and runs.
- **Output**: Jinja escapes by default; the browser code builds DOM nodes with `textContent`.

## The front end

- `css/tokens.css` holds every colour, size and space. The palette follows the abstract's own
  diagram (blue pipeline, green evaluation, dashed amber stretch goals) plus one highlighter
  yellow, which is reserved for what the engine flags.
- `js/charts` draws SVG at the container's pixel width and redraws on resize. Every chart has
  a tooltip on hover and on keyboard focus, and a "Show as table" twin.
- `js/report/index.js` renders any saved run. The tool pages and `/runs/<slug>` both call it, so
  a report looks the same wherever it is opened.

## Changing the content

The abstract's text lives in `causalguard/content.py`. Milestone status is computed from the
dates there and today's date.
