# SQL-Sniffer

[🇮🇷 مستندات فارسی](README.fa.md)

A local dashboard that scores SQL injection strings with a logistic regression model. It records detections in SQLite and shows recent events, hourly counts and model evaluation results. It does not execute SQL.

## Run locally

Use Python 3.11 and Node.js 22. Run the commands below from the repository root. Create a Python environment:

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Unix or `.\.venv\Scripts\Activate.ps1` in PowerShell. You can also run the interpreter inside the environment directly.

```sh
python -m pip install -r requirements/runtime.txt
npm run setup
python -m backend.app
```

In a second terminal, run `npm run dev` and open the URL printed by Vite (normally port 3000). Vite dev and preview proxy the API to Flask on port 5000 by default. `GET /api/health` returns 503 when the service cannot load a compatible model.

To serve the built dashboard and API from the same process, run `npm run build` and open Flask (normally port 5000). This is also the WSGI entry point: `backend.app:app`. For a reverse proxy under a URL prefix, serve the dashboard from a trailing-slash URL and strip that prefix before forwarding. `npm run preview` serves the build for local testing and still needs the Flask service for the API.

## Test the monitor

Run these in separate terminals, starting with the monitor:

```sh
python -m backend.monitor
python -m backend.simulate_traffic 60 0.35 --seed 42
```

Both use `logs/monitor.log` by default. The simulator appends synthetic access records without making network requests and marks them with a `SQL-Sniffer-Simulator/1.0` user-agent prefix. For an isolated demo, set the same test `DB_PATH` in both Flask and the monitor. The monitor scores nonempty URL parameter values and saves one event per inspected record. It skips records without values or a valid timestamp. Request bodies, cookies, and headers are outside the scoring input; a user agent from the log is retained as event metadata.

To use the previous local log path, run `python -m backend.monitor logs/access.log` and `python -m backend.simulate_traffic --log logs/access.log`. Supply `--from-start` to read existing entries once; by default the monitor starts at the end. Rotation by rename/recreate and observed truncation are followed on Windows and Unix. Monitor a given file with one process. The manual scanner records directly in SQLite and never feeds the monitor. Clearing history also ignores queued entries up to and including the second of the reset, using the timestamps from the input log.

See `.env.example` for the default `HOST` (`127.0.0.1`), `PORT` (`5000`) and `MONITOR_LOG_PATH` (`logs/monitor.log`). Additional options: `ACCESS_LOG_PATH` is the fallback when `MONITOR_LOG_PATH` is unset, `DB_PATH` overrides `runtime/sql-sniffer.db`, `SQL_SNIFFER_API_URL` overrides the Vite proxy target, and `FLASK_DEBUG` accepts `1` or `true`. Relative database and monitor paths set through the environment resolve from the project root; explicit CLI paths are relative to the working directory.

## Model and evaluation

The model shipped at `ml/artifacts/` is the existing baseline, reevaluated after removing overlap with both training and selection. Its historical test result is retained separately because it filtered training overlap only. See [dataset provenance](data/PROVENANCE.md) for what the updated evaluation measures and what cannot be concluded from these data.

```sh
python -m pip install -r requirements/training.txt
python -m ml.training.datasets
python -m ml.training.search --config ml/configs/search/example.jsonc
python -m ml.training.train --config ml/configs/train/robust.json
python -m ml.training.train --evaluate-only
```

- Running `ml.training.datasets` is optional. It exports grouped snapshots as `train.csv`, `validation.csv`, `test.csv` and `manifest.json` in `runtime/partitions/`. Training and search read the configured source CSVs and prepare data themselves.
- Search reads training data and, if enabled, selection data. In `runtime/experiments/qt*/`, it writes the effective config, results CSV, and metrics. If a trial ranks, it also writes a training-ready `best-config.json`. Invalid and failed trials are counted separately. `average_precision` (legacy name: `pr_auc`) measures average precision.
- Training defaults to the robust configuration and writes a candidate bundle and report under `runtime/experiments/train*/`. It does not replace the active model. Use `--train-dataset`, `--selection-dataset` and `--eval-dataset` to select sources. `--evaluate-only` uses the active or bundled baseline model; add `--bundle PATH` to evaluate a specific candidate. Evaluation checks the recorded digests of reference training and selection data when available and writes `runtime/experiments/test*/metrics.json`.
- After reviewing a candidate, `python -m ml.training.train --activate PATH` atomically publishes the bundle to `runtime/models/active.joblib`. Flask and the monitor pick up the same bundle on their next operation. An older `ml/artifacts/active.joblib` still loads if the new location is empty. Load and activate only model files from sources you trust.
- The group-weighted evaluation counts one representative per normalized query and excludes groups with conflicting labels. The bundled report distinguishes the full test, the filtered row-weighted test, the grouped test, and the historical test filtered against training only. In the API, `confidence` is the **attack score**, and the attack type is a heuristic label.

After building the frontend, run `python -m tools.package_runtime` to write `runtime/sql-sniffer-runtime.zip` (or use `--output PATH`). It contains the built dashboard, service, inference code, bundled baseline and runtime requirements list. Training code, datasets, experiment results and local active models stay outside the ZIP.

## Project layout

| Path | Contents |
| --- | --- |
| `backend/` | Flask API, SQLite, access log, monitor and simulator |
| `frontend/src/components/` | Dashboard panels in `dashboard/`, navigation and footer in `layout/`, shared controls in `ui.tsx` |
| `ml/runtime/` | Shared inference, text preparation and bundle loading |
| `ml/training/` | Dataset preparation, feature pipelines, search, training and evaluation |
| `ml/configs/` | Training defaults, a search example and historical presets |
| `ml/artifacts/` and `data/` | Bundled baseline and source datasets |
| `ml/results/` | Four historical search runs preserved for the thesis |
| `runtime/` | Local database, activated bundles and new experiment outputs |
| `requirements/` | Separate Python dependencies for runtime and training |

## Verify

```sh
python -m unittest discover -s tests
npm test
npm run lint
npm run build
```

Install the training requirements before running the Python tests. They use temporary databases and make no requests to a live service. `npm run lint` checks TypeScript types.

See the [presentation and command reference](docs/PRESENT.md), [historical audit](docs/audit/findings.fa.md), and [implementation report](docs/audit/followup.fa.md). The original [first checkpoint](docs/check_point_1.md), [second checkpoint](docs/check_point_2.md), and [experiment results](ml/results/) are preserved for the thesis. The [research summary](docs/research/checkpoint-2.fa.md) explains how to read the historical results alongside the updated evaluation.
