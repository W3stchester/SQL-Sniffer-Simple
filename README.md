# SQL-Sniffer

[🇮🇷 مستندات فارسی](README.fa.md)

A local dashboard that scores SQL injection strings with a logistic regression model. It records detections in SQLite and shows recent events, hourly counts and model evaluation results. It does not execute SQL.

## Run locally

Use Python 3.11 and Node.js 22. Create a Python environment:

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

Both use `logs/monitor.log` by default. The simulator appends synthetic access records to the file; it makes no network requests. Simulated events have a `SQL-Sniffer-Simulator/1.0` user-agent prefix. Set a separate `DB_PATH` for the monitor and Flask when testing alongside a real log. The monitor scores nonempty URL parameter values and saves one event per inspected record. It skips records without values or a valid timestamp. It does not see request bodies, cookies, headers or data absent from combined access logs.

To use the previous local log path, run `python -m backend.monitor logs/access.log` and `python -m backend.simulate_traffic --log logs/access.log`. Supply `--from-start` to read existing entries once; by default the monitor starts at the end. Rotation by rename/recreate and observed truncation are followed on Windows and Unix. Monitor a given file with one process. The manual scanner records directly in SQLite and never feeds the monitor. Clearing history also ignores queued entries up to and including the second of the reset, using the timestamps from the input log.

Optional `.env` settings are shown in `.env.example`: `HOST`, `PORT`, and `MONITOR_LOG_PATH`. Relative paths resolve from the project root. `ACCESS_LOG_PATH` is a legacy alias for the monitor input. `DB_PATH` can select another local database. If Flask is not listening on local port `PORT`, set `SQL_SNIFFER_API_URL` for Vite. `FLASK_DEBUG` accepts `1` or `true`.

## Model and evaluation

The model shipped at `ml/artifacts/` is the existing baseline, reevaluated after removing overlap with both training and selection. Its historical test result is retained separately because it filtered training overlap only. See [dataset provenance](data/PROVENANCE.md) for what the updated evaluation measures and what cannot be concluded from these data.

```sh
python -m pip install -r requirements/training.txt
python -m ml.training.datasets
python -m ml.training.search --config ml/configs/search/example.jsonc
python -m ml.training.train --config ml/configs/train/robust.json
python -m ml.training.train --evaluate-only
```

- `ml.training.datasets` writes grouped train, validation and test splits plus counts and digests to `runtime/partitions/`.
- Quick test only reads training and selection data, reports invalid and failed trials separately, and writes a `best-config.json` ready for training. Its `average_precision` metric is average precision, not trapezoidal PR AUC. Historical configurations may still use the `pr_auc` alias.
- Training defaults to the robust configuration and writes a candidate bundle plus a report under `runtime/experiments/train*/`. It does not replace the active model. Use `--train-dataset`, `--selection-dataset` and `--eval-dataset` to select sources. `--evaluate-only --bundle PATH` evaluates a specific candidate, while checking the digests of its reference data.
- After reviewing a candidate, `python -m ml.training.train --activate PATH` atomically publishes the bundle to `runtime/models/active.joblib`. Flask and the monitor pick up the same bundle on their next operation. An older `ml/artifacts/active.joblib` still loads if the new location is empty. Load and activate only model files from sources you trust.
- The group-weighted evaluation metric counts one representative per normalized query, excludes groups with conflicting labels, and reports row-weighted and historical full-test results separately. The backend's API field named `confidence` is the **attack score**; it is not confidence in the displayed verdict. The attack type is a heuristic label.

After building the frontend, run `python -m tools.package_runtime` for a ZIP containing the dashboard, service, inference code, bundled model and runtime requirements. Training code, datasets, and experiment results stay outside the ZIP.

## Project layout

| Path | Contents |
| --- | --- |
| `backend/` | Flask API, SQLite, access log, monitor and simulator |
| `frontend/src/components/` | Dashboard panels in `dashboard/`, navigation and footer in `layout/`, shared controls in `ui.tsx` |
| `ml/runtime/` | Shared inference, text preparation and bundle loading |
| `ml/training/` | Dataset preparation, feature pipelines, search, training and evaluation |
| `ml/configs/` | Training defaults, a search example and historical presets |
| `ml/artifacts/` and `data/` | Bundled baseline and source datasets |
| `runtime/` | Local database, activated bundles and generated experiment outputs |
| `requirements/` | Separate Python dependencies for runtime and training |

## Verify

```sh
python -m unittest discover -s tests
npm test
npm run lint
npm run build
```

The Python tests use temporary databases and make no requests to a live service.

See the [presentation script](docs/PRESENT.md), [audit findings](docs/audit/findings.fa.md), and [implementation report](docs/audit/followup.fa.md). The original [first checkpoint](docs/check_point_1.md), [second checkpoint](docs/check_point_2.md), and [experiment results](ml/results/) are preserved for the thesis. The [research summary](docs/research/checkpoint-2.fa.md) explains how to read the historical results alongside the updated evaluation.
