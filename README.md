# Pitwall AI

**An interactive counterfactual Formula 1 race-strategy simulator that lets you test a pit-wall call against a real race.**

Pitwall AI loads historical race sessions, lets you alter a driver's tyre and pit-stop plan, and compares the simulated outcome with that driver's actual race benchmark. It pairs a FastAPI backend with a Next.js workbench for strategy building, race telemetry, classification impact, and generated pitwall radio.

> Independent, unofficial fan project. Not affiliated with, endorsed by, or connected to Formula 1, the FIA, or any Formula 1 team. No official series or team logos are used.

## What it does

- Loads historical race sessions and driver classifications from FastF1 data.
- Reconstructs the selected driver's executed strategy as a benchmark.
- Simulates alternative compounds and pit-stop timing, including track-status-dependent pit-loss discounts.
- Shows the predicted time delta, position distribution, cumulative telemetry, traffic metrics, and radio-style commentary.
- Supports shareable strategy links for replaying a setup.

## Architecture

```text
Next.js frontend  ── HTTP / WebSocket ──>  FastAPI backend
                                             │
                              Supabase session cache (first)
                                             │
                                      Race-data pipeline
                                             │
                                   FastF1 session/cache
                                             │
                               Calibrated strategy engine
```

- **Frontend:** Next.js, React, TypeScript, and Tailwind CSS in `frontend/`.
- **API and orchestration:** FastAPI routes and session loading in `backend/`.
- **Session cache:** pre-ingested race models in Supabase, with FastF1 as the local/cache-miss fallback.
- **Race-data pipeline and models:** FastF1 parsing, calibration, simulation, and tyre configuration in `engine/`.
- **Validation:** regression tests in `tests/`; cached multi-race backtest and published scorecards in `scripts/` and `reports/`.

## Modeling highlights

- **Residual anchoring** ties the strategy comparison to observed race pace rather than treating nominal lap-time predictions as absolute truth.
- **Huber session-level calibration** reduces sensitivity to anomalous laps while fitting the race's physics parameters.
- **Track-status-aware pit windows** account for SC, VSC, and Red Flag discounts and bunching effects.
- **Traffic and racecraft modeling** represents a 19-car field, DRS, dirty air, and passing constraints.
- **250-run Monte Carlo estimates** provide position distributions and P10–P90 uncertainty bands.
- **Historical rivals:** rival cars follow their historical race strategies; the selected driver's plan is the counterfactual.

## Verified validation snapshot

| Measure | Result | Scope |
|---|---:|---|
| Zero-Delta Identity | **0.00s max error** | 53/53 classified finishers across the cached quick suite |
| Sanity Guardrails | **9/9 passed** | Wet tyres on a dry track, tyre-cliff behavior, and SC pit-loss discount |
| Blind clean-lap pace | **0.364 s/lap MAE** | Clean-lap measure across scored dry Bahrain drivers |
| Incident-clean dry race time | **8.98s MAE** | Bahrain full-race MAE excluding verified major pit incidents |

These are verification results, not a claim that every prediction passes the backtest thresholds. In the latest quick suite, full-race Dry LODO MAE was **17.22s**, Mixed/SC MAE was **75.42s**, and position accuracy was **26.4%**. The clean-pace LODO comparison excludes deliberate midfield backing-up trains (for example, 2025 Monaco) and sector-level rain-crossover gambles (for example, 2025 Silverstone); those cases remain limitations rather than hidden successes.

The full scorecard, including per-race results, worst performers, and incident notes, is available in [`reports/backtest_scorecard.md`](reports/backtest_scorecard.md) and [`reports/backtest_scorecard.json`](reports/backtest_scorecard.json).

## Quick local setup

### Requirements

- Python 3.11 or newer
- Node.js and npm
- FastF1 race data available online on first load, or in the local FastF1 cache

### Start the FastAPI backend

From the repository root, create and activate a virtual environment, install the project's Python dependencies, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

The API health endpoint is `http://127.0.0.1:8000/api/health`.

### Pre-ingest race sessions to Supabase

Apply [`supabase_migration.sql`](supabase_migration.sql) to the Supabase project, then set `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` in the repository `.env` file. `SUPABASE_KEY` is accepted as a fallback for existing deployments.

Upload one race or every completed race session present in the local `f1_cache/`:

```powershell
python scripts\ingest_to_supabase.py --year 2024 --race "Bahrain Grand Prix"
python scripts\ingest_to_supabase.py --from-cache
```

Ingestion loads race laps and weather without car or position telemetry. Session reads and race listings use Supabase first, then fall back to FastF1 when a session has not been ingested.

### Start the Next.js frontend

In another terminal:

```powershell
cd frontend
npm install
Copy-Item .env.example .env.local
npm run dev
```

Open `http://localhost:3000`. If your local setup uses a different backend URL, change `NEXT_PUBLIC_BACKEND_URL` in `.env.local`; never commit secrets or `.env.local`.

### Run validation

From the repository root:

```powershell
python -m pytest
.\.venv\Scripts\python.exe scripts\backtest_accuracy.py --quick
```

The backtest scorecard is written to `reports/backtest_scorecard.md` and `reports/backtest_scorecard.json`. It can report `FAIL` when its race-time or position thresholds are not met; consult the published scorecard for the measured outcome.

## Project structure

```text
backend/       FastAPI app, session endpoints, and radio synthesis
engine/        Race-data pipeline, calibration, simulation, tyre model
frontend/      Next.js application and strategy workbench
reports/       Verified backtest scorecards
scripts/       Backtest runner and analysis utilities
tests/         Backend and modeling regression tests
```

## Data and limitations

Historical session availability depends on FastF1 and its cache. A cold session load may require network access. The current blind leave-one-driver-out (LODO) backtest estimates clean pace without providing rival timing streams to the Step 4 traffic engine, so it does not measure full-traffic counterfactual accuracy. Its aggregate metrics should be read alongside per-race results and incident notes.

## License and affiliation

This is an unofficial fan-built project for educational and portfolio use. It is not affiliated with or endorsed by Formula 1, the FIA, or any Formula 1 team. Formula 1 and team names are used only to identify racing data and are trademarks of their respective owners.
