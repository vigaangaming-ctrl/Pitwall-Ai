# PitWall AI Frontend

The frontend is a Next.js dashboard for exploring completed Formula 1 sessions and comparing proposed tyre and pit-stop strategies against a selected driver's race benchmark.

## Requirements

- Node.js and npm
- The PitWall AI FastAPI backend running at `http://localhost:8000`
- Cached or downloadable FastF1 session data for the selected race

## Run Locally

From this directory:

```powershell
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

Start the backend separately from the repository root:

```powershell
.\venv\Scripts\Activate.ps1
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

The backend URL defaults to `http://localhost:8000`. To use another address, set `NEXT_PUBLIC_BACKEND_URL` in `.env.local` before starting Next.js.

## Dashboard

The strategy console supports:

- staging a season, Grand Prix, and benchmark driver, then loading them with **LOAD SESSION**
- viewing circuit length, race distance, weather, flags, and the executed strategy
- initializing the strategy deck from the selected driver's actual starting tyre and pit-stop plan
- selecting a starting compound and configuring ordered pit stops
- comparing stints by compound, lap range, distance, and estimated tyre life
- simulating a strategy and viewing its time delta against the driver's race time
- comparing the official and simulated classifications around the selected driver
- receiving live race alerts through the backend WebSocket feed

Changing the year, Grand Prix, or driver stages a selection; it does not replace the active session. **LOAD SESSION** fetches the session context, weather, official classification, and selected driver's actual strategy together. The dashboard only commits that session after the response is validated. If telemetry is unavailable or incomplete, the previous session is cleared and a load error is shown.

The classification impact view keeps the official order separate from the simulated order. It recalculates the selected driver's finish time from their actual time and the strategy delta, then compares the updated time against the other classified drivers.

## Commands

```powershell
npm run lint
npm run build
```

The project-wide setup and API documentation is in the [repository README](../README.md).