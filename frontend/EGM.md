# RoadGuard AI Frontend

## Overview
Zero-CDN static Light-Mode Web UI (`frontend/`) implementing a 4-step crash report triage wizard, one-click quick demo submissions, semantic severity cards, animated class probability bars, top-5 risk-factor chips, and live API telemetry polling.

## Interface
- `[frontend/index.html]` — Single-page shell with sticky topbar (`#health-pill`, `#stats-pill`, `/docs` link), dismissible `#error-banner`, `#view-home`, `#view-form`, `#view-result`, and `#team-list` footer; loads `/static/styles.css` and `/static/app.js`.
- `[frontend/app.js:STEP_CONFIG]` — 4-step field schema (`Time & Location`, `Driver & Vehicle`, `Road & Weather`, `Crash Details`) matching the 23 fields of `CrashReportInput`.
- `[frontend/app.js:SEVERITY_META]` — Semantic severity metadata keyed by class `0`, `1`, `2` (`SLIGHT INJURY`, `SERIOUS INJURY`, `FATAL INJURY`).
- `[frontend/app.js:initApp]` — Hydrates `/health`, `/api/v1/options`, and `/api/v1/stats` concurrently via `Promise.allSettled` on `DOMContentLoaded`.
- `[frontend/app.js:submitPrediction]` — Posts `state.formData` or a demo preset to `POST /api/v1/predict`, renders `#view-result`, and triggers `refreshStats()`.
- `[frontend/app.js:renderWizardStep]` — Renders dynamic `<select>` and `<input type="range">` controls and Back/Next/Submit navigation state.
- `[frontend/app.js:renderResult]` — Updates `#result-card`, animated `#prob-bars`, `#risk-factors` chips, and `#submitted-inputs-body` table.

## Invariants
- All dynamic text (dropdown options, API error details, risk factors, submitted values, team names) is inserted exclusively via `textContent` and `replaceChildren` (never `innerHTML`).
- Quick demo and wizard start controls remain disabled or guarded if `/api/v1/options` fails to load (`state.options` / `state.demoPresets`).
- Every form control in `STEP_CONFIG` maps 1:1 to a `CrashReportInput` field expected by `POST /api/v1/predict`.

## Side Effects
- Executes HTTP `fetch` calls to `/health`, `/api/v1/options`, `/api/v1/stats`, and `POST /api/v1/predict`.
- Mutates DOM nodes and `window.scrollTo` view state in the browser.

## Verification
- Run: `node --check frontend/app.js` and `.venv\Scripts\python.exe -m pytest -q`
