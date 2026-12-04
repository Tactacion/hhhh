# Synovia V2 - AI Brain Surgery Simulation

Synovia shows a 3D brain made of 61 pre-built structure meshes in the browser and simulates a resection at the point that is clicked. The FastAPI backend runs a small finite-difference elasticity solve around the click and puts Monte Carlo bounds and a 12-month recovery curve on the result. It also asks an LLM (Kimi K2 Turbo) for the clinical write-up and streams everything back over one WebSocket.

Built at **HackPrinceton 2025**.

![Overview: the browser talks to one FastAPI process that serves the pre-built meshes in stl/, saves uploads and calls the Kimi API, and the scripts are a separate offline pipeline](docs/figures/overview.svg)

*Figure 1 - the running app (top) and the offline scripts (bottom). The backend serves the meshes already in `stl/`. An uploaded scan is saved but not processed, and the app does not call the scripts.*

## Setup & Run

The meshes are in Git LFS (`.gitattributes` tracks `*.stl`). Install git-lfs before cloning or run `git lfs pull` afterwards, otherwise `stl/` holds small pointer files instead of meshes.

Backend:

```bash
cd ml-backend
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install openai            # imported by gemini_service.py, not in requirements.txt

cp .env.example .env          # then put your Kimi API key in KIMI_API_KEY

uvicorn main:app --reload --host 0.0.0.0 --port 8001
```

`python run.py` starts the same server (`main:app` on `0.0.0.0:8001` with reload).

Frontend:

```bash
cd frontend
npm install --legacy-peer-deps
npm run dev
```

The app is on http://localhost:5173 (from the original README, `vite.config.ts` sets no port). `/` is a landing page and the simulator is at `/NeuroSim`.

These commands come from the original README, `ml-backend/run.py` and `frontend/package.json`. They were not re-run for this write-up. The `pip install openai` line is added from reading the imports.

| Variable | File | Read by | What it is |
|----------|------|---------|------------|
| `KIMI_API_KEY` | `ml-backend/.env` | `gemini_service.py` (when it is imported) | API key for the Kimi endpoint at `https://api.moonshot.ai/v1` |
| `VITE_API_BASE_URL` | `frontend/.env` | `api.ts`, `useWebSocketFEA.ts`, `STLViewer.tsx` | optional, defaults to `http://localhost:8001/api` |

`ml-backend/.env.example` also lists `GEMINI_API_KEY` and `CORS_ORIGINS`. The current code does not read them. `frontend/.env.example` sets port 8000 while the backend runs on 8001, so either skip `frontend/.env` or change the port in it.

## How It Works

![One click splits into two branches inside websocket_fea(): the FDM solve feeds the mesh deformation, the bounds and the recovery curve, and the LLM analysis is built from the click payload only](docs/figures/how-it-works.svg)

*Figure 2 - what one click sets off. The solver result drives the mesh, the bounds and the recovery curve. The LLM prompt is built from the click payload (region, hemisphere, age, procedure, reason and the click point), not from the solver output.*

1. `/NeuroSim` opens on a drop zone. A dropped `.nii` or `.nii.gz` is POSTed to `/api/upload`, which saves it under `uploads/<case_id>/` and returns the id. "Use IXI648 sample scan" skips the upload. Either way the page plays an 8-line boot animation on a timer and then shows the meshes from `stl/`.
2. The page asks `GET /api/stl/{case_id}` right away and then every 2 s until the list is not empty, then loads the files with three.js `STLLoader` - 20 at first, 10 more every 500 ms.
3. A click on a mesh opens a WebSocket to `/ws/fea/{case_id}` and sends one JSON message. `coordinates` is the hit point on the mesh, age and procedure come from the bottom dock, and the other values are fixed in `useWebSocketFEA.ts`:

```
{"structure_name": "Left hippocampus proper", "structure_label": 0,
 "stl_filename": "Left hippocampus proper.stl", "coordinates": {"x": ..., "y": ..., "z": ...},
 "patient_age": 45, "procedure_type": "tumor resection", "volume_to_remove": "variable",
 "reason": "low-grade glioma", "removal_radius": 0.18}
```

4. The backend answers on the same socket, in this order:
   - `solver_start`
   - `displacement_field` - the 12x12x12x3 displacement grid, the peak stress and the uncertainty block
   - `clinical_text` (up to 5) - `removalSummary`, `neurologicalDeficits`, `surgicalApproach`, `risks` and `recoveryPrognosis` from the LLM, 60 ms apart
   - `clinical_text` x2 - `uncertainty` and `recoveryCurve`
   - `complete` - the whole analysis in one object
5. The viewer moves every vertex of the clicked mesh by the trilinearly interpolated displacement (times 80000) over 1.5 s. The side panel fills its three tabs (clinical, uncertainty, recovery) as the sections arrive.

The parts behind that:

- FDM solver (`fdm_solver.py`) - Navier-Lame linear elasticity, E = 2000 Pa and nu = 0.45, on a 12x12x12 grid over [-1, 1]^3 (5184 unknowns). Boundary nodes are pinned to zero, interior nodes inside the removal radius get an inward radial load of `(1 - d/r) * 0.4 * E`, and `scipy.sparse.linalg.spsolve` solves the system. Von Mises stress comes from the displacement gradients
- click to grid - the click point is divided by 90 (`BRAIN_HALF_EXTENT`, in mm) and clamped to [-1, 1]
- stress shown - the solver's peak von Mises stress in kPa times 800 (`STRESS_SCALE`). Under 0.05 it is replaced by `max(0.3, 2.5 * (1 - 0.6 * dist))`, where `dist` is the distance from the grid center
- bounds (`monte_carlo_stress_bounds()` in `uncertainty.py`) - 40 samples of E (std 20%), nu (std 0.03) and radius (std 15%) go through a closed-form stress estimate and are rescaled so their mean is the solver's stress. It reports mean, std, 5th and 95th percentile and a Chebyshev bound that the confidence number is derived from
- recovery curve (`recovery_curve()`) - 13 monthly points (0 to 12): exponential stress decay with a 2-month time constant, a logistic recovery curve and a Gaussian plasticity bump. The last two are scaled by an age factor, and structure names with motor, frontal, temporal and similar words start from a larger deficit
- LLM (`gemini_service.py`) - one chat completion to `kimi-k2-turbo-preview` at `https://api.moonshot.ai/v1` through the `openai` client, temperature 0.3, asked for a fixed JSON schema. Two attempts with a 30 s timeout, then a canned analysis from `_fallback()`
- no-fly zones - 10 spheres (Broca, Wernicke, motor cortex, brainstem, ...) from `/api/no-fly-zones`. With the overlay on, the last click (divided by 90 like the solver input) goes to `/api/proximity-check`: clearance under 0.35 is a warning, under 0.10 critical, below 0 a breach. With audio on, `audio.ts` turns the clearance into Geiger-style clicks and a breach into a steady tone (Web Audio, no sound files)
- viewer (`STLViewer.tsx`) - a react-three-fiber canvas with a Fresnel-rim shader per mesh (`FresnelMaterial.ts`), bloom and orbit controls. In `NeuroSimPage.tsx`, Ctrl/Cmd+X toggles x-ray, Ctrl/Cmd+N the no-fly zones and Esc closes the panel
- lock - when the confidence number is under 40 the panel shows "Scalpel Locked" and the Re-run button is disabled

## API Endpoints

All in `ml-backend/main.py`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/upload` | Upload `.nii` / `.nii.gz` files, saved under `uploads/<case_id>/`. Returns the `case_id` |
| `GET` | `/api/stl/{case_id}` | List all STL files (currently the contents of `stl/` for every case id) |
| `GET` | `/api/stl/{case_id}/{filename}` | Download a specific STL mesh |
| `WS` | `/ws/fea/{case_id}` | The click pipeline above: solver, bounds, LLM, recovery curve |
| `GET` | `/api/no-fly-zones` | The 10 no-fly zones with center, radius and severity |
| `POST` | `/api/proximity-check` | `{x, y, z}` in normalized coordinates -> zones within 0.35, with alert level |
| `POST` | `/api/fea` | Earlier REST version of the structure analysis: LLM call, stress taken from its severity label |
| `POST` | `/api/simulate` | LLM analysis for a `SurgeryRequest` body |
| `POST` | `/api/what-if` | Recovery curves and bounds for up to 3 structure names (no page calls it yet) |
| `POST` | `/api/segment` | Compatibility endpoint: reports whether `stl/<case_id>/` has files |
| `GET` | `/api/health` | Health check (returns a fixed status dict) |
| `GET` | `/`, `/api` | Service status and an endpoint index |

## What's In The Repo

```
frontend/                     React + three.js UI (Vite)
  src/pages/                  LandingPage, NeuroSimPage (the simulator), STLViewerPage
  src/components/             STLViewer, NoFlyZones, RecoveryChart, ...
  src/hooks/                  useWebSocketFEA drives the simulator page
  src/shaders/                FresnelMaterial.ts - the mesh shader
  src/utils/                  api.ts (axios calls), audio.ts (proximity sounds)
  public/                     fonts, assets/brain-sim.gif (landing page animation, 17.6 MB)
ml-backend/                   FastAPI server (active backend)
  main.py                     all routes and the WebSocket handler
  fdm_solver.py               finite-difference elasticity solver
  uncertainty.py              Monte Carlo bounds and the recovery curve
  gemini_service.py           LLM call (Kimi K2 Turbo) and its fallback
  segmentation_service.py     NIfTI -> STL helper, not called by any route yet
  run.py                      starts uvicorn on port 8001
scripts/                      data processing utilities, run by hand
  segment.py                  MRI -> brain region segmentation
  generate_meshes.py          NIfTI -> STL mesh conversion
  visualize.py                quick 3D mesh preview (2 views)
  visualize_full.py           full 3D visualizer (4 views)
stl/                          61 pre-generated brain structure meshes (Git LFS) - what the app shows
3d_meshes/                    11 simplified region meshes (Git LFS)
segmented_regions/            intermediate NIfTI segmentation files and segmentation_report.txt
IXI648-Guys-1107-T1.nii.gz    sample MRI scan
mni152.nii.gz                 MNI152 brain template (no code in the repo reads it)
brain_3d_visualization.png    matplotlib preview of the region meshes
docs/figures/                 the two diagrams in this README
```

`frontend/src` also holds the earlier REST-based viewer (`STLViewerPage` at `/stl-viewer`, `useSTLViewer`, `POST /api/fea`) and a few components that the current pages do not import.

## Pre-Generated Data

The `stl/` directory contains 61 pre-segmented brain structures. The original README says they come from the included IXI648 sample scan. The app loads these as they are, so there is no need to run segmentation for the demo.

The scripts are the offline route from a scan to meshes:

```
IXI648-Guys-1107-T1.nii.gz -> segment.py -> segmented_regions/ -> generate_meshes.py -> 3d_meshes/ -> visualize.py -> brain_3d_visualization.png
```

- `segment.py` - looks for a SynthSeg checkout in `scripts/SynthSeg/`, runs `SynthSeg_predict.py --parc`, and falls back to ANTsPyNet `deep_atropos` if that fails. Then it writes one binary mask per label plus `segmentation_report.txt`
- `generate_meshes.py` - marching cubes at level 0.5 on every mask except CSF (masks under 100 voxels are skipped), one STL per region into `3d_meshes/`, a `combined_brain_mesh.stl` and a 4-view matplotlib render
- `visualize.py` / `visualize_full.py` - re-render the meshes in `3d_meshes/` to the same PNG. The quick one leaves out CSF, decimates meshes over 50,000 vertices and draws 2 views

```bash
python scripts/segment.py          # Segment MRI -> NIfTI regions
python scripts/generate_meshes.py  # Convert NIfTI -> STL meshes
```

Both commands are from the original README. The scripts write to `segmented_regions/` and `3d_meshes/`, not to `stl/`.

![Two matplotlib views (isometric and top) of the brain region meshes, titled 3D Brain Region Segmentation](brain_3d_visualization.png)

*Figure 3 - `brain_3d_visualization.png` as committed, in the two-view layout of `scripts/visualize.py` (isometric and top view of the region meshes).*

## Stack

| Layer | Tech |
|-------|------|
| Frontend | React 19 + TypeScript + Three.js + React Three Fiber + TailwindCSS, Framer Motion, axios |
| Backend | FastAPI (Python 3.10+ per the original README) + NumPy/SciPy solver + Kimi K2 Turbo through the `openai` client |
| Segmentation (scripts only) | SynthSeg or ANTsPyNet + nibabel + scikit-image + trimesh |
| State | React hooks (`zustand` is in `package.json`, the current pages do not import it) |
| Build | Vite 7 |

## Optimizations Worth Doing Next (not done here)

No code was changed for this write-up. These are the ideas that came up while reading.

- `ml-backend/fdm_solver.py` `solve_fdm_elasticity()` - the stiffness matrix depends only on `(grid_size, E, nu)`, and the WebSocket path always calls it with 12, 2000 and 0.45, so every click assembles and factorizes the same 5184x5184 sparse matrix. Only the force vector changes with the click. Factorize once with `scipy.sparse.linalg.splu`, keep it per `(grid_size, E, nu)`, and a click is only the two triangular solves. Not done because `splu(...).solve` can differ from `spsolve` in the last float digits, the cache has to be safe for the thread pool the solve runs in, and it is more than a small edit.
- `ml-backend/main.py` `websocket_fea()` - the LLM call starts after the solver, the Monte Carlo step and the `displacement_field` send, and its prompt uses none of their output. Submit `analyze_brain_removal` to the executor right after the payload is parsed and await it after the field is sent. The wait for the first clinical card drops by the solver time. Not done because it changes the log order and what happens when the solver throws (the LLM request would already be out).
- `frontend/src/components/STLViewer.tsx` `STLMesh` - for the 1.5 s deform animation every frame writes every vertex with `setXYZ` and then calls `computeVertexNormals()`, so O(V) JavaScript work per frame (the largest file in `stl/` is 20.3 MB by its LFS pointer). Put the target positions in a second attribute once and blend in the vertex shader with one uniform, which makes the per-frame CPU work O(1). It is TSX, so it could not be checked here, and the Fresnel shader would need the blend added.
- `stl/` and `STLViewer.tsx` - every page load requests all 61 meshes, 357.7 MB by the sizes in the LFS pointers, served uncompressed (`FileResponse`). Decimating them offline (`simplify_quadric_decimation`, which `scripts/visualize.py` already uses for its preview) would cut download, parse time and GPU memory roughly with the triangle count. Needs the real LFS files and a look at the result.
- `ml-backend/gemini_service.py` `analyze_brain_removal()` - clicking the same structure again repeats the whole LLM call (up to 30 s per attempt). A dict keyed on `(region, hemisphere, age, procedure, reason)` would make repeat clicks instant. Not done because the prompt also carries the click coordinates and the model runs at temperature 0.3, so caching changes what the user sees.

## Issues & Special Notes

- needs a Kimi API key in `KIMI_API_KEY` for the clinical text. When the call fails twice, `_fallback()` returns a canned analysis in the same shape and the page shows it like any other answer
- upload does not segment yet - the scan is saved under `uploads/` and the viewer shows the 61 meshes in `stl/` for every case id (the "IXI648 · T1 MRI" header is fixed text). The drop zone also takes `.dcm` and `.dicom`, which the backend answers with a 400, and the page then shows the same meshes
- the kPa value is the solver's peak stress times a hardcoded 800, and the click is mapped onto the grid by dividing by a hardcoded 90 (clicks beyond that are clamped to the grid edge)
- the bounds, the confidence number and the recovery curve are formulas with fixed random seeds (42 and 7) on top of the solver's peak stress. The same click gives the same numbers, and nothing is fitted to data
- the 10 no-fly zones are hardcoded spheres in normalized coordinates (`NO_FLY_ZONES` in `main.py`, its comment says they are based on MNI152 atlas centroids)
- the stats, hospital names and compliance badges on the landing page are static text in `LandingPage.tsx`
- the scripts have absolute Windows paths at the top and need editing before they run on another machine. `segment.py` clones SynthSeg from GitHub and runs `pip install` by itself when it does not find it
- the backend has no auth and allows every CORS origin, and the run command binds `0.0.0.0`, so anything on the network can reach it

## Requirements

- Git LFS for the `.stl` files
- Python 3.10+ (per the original README, nothing in the repo pins it) with the packages in `ml-backend/requirements.txt` plus `openai`
- a Kimi API key in `KIMI_API_KEY`
- Node `^20.19.0 || >=22.12.0` (what Vite 7.2.2 in `package-lock.json` declares) and npm
- for the scripts only: nibabel, numpy, scikit-image, trimesh and matplotlib, plus SynthSeg (the script lists tensorflow and gitpython for it) or antspynet and the `ants` import (the repo does not name that package). There is no requirements file for `scripts/` and no versions are pinned, so these are the usual names for the imports

A demo on pre-built meshes of one sample scan. The click path (WebSocket, solver, bounds, LLM) is wired end to end in the code, and upload-and-segment is not connected to it yet.
