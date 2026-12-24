# [Everest-FCS](https://docs.google.com/document/d/1t2WzZswoV0DNEwNIqzt64Xok1cMos0MnJbQ8jD_l2v4/edit?tab=t.0#heading=h.dwty8wbmfnql)

Offline Geospatial Engineering & Scientific Simulation Platform.

## Overview

Everest-FCS is a modular Python desktop application designed
for offline geospatial coordinate processing, datum transformations,
terrain analysis and scientific visualization.

## Technology

- Python 3.12
- PyProj
- MGRS
- NumPy
- SciPy
- PyQt6
- PyQtGraph
- Pytest

## Architecture

The project separates mathematical computation, geospatial
processing, visualization and application logic.

## Development

- Phase 0: Project Foundation
- Phase 1: Geospatial Core
- Phase 2: Scientific Computation
- Phase 3: Terrain Processing
- Phase 4: Terminal Application
- Phase 5: Desktop GUI
- Phase 6: Interactive Visualization
- Phase 7: Testing and Optimization
- Phase 8: Packaging and Release

## Installation

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```


## Geospatial Core

Everest-FCS currently provides:

- Validated geographic coordinate models.
- CRS resolution and coordinate transformations.
- WGS84 UTM conversion.
- MGRS coordinate conversion.
- Offline-safe datum transformation checks.
- Lambert Conformal Conic projections.

See the [Geospatial Core Documentation](docs/geospatial-core.md)
for installation assumptions, examples, supported ranges, and limitations.

### Run tests

```powershell
ruff check src tests
ruff format --check src tests
pytest -v
```
