"""Compatibility entry point: the spatial/CV ingest moved to engine/geo/ingest_spatial_cv.py.

`python pipelines/ingest/ingest_spatial_cv.py --iter 009 [--domain elder_care_raas] ...` keeps working.
Imported as a module, this file is an alias of engine.geo.ingest_spatial_cv.
"""
import importlib
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_engine_ingest = importlib.import_module("engine.geo.ingest_spatial_cv")

if __name__ == "__main__":
    sys.exit(_engine_ingest.main())
sys.modules[__name__] = _engine_ingest
