"""Compatibility alias: this module *is* `engine.contracts.c2_mechanism_spec` (C2 mechanism-spec contract).

Kept so historical imports keep working unchanged (archived sim_iter_* scripts, tests, notebooks).
Importing this file replaces itself in sys.modules with the engine module, so classes and functions
are the very same objects under both names. New code should import `engine.contracts.c2_mechanism_spec` directly.
"""
import importlib
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

sys.modules[__name__] = importlib.import_module("engine.contracts.c2_mechanism_spec")
