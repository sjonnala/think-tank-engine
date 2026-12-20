"""Compatibility entry point: the gatekeeper CLI moved to engine/gates/validate.py.

`python contracts/validate.py ...` keeps working (same arguments, plus --domain). Imported as a
module, this file is an alias of engine.gates.validate.
"""
import importlib
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_engine_validate = importlib.import_module("engine.gates.validate")

if __name__ == "__main__":
    sys.exit(_engine_validate.main(sys.argv[1:]))
sys.modules[__name__] = _engine_validate
