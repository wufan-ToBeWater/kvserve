"""1205 selected153 codec stack (vendored), imported with flat module names."""
import sys as _sys
from pathlib import Path as _Path

_HERE = str(_Path(__file__).resolve().parent)
if _HERE not in _sys.path:
    _sys.path.insert(0, _HERE)

_NATIVE = str(_Path(__file__).resolve().parents[1] / "native" / "packet127")
import os as _os
_os.environ.setdefault("KVSERVE_DCU_NATIVE_DIR", _NATIVE)
