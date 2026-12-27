from __future__ import annotations

import os
import sys
from pathlib import Path

# Tests compare figures, which a window system can shift by a few pixels.
os.environ["MPLBACKEND"] = "Agg"

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _path in (_REPO_ROOT, _REPO_ROOT / "core", _REPO_ROOT / "matching", _REPO_ROOT / "plotting", _REPO_ROOT / "postprocessing"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)
