"""Keep finished session and pair results so later runs can reuse them.

Every entry is stored under a key made from everything that can change its value:
the input file hashes, the settings, the matching source code and the package
versions. A changed input, setting or line of matching code therefore gives a new
key and a new calculation. Deleting the cache folder is always safe.

Entries are plain ``.npz`` archives (arrays plus JSON), not pickles, so reading one
never executes code.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from affine_overlap_matcher import PairMatchResult, RestrictedTransform
from image_registration import ImageTransform

_CLASSES = {cls.__name__: cls for cls in (PairMatchResult, RestrictedTransform, ImageTransform)}
# Changing any of these files changes every key.
_SOURCE_FILES = (
    "affine_overlap_matcher.py", "image_registration.py", "registration_kernels.py",
    "result_cache.py", "run_daywise_roi_matching.py",
)
_PACKAGES = ("numpy", "pandas", "scipy", "scikit-image", "tifffile")


def code_identity() -> dict[str, str]:
    """Hashes of the matching source files and versions of the packages they use."""

    folder = Path(__file__).resolve().parent
    identity = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in _SOURCE_FILES}
    identity.update({name: metadata.version(name) for name in _PACKAGES})
    identity["python"] = ".".join(map(str, sys.version_info[:3]))
    return identity


def _encode(value: Any, arrays: dict[str, np.ndarray]) -> Any:
    """Turn ``value`` into JSON data, moving numeric arrays into ``arrays``."""

    if value is None or type(value) in (bool, int, float, str):
        return value

    def store(array):
        if array.dtype.hasobject:
            raise TypeError("Object arrays cannot be cached.")
        arrays[f"a{len(arrays)}"] = array
        return f"a{len(arrays) - 1}"

    if value is pd.NA:
        return {"missing": True}
    if isinstance(value, np.generic):
        return {"scalar": store(np.asarray(value))}
    if isinstance(value, np.ndarray):
        return {"array": store(value)}
    if isinstance(value, list):
        return {"list": [_encode(item, arrays) for item in value]}
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {"dict": {key: _encode(item, arrays) for key, item in value.items()}}
    if isinstance(value, pd.DataFrame):
        if not value.columns.is_unique:
            raise TypeError("Only tables with unique column names can be cached.")
        if isinstance(value.index, pd.RangeIndex):
            index = [value.index.start, value.index.stop, value.index.step]
        elif value.index.dtype.kind in "iuf":
            index = {"array": store(value.index.to_numpy())}
        else:
            index = _encode(value.index.tolist(), arrays)
        columns = []
        for name in value.columns:
            column = value[name]
            numeric = isinstance(column.dtype, np.dtype) and not column.dtype.hasobject
            data = {"array": store(column.to_numpy())} if numeric else _encode(column.tolist(), arrays)
            columns.append([name, None if numeric else str(column.dtype), data])
        return {"table": columns, "index": index, "index_name": value.index.name}
    if is_dataclass(value) and type(value).__name__ in _CLASSES:
        return {"class": type(value).__name__,
                "fields": {item.name: _encode(getattr(value, item.name), arrays) for item in fields(value)}}
    raise TypeError(f"Cannot cache a value of type {type(value).__name__}.")


def _decode(data: Any, arrays) -> Any:
    if not isinstance(data, dict):
        return data
    if "missing" in data:
        return pd.NA
    if "scalar" in data:
        return arrays[data["scalar"]][()]
    if "array" in data:
        return arrays[data["array"]]
    if "list" in data:
        return [_decode(item, arrays) for item in data["list"]]
    if "dict" in data:
        return {key: _decode(item, arrays) for key, item in data["dict"].items()}
    if "table" in data:
        index = data["index"]
        index = pd.RangeIndex(*index) if isinstance(index, list) else pd.Index(_decode(index, arrays))
        index.name = data["index_name"]
        columns = {
            name: pd.Series(_decode(values, arrays), index=index, dtype=dtype)
            for name, dtype, values in data["table"]
        }
        return pd.DataFrame(columns, index=index, columns=[name for name, _, _ in data["table"]])
    return _CLASSES[data["class"]](**{key: _decode(item, arrays) for key, item in data["fields"].items()})


class ResultCache:
    """Load and save results by key; a missing or damaged entry reads as ``None``."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).expanduser().resolve()

    def _locate(self, kind: str, key: dict[str, Any]) -> tuple[Path, str]:
        text = json.dumps({"kind": kind, **key}, sort_keys=True)
        return self.directory / f"{kind}_{hashlib.sha256(text.encode()).hexdigest()[:40]}.npz", text

    def load(self, kind: str, key: dict[str, Any]) -> Any | None:
        path, text = self._locate(kind, key)
        try:
            with np.load(path, allow_pickle=False) as archive:
                if str(archive["key"][()]) != text:
                    return None
                return _decode(json.loads(str(archive["value"][()])), archive)
        except Exception:  # a damaged file can fail in many ways; the result is then calculated again
            return None

    def save(self, kind: str, key: dict[str, Any], value: Any) -> bool:
        """Store ``value`` in one step, so an interrupted run never leaves half an entry."""

        path, text = self._locate(kind, key)
        arrays: dict[str, np.ndarray] = {}
        temporary = None
        try:
            encoded = json.dumps(_encode(value, arrays))
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                np.savez(handle, key=np.asarray(text), value=np.asarray(encoded), **arrays)
            os.replace(temporary, path)
        except (OSError, TypeError) as error:  # such as a full disk; the run itself is fine
            print(f"Could not save a result for reuse: {error}", flush=True)
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            return False
        return True
