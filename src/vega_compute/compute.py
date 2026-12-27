import json
import os
import platform
import warnings
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

from . import gpu

_lock = Lock()
PROFILE = (
    Path(os.environ.get("LOCALAPPDATA", Path.home())) / "vega-compute" / "matmul.json"
)


def identity():
    import wgpu

    info = gpu.adapter().info
    return {
        "schema": 1,
        "cpu": platform.processor(),
        "host": platform.node(),
        "numpy": np.__version__,
        "wgpu": wgpu.__version__,
        "gpu": info["device"],
        "driver": info["description"],
        "backend": info["backend_type"],
    }


@lru_cache(maxsize=8)
def _load_profile(path, signature):
    """The file signature invalidates the cache even after an atomic replacement."""
    return json.loads(path.read_text(encoding="utf8"))


def selected(n, profile):
    try:
        path = os.path.abspath(profile)
        stat = os.stat(path)
        data = _load_profile(
            Path(path), (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino)
        )
        tile = data["sizes"][str(n)]["tile"]
        if tile in (4, 8) and type(tile) is int and data["identity"] == identity():
            return tile
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError):
        pass
    return 0


def matmul(a, b, backend="auto", *, tile=8, steps=1, profile=PROFILE):
    """Computes A @ B by repeating the right-hand product steps times. In auto mode only calibrated shapes can use Vulkan."""
    if backend not in ("auto", "cpu", "vulkan"):
        raise ValueError("invalid backend")
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("compatible 2D matrices are required")
    if type(steps) is not int or steps < 1 or (steps > 1 and b.shape[0] != b.shape[1]):
        raise ValueError("steps must be positive and B square for repeated products")

    def cpu():
        out = a
        for _ in range(steps):
            out = out @ b
        return out

    n = a.shape[0]
    eligible = (
        a.shape == b.shape == (n, n)
        and 128 <= n <= 4096
        and n % 128 == 0
        and a.dtype == b.dtype == np.float32
        and a.flags.c_contiguous
        and b.flags.c_contiguous
    )
    if backend == "cpu" or (backend == "auto" and not eligible):
        return cpu()
    if not eligible or tile not in (4, 8) or type(tile) is not int:
        raise ValueError(
            "Vulkan requires square C-contiguous FP32 matrices, multiples of 128 up to 4096, and tile 4 or 8"
        )
    try:
        if backend == "auto":
            tile = selected(n if steps == 1 else f"{n}x{steps}", profile)
        if tile:
            with _lock:
                return gpu.run(a, b, tile, steps)
    except Exception as exc:
        if backend == "vulkan":
            raise
        warnings.warn(
            f"Vulkan unavailable, falling back to CPU: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
    return cpu()
