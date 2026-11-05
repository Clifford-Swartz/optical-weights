"""Small shared helpers: device/dtype selection, seeding, provenance, timing."""
from __future__ import annotations

import contextlib
import hashlib
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent

_COMPLEX = {"complex64": torch.complex64, "complex128": torch.complex128}
_REAL_OF = {torch.complex64: torch.float32, torch.complex128: torch.float64}


def get_device(prefer: Optional[str] = None) -> torch.device:
    """ROCm builds expose the GPU as 'cuda'. OWC_DEVICE env var or `prefer` overrides."""
    name = prefer or os.environ.get("OWC_DEVICE")
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def complex_dtype(name: str) -> torch.dtype:
    return _COMPLEX[name]


def real_dtype(cdtype: torch.dtype) -> torch.dtype:
    return _REAL_OF[cdtype]


def seed_all(seed: int) -> torch.Generator:
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def source_hash() -> str:
    """sha1 over all tracked python sources (owc/, models/), stable without git."""
    h = hashlib.sha1()
    for sub in ("owc", "models"):
        for p in sorted((REPO_ROOT / sub).rglob("*.py")):
            h.update(str(p.relative_to(REPO_ROOT)).replace("\\", "/").encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def git_commit() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return None
        dirty = subprocess.run(
            ["git", "-c", "safe.directory=*", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        return out.stdout.strip() + ("+dirty" if dirty else "")
    except Exception:
        return None


def provenance() -> dict:
    d = {"source_hash": source_hash(), "git_commit": git_commit(), "torch": torch.__version__}
    if torch.cuda.is_available():
        d["device"] = torch.cuda.get_device_name(0)
        d["hip"] = getattr(torch.version, "hip", None)
    return d


@contextlib.contextmanager
def timer(store: dict, key: str):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        store[key] = store.get(key, 0.0) + time.perf_counter() - t0


def gpu_mem_gb() -> dict:
    if not torch.cuda.is_available():
        return {}
    return {
        "max_allocated_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
        "max_reserved_gb": torch.cuda.max_memory_reserved() / 2 ** 30,
    }
