"""Sweep runner (DESIGN §5): YAML sweep -> resolved RunConfigs -> one directory per run.

    python -m owc.runner configs/smoke.yaml [more.yaml ...] [--dry-run] [--only HASHPREFIX]
                         [--max-runs N] [--force] [--runs-dir runs] [--max-hours H] [--device cuda]

Sweep YAML
----------
::

    name: capacity_synth            # runs/<name>/<hash>/   (default: the file stem)
    description: free text          # optional
    order: listed                   # optional: "listed" (default) | "cost" (cheapest estimate first)
    base:  {RunConfig as a nested dict}           # omitted fields take their owc.config defaults (dotted keys ok)
    sweep: {dotted.key: [v1, v2, ...], ...}       # cartesian product over all keys
    zip:   {dotted.key: [...], other.key: [...]}  # zipped (equal lengths); a list of such dicts gives
                                                  # several zip groups, crossed with each other
    runs:  [{override}, ...]                      # explicit list; an entry's "name" becomes its label

The resolved run set is ``sweep-grid x zip-groups x runs`` (an absent factor contributes one empty override):
``len = prod(len(values)) * prod(len(group)) * max(1, len(runs))``. Overrides may use dotted keys or nested
dicts; nested dicts are flattened to dotted keys, so they *merge* into the base section (``{optics: {K: 2}}``
== ``{optics.K: 2}``). Lists, scalars, null and ``{}`` are leaf values; to replace a section wholesale, null it
first (``{arch_params: null, arch_params.rank: 64}``). Overrides are applied with
``owc.config.apply_overrides`` in the order sweep -> zip -> runs (later wins); a key under a null section
(``noise.etch_sigma`` with ``noise: null``) creates the section from its defaults.

Every resolved config is type-normalised (int -> float for float fields, integral float -> int for int fields,
so ``1`` and ``1.0`` hash alike; a string in a numeric field, e.g. YAML-1.1's ``940e-9``, is rejected - the
loader here parses it as a float), validated, and stored in ``runs/<sweep>/<config_hash>/`` with
``owc.config.config_hash`` (name/notes excluded). Override combinations that resolve to the same config run once.

Run lifecycle
-------------
* ``DONE``: skipped (``--force`` deletes the run dir and recomputes).
* ``ckpt.pt``: resumed - the run dir is always passed to the compiler, which owns the checkpoint format.
* ``compiled.pt``: the compile result, written by the runner right after compiling and removed on ``DONE``;
  a run that failed or was killed after compiling (Monte Carlo, bench, GDS) reuses it.
* ``ERROR`` (traceback): retried on the next invocation (previous file kept as ``ERROR.prev``).
* ``LOCK`` (pid, host): a second process skips a running config; a lock whose pid is dead is taken over.
* Identical configs in two sweeps (same hash): the second is copied from the finished one (``adopt_run``).
* Shared compiles: configs that differ only in evaluation settings (``noise`` unless ``compile.noise_train``,
  ``mc_draws``, ``bench``, ``export_gds``) have the same ``compile_key`` and reuse one compile through
  ``<runs_dir>/_cache/compiled/<compile_key>_<source_hash>.pt``: kept when another run of the plan needs it or
  the compile took >= ``--keep-compile-min`` minutes (default 10). Any source change invalidates it.

Artefacts beyond DESIGN §5: ``C_opt.npy`` (complex64 effective matrix ``C``, ``y = scale Re(C z)``; per-tile
``C_tiles.npz`` with the tile matrices ``t<i>`` and detector gains ``s<i>`` for tiled results) so that
``owc.g3`` / ``models.swap`` can build optical layers without recompiling, ``system.pt`` (the compiled system's
state; ``owc.transfer.load_run`` rebuilds the device from it on any field grid), ``plates/*.png`` (16-bit phase
maps, §5.4), ``log.txt``, and an interim ``metrics.json`` (``status: partial``) written right after the noise-free
evaluation.

Transfer check (``RunConfig.check_oversample``, ``owc.transfer``): after the noise-free evaluation the finished
plates are re-evaluated on a finer field grid (auto: oversample 4 when the compile grid is coarser).
``metrics.json`` gets ``matrix_err_fine`` / ``act_err_fine`` / ``err_fine`` and the G1 flag requires both grids
to meet INT4 (an oversample-2 compile overstates the plates' accuracy ~2x; owc/compile.py "Grid refinement").
A failing check is logged (``check_error``) and never fails the run.

Per-run pipeline (``run_one``): seeds (``owc.utils.seed_all(compile.seed)``) -> config.yaml, provenance.json ->
``owc.matrices.load_matrix`` -> ``owc.baselines.baseline_table`` (cached, ``data/baselines/<key>.json``) ->
compile (``tile`` -> ``owc.tiling.compile_tiled``; arch C -> ``owc.archs.lowrank.compile_lowrank``; else
``owc.compile.compile_matrix(arch=...)``; ``baseline_err`` = INT4-RTN error in the objective's metric, used for
auto-pruning; ``noise`` is passed only with ``compile.noise_train``) -> metrics (the compiler's own, completed
with ``owc.compile.evaluate`` if missing) -> artefacts (DESIGN §5) -> transfer check (``owc.transfer``) ->
``owc.noise.monte_carlo`` (``noise`` and ``mc_draws > 0``) -> ``owc.bench.evaluate_bench`` (``bench``) -> GDS
(``export_gds``) -> plots -> gates (DESIGN
§6) -> ``metrics.json`` -> ``DONE``. Monte Carlo and bench get their own CPU ``torch.Generator`` seeded from
``compile.seed`` (independent of the compile's random state, so a reused compile gives identical draws).
Every external function is resolved lazily through ``REGISTRY`` (a missing module fails only the runs that need
it; tests inject fakes with ``REGISTRY.patched(...)``) and is called with the keyword arguments its signature
accepts (``_call``; dropped keywords are noted in the run log).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import datetime as _dt
import gc
import hashlib
import importlib
import inspect
import itertools
import json
import math
import os
import re
import shutil
import socket
import sys
import time
import traceback
import types
from dataclasses import dataclass, field, fields, is_dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence, Union, get_args, get_origin, get_type_hints

import numpy as np
import torch
import yaml

from owc.config import NoiseConfig, RunConfig, apply_overrides, canonical_json, config_hash, from_dict, to_dict
from owc.utils import REPO_ROOT

PathLike = Union[str, Path]

# Plot style shared with owc.report (reference palette of the dataviz method: fixed categorical order,
# light chart surface, recessive solid hairline grid, ink for text, muted ink for reference lines).
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
       "axis": "#c3c2b7", "surface": "#fcfcfb"}
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
PLOT_STYLE = {
    "figure.facecolor": INK["surface"], "axes.facecolor": INK["surface"], "savefig.facecolor": INK["surface"],
    "axes.edgecolor": INK["axis"], "axes.linewidth": 0.8, "axes.grid": True, "grid.color": INK["grid"],
    "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True,
    "axes.labelcolor": INK["secondary"], "xtick.color": INK["muted"], "ytick.color": INK["muted"],
    "xtick.labelcolor": INK["secondary"], "ytick.labelcolor": INK["secondary"],
    "text.color": INK["primary"], "axes.titlecolor": INK["primary"], "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "legend.frameon": False,
    "lines.linewidth": 1.5, "lines.markersize": 6, "savefig.dpi": 110, "figure.dpi": 110,
}

# ================================================================================================
# YAML
# ================================================================================================


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads ``940e-9`` / ``1e3`` as floats (YAML 1.1 requires a dot in the mantissa)."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9][0-9_]*)(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
    list("-+0123456789"),
)


def load_yaml(path_or_text: PathLike) -> Any:
    """Parse a YAML file (or a YAML string containing a newline) with the float-friendly loader."""
    if isinstance(path_or_text, Path) or (isinstance(path_or_text, str) and "\n" not in path_or_text):
        text = Path(path_or_text).read_text(encoding="utf-8")
    else:
        text = str(path_or_text)
    return yaml.load(text, Loader=_Loader)


def dump_yaml(obj: Any) -> str:
    return yaml.safe_dump(_jsonable(obj), sort_keys=False, default_flow_style=False, allow_unicode=True)


# ================================================================================================
# config normalisation / validation / keys
# ================================================================================================

_ARCHS = ("A", "B", "C", "D")
_OBJECTIVES = ("matrix", "activation")


@lru_cache(maxsize=None)
def _hints(cls: type) -> dict:
    return get_type_hints(cls)


def _coerce(value: Any, tp: Any, path: str) -> Any:
    """Coerce ``value`` to the annotation ``tp`` (see module docstring); unknown annotations pass through."""
    if tp is Any:
        return value
    origin = get_origin(tp)
    if origin is Union or origin is types.UnionType:
        args = get_args(tp)
        if value is None:
            if type(None) in args:
                return None
            raise TypeError(f"{path}: null not allowed")
        errors = []
        for a in args:
            if a is type(None):
                continue
            try:
                return _coerce(value, a, path)
            except TypeError as e:
                errors.append(str(e))
        raise TypeError(f"{path}: {value!r} does not match {tp} ({'; '.join(errors)})")
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{path}: expected a number, got {value!r}")
        return float(value)
    if tp is int:
        if isinstance(value, bool):
            raise TypeError(f"{path}: expected an integer, got {value!r}")
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        raise TypeError(f"{path}: expected an integer, got {value!r}")
    if tp is bool:
        if isinstance(value, bool):
            return value
        raise TypeError(f"{path}: expected true/false, got {value!r}")
    if tp is str:
        if isinstance(value, str):
            return value
        raise TypeError(f"{path}: expected a string, got {value!r}")
    if tp is list or origin is list:
        if isinstance(value, (list, tuple)):
            return list(value)
        raise TypeError(f"{path}: expected a list, got {value!r}")
    if tp is dict or origin is dict:
        if isinstance(value, dict):
            return value
        raise TypeError(f"{path}: expected a mapping, got {value!r}")
    if isinstance(tp, type) and is_dataclass(tp):
        if is_dataclass(value):
            return value
        raise TypeError(f"{path}: expected a {tp.__name__} section, got {value!r}")
    return value


def _coerce_dataclass(obj: Any, path: str) -> None:
    hints = _hints(type(obj))
    for f in fields(obj):
        v = getattr(obj, f.name)
        p = f"{path}{f.name}"
        if is_dataclass(v):
            _coerce_dataclass(v, p + ".")
        else:
            setattr(obj, f.name, _coerce(v, hints.get(f.name, Any), p))


def normalize_config(cfg: RunConfig) -> RunConfig:
    """Deep copy of ``cfg`` with scalar types coerced to the dataclass annotations (TypeError on mismatch)."""
    cfg = copy.deepcopy(cfg)
    _coerce_dataclass(cfg, "")
    return cfg


def validate_config(cfg: RunConfig) -> None:
    """Raise ValueError on settings that would only fail deep inside a run."""
    errs = []
    if cfg.arch not in _ARCHS:
        errs.append(f"arch must be one of {_ARCHS}, got {cfg.arch!r}")
    if cfg.compile.objective not in _OBJECTIVES:
        errs.append(f"compile.objective must be one of {_OBJECTIVES}, got {cfg.compile.objective!r}")
    if cfg.mc_draws < 0:
        errs.append("mc_draws must be >= 0")
    if cfg.tile is not None and cfg.tile <= 0:
        errs.append("tile must be a positive integer or null")
    o = cfg.optics
    if o.levels < 0 or o.P <= 0 or o.K <= 0 or o.oversample <= 0 or o.pad_factor <= 0:
        errs.append("optics.levels >= 0 and optics.P, K, oversample, pad_factor > 0 required")
    if cfg.export_gds and o.levels > 0 and (o.levels & (o.levels - 1)) != 0:
        errs.append(f"export_gds needs optics.levels to be a power of two, got {o.levels}")
    if cfg.compile.steps <= 0 or cfg.compile.batch <= 0:
        errs.append("compile.steps and compile.batch must be > 0")
    try:
        o.gaps()
    except ValueError as e:
        errs.append(str(e))
    if errs:
        raise ValueError("; ".join(errs))


def compile_key(cfg: RunConfig) -> str:
    """Hash of everything that determines the compiled plates (evaluation-only settings removed)."""
    d = to_dict(cfg)
    for k in ("mc_draws", "bench", "export_gds", "check_oversample"):
        d.pop(k, None)
    if not cfg.compile.noise_train:
        d.pop("noise", None)
    return hashlib.sha1(canonical_json(d).encode()).hexdigest()[:12]


def _files_hash(rel_paths: Sequence[str]) -> str:
    h = hashlib.sha1()
    for rp in rel_paths:
        p = REPO_ROOT / rp
        h.update(rp.encode())
        h.update(p.read_bytes() if p.exists() else b"<missing>")
    return h.hexdigest()[:12]


_BASELINE_BITS = (2, 3, 4, 5, 6, 8)
_BASELINE_CODE = ("owc/baselines.py", "owc/matrices.py", "models/extract.py")


def baseline_key(spec: Any) -> str:
    """Cache key of a matrix's baseline table: the matrix spec + baseline settings + the code producing it."""
    d = {"matrix": to_dict(spec), "rtn_bits": list(_BASELINE_BITS), "group_size": 128,
         "code": _files_hash(_BASELINE_CODE)}
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def _source_hash() -> str:
    from owc.utils import source_hash
    return source_hash()


# ================================================================================================
# sweeps
# ================================================================================================

_SWEEP_KEYS = {"name", "description", "base", "sweep", "zip", "runs", "order"}


@dataclass
class Sweep:
    name: str
    base: dict
    grid: dict = field(default_factory=dict)
    zips: list = field(default_factory=list)
    runs: list = field(default_factory=list)
    order: str = "listed"
    description: str = ""
    path: Optional[Path] = None


@dataclass
class ResolvedRun:
    sweep: str
    index: int
    cfg: RunConfig
    hash: str
    compile_key: str
    label: str
    overrides: dict


def flatten_overrides(d: dict, prefix: str = "") -> dict:
    """Nested override dict -> {dotted.key: leaf}. Non-empty dicts recurse; everything else is a leaf."""
    out: dict = {}
    for k, v in d.items():
        if not isinstance(k, str):
            raise TypeError(f"override keys must be strings, got {k!r}")
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict) and v:
            out.update(flatten_overrides(v, key))
        else:
            out[key] = v
    return out


def nest_overrides(flat: dict) -> dict:
    """Inverse of flatten_overrides: {"optics.K": 4} -> {"optics": {"K": 4}}."""
    out: dict = {}
    for key, v in flat.items():
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = v
    return out


def minimal_config(cfg: Union[RunConfig, dict]) -> dict:
    """Nested dict of only the fields that differ from the RunConfig defaults (name/notes dropped).

    Sections that default to null (noise, bench) are compared with their own dataclass defaults and kept as
    ``{}`` when present but default. ``from_dict(apply_overrides({}, flatten_overrides(minimal_config(c))))``
    resolves to the same config hash as ``c``."""
    from owc.config import _NESTED

    d = to_dict(cfg) if not isinstance(cfg, dict) else to_dict(normalize_config(from_dict(cfg)))
    ref = to_dict(RunConfig())
    flat: dict = {}
    for key, val in d.items():
        if key in ("name", "notes"):
            continue
        if key in _NESTED and isinstance(val, dict):
            sec_ref = ref.get(key) if isinstance(ref.get(key), dict) else to_dict(_NESTED[key]())
            diff = {f"{key}.{k}": v for k, v in val.items() if sec_ref.get(k) != v}
            if diff:
                flat.update(diff)
            elif ref.get(key) is None:
                flat[key] = {}
        elif val != ref.get(key):
            flat[key] = val
    return nest_overrides(flat)


def load_sweep(src: Union[PathLike, dict], name: Optional[str] = None) -> Sweep:
    """Parse a sweep YAML file (or an already-parsed dict)."""
    path = None
    if isinstance(src, dict):
        d = copy.deepcopy(src)
    else:
        path = Path(src)
        d = load_yaml(path)
    if not isinstance(d, dict):
        raise ValueError(f"{path}: a sweep file must be a mapping")
    unknown = set(d) - _SWEEP_KEYS
    if unknown:
        raise KeyError(f"{path}: unknown sweep keys {sorted(unknown)} (allowed: {sorted(_SWEEP_KEYS)})")
    sw_name = name or d.get("name") or (path.stem if path else "sweep")
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", str(sw_name)) or str(sw_name).startswith(("_", ".")):
        raise ValueError(f"sweep name {sw_name!r}: use letters, digits, '_', '-', '.' (not leading '_' or '.')")
    base = d.get("base") or {}
    grid = d.get("sweep") or {}
    zips = d.get("zip") or []
    runs = d.get("runs") or []
    if not isinstance(base, dict) or not isinstance(grid, dict) or not isinstance(runs, list):
        raise ValueError(f"{path}: base/sweep must be mappings and runs a list")
    if isinstance(zips, dict):
        zips = [zips]
    for k, v in grid.items():
        if not isinstance(v, list) or not v:
            raise ValueError(f"{path}: sweep.{k} must be a non-empty list")
    for g in zips:
        if not isinstance(g, dict) or not g:
            raise ValueError(f"{path}: each zip group must be a non-empty mapping")
        lens = {k: len(v) if isinstance(v, list) else -1 for k, v in g.items()}
        if min(lens.values()) <= 0 or len(set(lens.values())) != 1:
            raise ValueError(f"{path}: zip lists must be non-empty and of equal length, got {lens}")
    for r in runs:
        if not isinstance(r, dict):
            raise ValueError(f"{path}: every runs entry must be a mapping")
    order = d.get("order", "listed")
    if order not in ("listed", "cost"):
        raise ValueError(f"{path}: order must be 'listed' or 'cost'")
    return Sweep(name=str(sw_name), base=base, grid=grid, zips=zips, runs=runs, order=order,
                 description=str(d.get("description") or ""), path=path)


def _fmt_value(v: Any) -> str:
    if v is None:
        return "none"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_fmt_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return json.dumps(v, sort_keys=True, separators=(",", ":"), default=str)
    return str(v)


def make_label(overrides: dict) -> str:
    """Compact human label from flattened overrides (last key component unless ambiguous)."""
    if not overrides:
        return "base"
    tails = [k.split(".")[-1] for k in overrides]
    parts = []
    for k, tail in zip(overrides, tails):
        key = tail if tails.count(tail) == 1 else k
        parts.append(f"{key}={_fmt_value(overrides[k])}")
    return ",".join(parts)


def _factor_grid(grid: dict) -> list:
    if not grid:
        return [{}]
    keys = list(grid)
    out = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        o: dict = {}
        for k, v in zip(keys, combo):
            o.update(flatten_overrides({k: v}))
        out.append(o)
    return out


def _factor_zips(zips: list) -> list:
    factors = [[{}]]
    for g in zips:
        n = len(next(iter(g.values())))
        rows = []
        for i in range(n):
            o: dict = {}
            for k, v in g.items():
                o.update(flatten_overrides({k: v[i]}))
            rows.append(o)
        factors.append(rows)
    out = []
    for combo in itertools.product(*factors):
        o = {}
        for part in combo:
            o.update(part)
        out.append(o)
    return out


def expand(sweep: Sweep, log: Callable[[str], None] = print) -> list:
    """Resolve a sweep into a de-duplicated list of ResolvedRun (see module docstring for semantics)."""
    grid = _factor_grid(sweep.grid)
    zipped = _factor_zips(sweep.zips)
    runs = sweep.runs or [{}]
    resolved: list = []
    seen: dict = {}
    try:
        base = apply_overrides({}, flatten_overrides(sweep.base))   # base may use dotted keys too
    except (AttributeError, TypeError) as e:
        raise ValueError(f"sweep {sweep.name!r}: malformed base: {e}") from e
    for idx, (g, z, r) in enumerate(itertools.product(grid, zipped, runs)):
        r = dict(r)
        run_name = r.pop("name", None)
        flat = {**g, **z, **flatten_overrides(r)}
        try:
            d = apply_overrides(base, flat)
        except (AttributeError, TypeError) as e:
            raise ValueError(f"sweep {sweep.name!r}, run {idx}: override path clashes with a scalar: {e}") from e
        try:
            cfg = normalize_config(from_dict(d))
            validate_config(cfg)
        except (KeyError, TypeError, ValueError) as e:
            raise type(e)(f"sweep {sweep.name!r}, run {idx} ({make_label(flat)}): {e}") from e
        gz, rflat = {**g, **z}, flatten_overrides(r)
        parts = [make_label(gz)] if gz else []
        if run_name:
            parts.append(str(run_name))
        elif rflat:
            parts.append(make_label(rflat))
        label = ",".join(parts) or "base"
        cfg.name = f"{sweep.name}/{label}"
        h = config_hash(cfg)
        if h in seen:
            log(f"[runner] {sweep.name}: run {idx} ({label}) resolves to the same config as run "
                f"{seen[h]} ({h}); running it once")
            continue
        seen[h] = idx
        resolved.append(ResolvedRun(sweep=sweep.name, index=idx, cfg=cfg, hash=h, compile_key=compile_key(cfg),
                                    label=label, overrides=flat))
    if sweep.order == "cost":
        resolved.sort(key=lambda rr: (estimate_seconds(rr.cfg) or float("inf")))
    return resolved


# ================================================================================================
# cost model (dry-run / order: cost)
# ================================================================================================

# Measured on the RX 7900 XTX (torch 2.9.1 + ROCm 6.4, complex64, idle GPU, integration step): seconds per
# free-space propagation of ONE field of n x n samples, including the FFT pair, the transfer-function product and
# the plate / aperture products, from timed forward + backward + Adam steps of arch A (batch 8-32, K 1-8; a step
# costs 2 (K+1) propagations per input vector: the forward and its adjoint). n = 4608 (P 576 at oversample 4)
# is anomalously slow on rocFFT (2.6x the n = 4096 cost for 1.27x the samples, while 6144 is only 1.1x of it),
# so grids are interpolated between measured sizes, not from an n^2 log n law. Above 9216: n^2 log2 n scaling.
_PROP_MEASURED = ((256, 1.25e-5), (512, 3.1e-5), (768, 8.75e-5), (1024, 1.59e-4), (1152, 2.06e-4),
                  (1536, 4.06e-4), (2048, 6.72e-4), (2304, 8.66e-4), (3072, 2.36e-3), (3456, 3.34e-3),
                  (4096, 4.83e-3), (4608, 1.24e-2), (6144, 1.36e-2), (8192, 2.46e-2), (9216, 3.19e-2))
_GC_FACTOR = 1.39             # grad_checkpoint: 384 vs 277 ms per step at P = 576 (no memory saving, see core)
_D_FACTOR = 0.81              # arch D step / arch A step at equal K (centred-DFT lenses: 225 vs 277 ms)
_ETA_SAMPLES = 512            # owc.compile evaluation: efficiency forwards per evaluation
_BENCH_DRAWS, _BENCH_CALIB = 8, 128     # owc.bench.evaluate_bench defaults (draws, calibration vectors x 2)
_MODEL_DIMS = {"smollm2": (576, 1536, 192), "llama32_1b": (2048, 8192, 512)}   # hidden, intermediate, kv


def prop_seconds(n: int) -> float:
    """Seconds per propagation of one n x n complex64 field (``_PROP_MEASURED``; log-log interpolation)."""
    ns = np.array([p[0] for p in _PROP_MEASURED], dtype=np.float64)
    ts = np.array([p[1] for p in _PROP_MEASURED], dtype=np.float64)
    n = max(int(n), 2)
    if n <= ns[0]:
        return float(ts[0])
    if n >= ns[-1]:
        return float(ts[-1] * (n / ns[-1]) ** 2 * math.log2(n) / math.log2(ns[-1]))
    return float(math.exp(np.interp(math.log(n), np.log(ns), np.log(ts))))


def fft_seconds(n: int) -> float:
    """Back-compatible alias: half a propagation (one 2-D transform plus its share of the products)."""
    return 0.5 * prop_seconds(n)


def matrix_shape(spec: Any) -> Optional[tuple]:
    """(m, n) of a MatrixSpec without loading it (None if unknown, e.g. MiMo or files)."""
    if spec.block:
        return int(spec.block[2]), int(spec.block[3])
    if spec.source == "synthetic":
        return int(spec.m), int(spec.n)
    dims = _MODEL_DIMS.get(spec.source)
    if dims is None:
        return None
    h, i, kv = dims
    return {"q_proj": (h, h), "k_proj": (kv, h), "v_proj": (kv, h), "o_proj": (h, h),
            "gate_proj": (i, h), "up_proj": (i, h), "down_proj": (h, i)}.get(spec.name)


_DYNAMIC_NOISE = ("enc_bits", "photons", "read_noise", "adc_bits", "ref_phase_jitter")
_STATIC_NOISE = ("etch_sigma", "level_offset", "shift_px", "rotation_mrad", "gap_rel", "wavelength_drift",
                 "edge_rounding", "enc_amp_sigma", "enc_phase_sigma", "ref_phase_sigma")


def estimate_seconds(cfg: RunConfig) -> Optional[float]:
    """Rough wall time of one run on the 7900 XTX (compile + evaluations + transfer check + Monte Carlo + bench)."""
    parts = estimate_parts(cfg)
    return None if parts is None else parts[0] + parts[1]


def _props_per_vector(arch: str, K: int, params: dict) -> float:
    """Propagation-equivalents of one input vector through the optics (one forward pass)."""
    a = str(arch).upper()
    if a == "B":                                   # two blocks of K1 and K2 plates (owc.archs.svd defaults)
        K1 = int(params.get("K1", K // 2))
        K2 = int(params.get("K2", K - K1))
        return float(K1 + K2 + 2)
    if a == "D":
        return _D_FACTOR * (int(params.get("K", K)) + 1)
    if a == "C":                                   # the inner system carries the optics
        inner = dict(params.get("inner_arch_params") or {})
        inner.update({k: v for k, v in params.items() if k in ("K1", "K2", "K")})
        return _props_per_vector(str(params.get("inner_arch", "A")), K, inner)
    return float(K + 1)


def estimate_parts(cfg: RunConfig) -> Optional[tuple]:
    """(compile seconds, evaluation seconds) of one run; None if the matrix shape is unknown.

    With ``t(n) = prop_seconds(n)`` and ``p`` propagations per vector (``_props_per_vector``: K+1 for A, K1+K2+2 for
    B, 0.81 (K+1) for D, C's inner architecture): a training step costs ``2 p t B`` (forward + adjoint backward;
    x1.39 with gradient checkpointing); every compile evaluation (step 0, every ``eval_every``, the end) extracts
    two effective matrices (quantised, continuous) and runs 512 efficiency forwards, ``(2 N_lift + 512) p t``;
    WFM adds ``wfm_iters min(N_lift, 256) K (K+1) t``; arch B's block pre-fit ~``steps / 2`` training steps plus
    two extractions; a grid-refinement stage ``refine_steps`` steps plus two quantised-only evaluations on its
    grid; the transfer check one extraction on the check grid. Monte Carlo: one extraction for the noise-free
    reference plus one per draw when a static source is active (dynamic noise is applied to the extracted matrix,
    owc.noise). Bench: ``8 (N_lift + n_eval + 256)`` field computations plus two extractions (owc.bench). Grids
    follow the run: the refinement grid for everything after the compile. The step model reproduces
    the measured training steps (P 64-1024, K 1-8, oversample 2-4) by construction; evaluations, Monte Carlo and
    bench terms are from the module owners' measurements (within ~1.5x).
    """
    o, c = cfg.optics, cfg.compile
    shape = matrix_shape(cfg.matrix)
    if shape is None:
        return None
    m, n = shape
    params = dict(cfg.arch_params or {})
    p = _props_per_vector(cfg.arch, int(o.K), params)
    t = prop_seconds(o.n)
    gc = _GC_FACTOR if c.grad_checkpoint else 1.0

    def step_s(t_: float, batch: int) -> float:
        return 2.0 * p * t_ * batch * gc

    tiles = 1
    if cfg.tile:
        tiles = math.ceil(m / cfg.tile) * math.ceil(n / cfg.tile)
        m, n = min(m, cfg.tile), min(n, cfg.tile)
    n_lift = n * (2 if o.encoding == "pair" else 1)
    extract = n_lift * p * t
    evals = (c.steps // c.eval_every + 1) if c.eval_every > 0 else 2
    compile_s = c.steps * step_s(t, c.batch) + evals * (2 * n_lift + _ETA_SAMPLES) * p * t
    if c.init == "wfm":
        compile_s += c.wfm_iters * min(n_lift, 256) * o.K * (o.K + 1) * t
    if str(cfg.arch).upper() == "B":
        prefit = params.get("prefit_steps")
        compile_s += (int(prefit) if prefit is not None else c.steps // 2) * step_s(t, c.batch) + 2 * extract
    from owc.transfer import final_oversample, resolve_check_oversample

    k_ref = final_oversample(cfg)                   # the refinement grid, if a refinement stage runs
    if k_ref != int(o.oversample):
        t_ref = prop_seconds(int(o.P) * k_ref * int(o.pad_factor))
        compile_s += (c.refine_steps * step_s(t_ref, int(c.refine_batch) or c.batch)
                      + 2 * (n_lift + _ETA_SAMPLES) * p * t_ref)      # 2 evaluations, no continuous pass
        t, extract = t_ref, n_lift * p * t_ref
    compile_s *= tiles
    eval_s = 0.0
    k_chk = resolve_check_oversample(cfg)
    if k_chk > 0:
        eval_s += tiles * (n_lift + 256) * p * prop_seconds(int(o.P) * k_chk * int(o.pad_factor))
    if cfg.noise is not None and cfg.mc_draws > 0:
        static = any(getattr(cfg.noise, k, 0) for k in _STATIC_NOISE)
        eval_s += tiles * extract * (1 + (cfg.mc_draws if static else 0))
    if cfg.bench is not None:
        n_eval = cfg.matrix.n_act_eval if cfg.matrix.source != "synthetic" else 0
        eval_s += tiles * (_BENCH_DRAWS * (n_lift + n_eval + 2 * _BENCH_CALIB) * p * t + 2 * extract)
    return compile_s, eval_s


def _n_plates(cfg: RunConfig) -> int:
    params = dict(cfg.arch_params or {})
    a, K = str(cfg.arch).upper(), int(cfg.optics.K)
    if a == "C":
        a = str(params.get("inner_arch", "A")).upper()
    if a == "D":
        return int(params.get("K", K))
    return K


def estimate_memory_gb(cfg: RunConfig) -> float:
    """Peak GPU memory (GiB) of one run, dominated by training.

    Measured peaks of forward + backward + Adam (RX 7900 XTX, complex64, P 64-1024, K 1-8, batch 2-32, arch A,
    B and D, oversample 2-8) follow ``(B (2 + K / 4) + 6) n^2 8 bytes`` within ~12 % (on the safe side): per
    vector ~3 fields at K = 4, plus ~6 fixed fields (transfer-function cache, FFT workspace). Examples: K = 4,
    P = 576, B = 32: 4.09 GB; K = 8, P = 768, B = 32: 9.69 GB; K = 4, P = 1024, B = 32: 12.86 GB; K = 4, P = 576
    at oversample 4, B = 16: 8.45 GB; at oversample 8, B = 2: 8.20 GB. Gradient checkpointing does not lower it
    (each plate already keeps only its plate-sized crop).
    The refinement stage uses its own grid and batch; evaluations are capped by ``OWC_EVAL_MEM_GB`` (4 GiB) plus
    the system; the Monte Carlo and bench stages stay below that (memory-capped chunks).
    """
    o, c = cfg.optics, cfg.compile
    k = _n_plates(cfg)
    if str(cfg.arch).upper() == "B":
        params = dict(cfg.arch_params or {})
        K1 = int(params.get("K1", o.K // 2))
        k = K1 + int(params.get("K2", o.K - K1))

    def train(n: int, batch: int) -> float:
        return (batch * (2.0 + 0.25 * k) + 6.0) * n * n * 8.0 / 2 ** 30

    def evals(n: int) -> float:                     # owc.compile.eval_chunk: ~4 fields per probe, <= 4 GiB
        return min(4.0, 4 * int(c.probe_chunk) * n * n * 8.0 / 2 ** 30)

    peak = max(train(o.n, c.batch), evals(o.n))
    from owc.transfer import final_oversample

    k_ref = final_oversample(cfg)
    if k_ref != int(o.oversample):
        n_ref = int(o.P) * k_ref * int(o.pad_factor)
        peak = max(peak, train(n_ref, int(c.refine_batch) or c.batch), evals(n_ref))
    return float(peak + 0.3)


def _fmt_seconds(s: Optional[float]) -> str:
    if s is None or not math.isfinite(s):
        return "?"
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.1f} min"
    return f"{s / 3600:.1f} h"


# ================================================================================================
# run dirs: status, lock, log
# ================================================================================================

def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def _pid_alive(pid: Any) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _read_lock(lock: Path) -> dict:
    try:
        return json.loads(lock.read_text())
    except (OSError, ValueError):
        return {}


def lock_alive(lock: Path) -> bool:
    """True if ``lock`` exists and names a live process on this host."""
    if not lock.exists():
        return False
    info = _read_lock(lock)
    return info.get("host") == socket.gethostname() and _pid_alive(info.get("pid"))


def acquire_lock(lock: Path) -> bool:
    """Create ``lock`` atomically (O_EXCL); take over a stale lock (dead pid). False if held by a live process."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if lock_alive(lock):
                return False
            with contextlib.suppress(FileNotFoundError):
                lock.unlink()
            continue
        with os.fdopen(fd, "w") as f:
            json.dump({"pid": os.getpid(), "host": socket.gethostname(), "since": _now()}, f)
        return True
    return False


def release_lock(lock: Path) -> None:
    info = _read_lock(lock)
    if info.get("pid") == os.getpid() and info.get("host") == socket.gethostname():
        with contextlib.suppress(FileNotFoundError):
            lock.unlink()


def run_status(run_dir: Path) -> str:
    """done | running | error | partial (checkpoint or compiled result present) | pending."""
    run_dir = Path(run_dir)
    if (run_dir / "DONE").exists():
        return "done"
    if lock_alive(run_dir / "LOCK"):
        return "running"
    if (run_dir / "ERROR").exists():
        return "error"
    if (run_dir / "ckpt.pt").exists() or (run_dir / "compiled.pt").exists():
        return "partial"
    return "pending"


class RunLog:
    """print-compatible logger: ``[HH:MM:SS tag] message`` to stdout and appended (flushed) to ``path``."""

    def __init__(self, path: Optional[Path] = None, tag: str = "", echo: bool = True):
        self.path = Path(path) if path else None
        self.tag = tag
        self.echo = echo

    def __call__(self, *args: Any, sep: str = " ", **_ignored: Any) -> None:
        msg = sep.join(str(a) for a in args)
        stamp = _dt.datetime.now().strftime("%H:%M:%S")
        head = f"[{stamp}{' ' + self.tag if self.tag else ''}] "
        lines = [head + line for line in (msg.splitlines() or [""])]
        if self.echo:
            print("\n".join(lines), flush=True)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")


# ================================================================================================
# dependency registry
# ================================================================================================

_DEFAULT_IMPLS = {
    "load_matrix": ("owc.matrices", "load_matrix"),
    "baseline_table": ("owc.baselines", "baseline_table"),
    "equivalent_bits": ("owc.baselines", "equivalent_bits"),
    "quantize_rtn": ("owc.baselines", "quantize_rtn"),
    "compile_matrix": ("owc.compile", "compile_matrix"),
    "evaluate": ("owc.compile", "evaluate"),
    "compile_tiled": ("owc.tiling", "compile_tiled"),
    "compile_lowrank": ("owc.archs.lowrank", "compile_lowrank"),
    "monte_carlo": ("owc.noise", "monte_carlo"),
    "evaluate_bench": ("owc.bench", "evaluate_bench"),
    "export_plate_gds": ("owc.export_gds", "export_plate_gds"),
    "export_phase_png": ("owc.export_gds", "export_phase_png"),
}


class Registry:
    """Name -> callable, resolved lazily from ``_DEFAULT_IMPLS`` unless overridden (tests, experiments)."""

    def __init__(self, overrides: Optional[dict] = None):
        self.overrides: dict = dict(overrides or {})

    def get(self, name: str) -> Callable:
        if name in self.overrides:
            return self.overrides[name]
        if name not in _DEFAULT_IMPLS:
            raise KeyError(f"unknown registry entry {name!r}")
        mod, attr = _DEFAULT_IMPLS[name]
        return getattr(importlib.import_module(mod), attr)

    def available(self, name: str) -> bool:
        try:
            self.get(name)
            return True
        except (ImportError, AttributeError):
            return False

    def set(self, name: str, fn: Callable) -> None:
        self.overrides[name] = fn

    @contextlib.contextmanager
    def patched(self, **fns: Callable) -> Iterator["Registry"]:
        old = dict(self.overrides)
        self.overrides.update(fns)
        try:
            yield self
        finally:
            self.overrides = old


REGISTRY = Registry()


def _call(fn: Callable, *args: Any, _log: Optional[Callable] = None, **kwargs: Any) -> Any:
    """Call ``fn`` with the keyword arguments its signature accepts (all of them if it takes ``**kwargs``)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    params = list(sig.parameters.values())
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return fn(*args, **kwargs)
    names = {p.name for p in params if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                                  inspect.Parameter.KEYWORD_ONLY)}
    dropped = sorted(k for k in kwargs if k not in names)
    if dropped and _log is not None:
        _log(f"note: {getattr(fn, '__qualname__', fn)} does not take {dropped}; not passed")
    return fn(*args, **{k: v for k, v in kwargs.items() if k in names})


# ================================================================================================
# small helpers
# ================================================================================================

def _jsonable(x: Any) -> Any:
    """Convert tensors/arrays/dataclasses/paths to JSON-compatible Python objects (recursively)."""
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        return x
    if isinstance(x, complex):
        return {"re": x.real, "im": x.imag}
    if isinstance(x, (np.bool_, np.integer, np.floating)):
        return x.item()
    if isinstance(x, np.complexfloating):
        return {"re": float(x.real), "im": float(x.imag)}
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        if x.numel() == 1:
            return _jsonable(x.item())
        return _jsonable(x.numpy().tolist())
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if is_dataclass(x) and not isinstance(x, type):
        return _jsonable(dataclasses.asdict(x))
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (torch.device, torch.dtype)):
        return str(x)
    return repr(x)


def _atomic_write(path: Path, data: Union[str, bytes]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    if isinstance(data, bytes):
        tmp.write_bytes(data)
    else:
        tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)


def _write_json(path: Path, obj: Any) -> None:
    _atomic_write(path, json.dumps(_jsonable(obj), indent=2))


def _num(x: Any) -> Optional[float]:
    """float(x) for finite real scalars (tensors included), else None."""
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, torch.Tensor):
        if x.numel() != 1:
            return None
        x = x.item()
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _restore_table(t: dict) -> dict:
    """Baseline tables round-tripped through JSON: restore integer bit keys under 'rtn'."""
    t = dict(t)
    if isinstance(t.get("rtn"), dict):
        t["rtn"] = {(int(k) if re.fullmatch(r"-?\d+", str(k)) else k): v for k, v in t["rtn"].items()}
    return t


def ref_err(table: dict, name: str, metric: str) -> Optional[float]:
    """Reference error (fit_scale=False) of baseline ``name`` (int4_rtn, int3_rtn, gptq4, gptq3) in ``metric``."""
    entry = table.get(name)
    if entry is None and re.fullmatch(r"int\d+_rtn", name):
        entry = (table.get("rtn") or {}).get(int(name[3:-4]))
    if not isinstance(entry, dict):
        return None
    return _num(entry.get(metric))


def equivalent_bits_from_table(err: Optional[float], table: dict, metric: str,
                               registry: Optional[Registry] = None) -> Optional[float]:
    """INT-k (RTN g128) bit-width whose error equals ``err`` (owc.baselines, else owc.metrics on table['rtn'])."""
    if err is None:
        return None
    reg = registry or REGISTRY
    try:
        fn = reg.get("equivalent_bits")
        v = _num(fn(err, table, metric=metric))
        if v is not None:
            return v
    except Exception:
        pass
    from owc.metrics import equivalent_bits

    pts = sorted((int(b), _num(v.get(metric))) for b, v in (table.get("rtn") or {}).items()
                 if isinstance(v, dict) and _num(v.get(metric)) is not None)
    if len(pts) < 2:
        return None
    return float(equivalent_bits(err, [b for b, _ in pts], [e for _, e in pts]))


def matrix_id(spec: Any, shape: Optional[tuple] = None) -> str:
    """Stable human id of a matrix spec, e.g. ``smollm2/L15/q_proj`` or ``synthetic/gaussian/256x256/s0``."""
    if spec.source == "synthetic":
        m, n = shape or (spec.m, spec.n)
        extra = {"lowrank": f"/r{spec.rank}", "heavytail": f"/a{spec.alpha:g}"}.get(spec.kind, "")
        mid = f"synthetic/{spec.kind}/{m}x{n}{extra}/s{spec.seed}"
    elif spec.source == "file":
        mid = f"file/{Path(str(spec.path)).name}"
    else:
        mid = f"{spec.source}/L{spec.layer}/{spec.name}"
    if spec.block:
        mid += "/block" + "_".join(str(int(v)) for v in spec.block)
    return mid


def is_g1_matrix(spec: Any, shape: tuple) -> bool:
    """G1/G2 target: the full SmolLM2-135M q_proj (576 x 576), any layer (DESIGN §6)."""
    return spec.source == "smollm2" and spec.name == "q_proj" and not spec.block and tuple(shape) == (576, 576)


def noise_active(noise: Optional[NoiseConfig]) -> dict:
    """Noise sources set away from their ideal defaults (settings like recalibrate/adc_clip excluded)."""
    if noise is None:
        return {}
    ref = NoiseConfig()
    skip = {"recalibrate", "adc_clip"}
    return {f.name: getattr(noise, f.name) for f in fields(noise)
            if f.name not in skip and getattr(noise, f.name) != getattr(ref, f.name)}


def _systems_of(result: Any) -> list:
    """[(name, system)] of a compile result: one system, or one per tile."""
    syss = getattr(result, "systems", None)
    if syss:
        return [(f"t{i}", s) for i, s in enumerate(syss)]
    tiles = getattr(result, "tiles", None)
    if tiles:
        out = []
        for i, t in enumerate(tiles):
            s = getattr(t, "system", None)
            if s is None:
                s = getattr(getattr(t, "result", None), "system", None)
            if s is not None:
                out.append((f"t{i}", s))
        if out:
            return out
    s = getattr(result, "system", None)
    return [("", s)] if s is not None else []


def _phase_stacks(systems: list, levels: int) -> list:
    """Per phase-plate stack: {system, stack, phases (K,P,P) float32 raw, levels (K,P,P) uint8 or None}."""
    out = []
    for name, sysm in systems:
        if not hasattr(sysm, "phase_parameters"):
            continue
        params = [p.detach().float().cpu().numpy() for p in sysm.phase_parameters()]
        lv: list = [None] * len(params)
        if levels > 0 and hasattr(sysm, "quantized_levels"):
            got = sysm.quantized_levels()
            got = got if isinstance(got, (list, tuple)) else [got]
            lv = [g.detach().cpu().numpy() if isinstance(g, torch.Tensor) else np.asarray(g) for g in got]
        for s, ph in enumerate(params):
            if ph.ndim == 2:
                ph = ph[None]
            q = lv[s] if s < len(lv) else None
            if q is not None and q.ndim == 2:
                q = q[None]
            out.append({"system": name, "stack": s, "phases": ph.astype(np.float32),
                        "levels": None if q is None else q.astype(np.uint8 if levels <= 256 else np.uint16)})
    return out


def _gpu_sync(device: torch.device) -> None:
    """Synchronise before reading a timer, only for CUDA/ROCm runs (CPU runs never open a GPU context)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ================================================================================================
# pipeline stages
# ================================================================================================

@dataclass
class _Ctx:
    cfg: RunConfig
    run_dir: Path
    log: RunLog
    reg: Registry
    device: torch.device
    data_dir: Path
    cache_dir: Optional[Path]
    share_compile: bool
    sweep: str
    label: str
    hash: str
    ckey: str
    timings: dict = field(default_factory=dict)


def get_baselines(spec: Any, bundle: Any, data_dir: Path, reg: Registry, log: Callable) -> dict:
    """Baseline table of the matrix (cached as JSON per matrix spec + baseline code)."""
    key = baseline_key(spec)
    path = Path(data_dir) / "baselines" / f"{key}.json"
    if path.exists():
        try:
            table = _restore_table(json.loads(path.read_text())["table"])
            log(f"baselines: cache hit {path.name}")
            return table
        except (OSError, ValueError, KeyError) as e:
            log(f"baselines: unreadable cache {path.name} ({e!r}); recomputing")
    t0 = time.perf_counter()
    table = _call(reg.get("baseline_table"), bundle.W, X_eval=getattr(bundle, "X_eval", None),
                  X_calib=getattr(bundle, "X_train", None), _log=log)
    table = _restore_table(_jsonable(table))
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, {"key": key, "matrix": to_dict(spec), "created": _now(), "table": table})
    log(f"baselines: computed in {time.perf_counter() - t0:.1f} s -> {path.name}")
    return table


def _own_storage(obj: Any, depth: int = 0) -> Any:
    """Copy of a compile result for ``torch.save``: tensors (also inside plain containers and record objects
    such as CompileResult / tiles, down to depth 3) are cloned into their own storage.

    torch.save cannot serialise two tensors that view one storage with different dtypes, which is exactly the
    natural ``W_opt = C_opt.real`` (a float view of the complex effective matrix). nn.Modules are kept as they
    are (their parameters own their storage). The in-memory result is not modified."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if depth > 3 or isinstance(obj, (torch.nn.Module, str, bytes, type)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {k: _own_storage(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_own_storage(v, depth + 1) for v in obj]
    if isinstance(obj, tuple):
        items = [_own_storage(v, depth + 1) for v in obj]
        return type(obj)(*items) if hasattr(obj, "_fields") else tuple(items)
    if hasattr(obj, "__dict__"):
        try:
            new = copy.copy(obj)
            for k, v in vars(obj).items():
                setattr(new, k, _own_storage(v, depth + 1))
            return new
        except Exception:
            return obj
    return obj


def _compile(ctx: _Ctx, bundle: Any, baseline_err: Optional[float]) -> tuple:
    """Compile (or reuse a cached compile) -> (result, info dict)."""
    cfg, log, reg = ctx.cfg, ctx.log, ctx.reg
    run_compiled = ctx.run_dir / "compiled.pt"
    shared = (ctx.cache_dir / f"{ctx.ckey}_{_source_hash()}.pt") if ctx.cache_dir else None
    for src in (run_compiled, shared):
        if src is not None and src.exists():
            try:
                blob = torch.load(str(src), map_location=ctx.device, weights_only=False)
                if blob.get("source_hash") == _source_hash() and blob.get("compile_key") == ctx.ckey:
                    log(f"compile: reusing {src.name} (compile_key {ctx.ckey})")
                    info = dict(blob.get("info") or {})
                    info.update(cached=True, cache_file=str(src))
                    return blob["result"], info
                log(f"compile: ignoring stale {src.name}")
            except Exception as e:                       # corrupt / unpicklable: recompile
                log(f"compile: cannot load {src.name} ({e!r}); recompiling")

    ccfg = cfg.compile
    resumed = (ctx.run_dir / "ckpt.pt").exists()
    if resumed:
        log("compile: ckpt.pt present -> resuming (run_dir passed to the compiler)")
    kw = dict(X_train=getattr(bundle, "X_train", None), X_eval=getattr(bundle, "X_eval", None),
              noise=cfg.noise if ccfg.noise_train else None, baseline_err=baseline_err,
              device=ctx.device, run_dir=ctx.run_dir, log=log)
    if ctx.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(ctx.device)
    _gpu_sync(ctx.device)
    t0 = time.perf_counter()
    if cfg.tile:
        log(f"compile: tiled, tile={cfg.tile}, arch {cfg.arch}")
        result = _call(reg.get("compile_tiled"), bundle.W, cfg.tile, cfg.optics, ccfg, arch=cfg.arch,
                       arch_params=dict(cfg.arch_params) or None, _log=log, **kw)
    elif cfg.arch == "C":
        log(f"compile: arch C (low-rank + residual) {cfg.arch_params}")
        result = _call(reg.get("compile_lowrank"), bundle.W, cfg.optics, ccfg, _log=log,
                       **dict(cfg.arch_params), **kw)
    else:
        log(f"compile: arch {cfg.arch}, K={cfg.optics.K}, P={cfg.optics.P}, L={cfg.optics.levels}, "
            f"objective {ccfg.objective}, {ccfg.steps} steps")
        result = _call(reg.get("compile_matrix"), bundle.W, cfg.optics, ccfg, arch=cfg.arch,
                       arch_params=dict(cfg.arch_params) or None, _log=log, **kw)
    _gpu_sync(ctx.device)
    from owc.utils import gpu_mem_gb

    info = {"compile_s": time.perf_counter() - t0, "resumed": resumed, "cached": False,
            **(gpu_mem_gb() if ctx.device.type == "cuda" else {})}
    try:                                                 # post-compile stages may fail: keep the result
        buf = {"result": _own_storage(result), "info": info, "source_hash": _source_hash(),
               "compile_key": ctx.ckey}
        tmp = run_compiled.with_name("compiled.pt.tmp")
        torch.save(buf, str(tmp))
        os.replace(tmp, run_compiled)
    except Exception as e:
        log(f"compile: result not cacheable ({e!r}); a failed later stage will recompile")
        with contextlib.suppress(FileNotFoundError):
            run_compiled.with_name("compiled.pt.tmp").unlink()
    return result, info


def _collect_metrics(ctx: _Ctx, result: Any, bundle: Any, table: dict, metric: str, info: dict,
                     stacks: list) -> dict:
    cfg, reg, log = ctx.cfg, ctx.reg, ctx.log
    W = bundle.W
    M, N = int(W.shape[0]), int(W.shape[1])
    X_eval = getattr(bundle, "X_eval", None)
    rm = _jsonable(dict(getattr(result, "metrics", None) or {}))
    need = _num(rm.get("matrix_err")) is None or (X_eval is not None and _num(rm.get("act_err")) is None)
    if need and getattr(result, "system", None) is not None:
        try:
            ev = _call(reg.get("evaluate"), result.system, W, X_eval=X_eval, gain=cfg.compile.gain, _log=log)
            rm = {**_jsonable(ev), **{k: v for k, v in rm.items() if v is not None}}
        except Exception as e:
            log(f"metrics: evaluate() fallback failed ({e!r})")
    matrix_err, act_err = _num(rm.get("matrix_err")), _num(rm.get("act_err"))
    err = act_err if metric == "act" else matrix_err

    phase_pixels = int(sum(s["phases"].size for s in stacks))
    n_plates = int(sum(s["phases"].shape[0] for s in stacks))
    history = getattr(result, "history", None) or []
    steps_done = None
    if isinstance(history, list) and history and isinstance(history[-1], dict):
        steps_done = _num(history[-1].get("step"))
    scale = getattr(result, "scale", rm.get("scale"))
    spec = cfg.matrix
    s: dict = {
        "schema": 1, "sweep": ctx.sweep, "hash": ctx.hash, "compile_key": ctx.ckey, "label": ctx.label,
        "name": cfg.name, "notes": cfg.notes, "status": "done",
        "matrix_id": matrix_id(spec, (M, N)), "matrix_source": spec.source, "matrix_kind": spec.kind,
        "matrix_name": spec.name, "matrix_layer": spec.layer, "m": M, "n": N,
        "real_matrix": spec.source != "synthetic", "g1_matrix": is_g1_matrix(spec, (M, N)),
        "arch": cfg.arch, "objective": cfg.compile.objective, "metric": metric, "gain": cfg.compile.gain,
        "K": cfg.optics.K, "P": cfg.optics.P, "levels": cfg.optics.levels, "pitch_wl": cfg.optics.pitch_wl,
        "oversample": cfg.optics.oversample, "pad_factor": cfg.optics.pad_factor,
        "encoding": cfg.optics.encoding, "tile": cfg.tile, "n_tiles": len(_systems_of(result)) or None,
        "phase_pixels": phase_pixels, "n_plates": n_plates, "n_stacks": len(stacks),
        "free_phases_per_weight": (phase_pixels / float(M * N)) if phase_pixels
        else cfg.optics.free_phases_per_weight(M, N),
        "free_phases_per_weight_nominal": cfg.optics.free_phases_per_weight(M, N),
        "matrix_err": matrix_err, "act_err": act_err, "err": err,
        "bits_fro": equivalent_bits_from_table(matrix_err, table, "fro", reg),
        "bits_act": equivalent_bits_from_table(act_err, table, "act", reg),
    }
    s["bits"] = s["bits_act"] if metric == "act" else s["bits_fro"]
    for name in ("int4_rtn", "int3_rtn", "gptq4", "gptq3"):
        for mt in ("fro", "act"):
            s[f"{name}_{mt}"] = ref_err(table, name, mt)
    ref4 = s[f"int4_rtn_{metric}"]
    s["int4_ratio"] = (err / ref4) if (err is not None and ref4) else None
    for k in ("eta", "eta_signal", "eta_plane", "imag_frac"):
        s[k] = _num(rm.get(k))
    s["scale"] = _num(scale) if not isinstance(scale, (list, tuple)) else None
    s["pruned"] = bool(getattr(result, "pruned", rm.get("pruned", False)))
    s["steps"] = cfg.compile.steps
    s["steps_done"] = steps_done
    s["compile_s"] = _num(info.get("compile_s"))
    s["compile_cached"] = bool(info.get("cached"))
    s["resumed"] = bool(info.get("resumed"))
    s["gpu_peak_gb"] = _num(info.get("max_allocated_gb"))
    s["gpu_reserved_gb"] = _num(info.get("max_reserved_gb"))
    s["device"] = str(ctx.device)
    # field grid of the finished plates (a refinement stage moves them to compile.refine_oversample)
    from owc.transfer import final_oversample

    s["oversample_final"] = int(_num(rm.get("oversample_final")) or final_oversample(cfg))
    st1 = rm.get("stage1") if isinstance(rm.get("stage1"), dict) else None
    if st1:
        s["matrix_err_stage1"], s["act_err_stage1"] = _num(st1.get("matrix_err")), _num(st1.get("act_err"))
        ref = rm.get("refine") if isinstance(rm.get("refine"), dict) else {}
        s["matrix_err_transfer"], s["act_err_transfer"] = (_num(ref.get("transfer_matrix_err")),
                                                           _num(ref.get("transfer_act_err")))
    s["compile_metrics"] = rm
    return s


def _run_transfer(ctx: _Ctx, result: Any, bundle: Any, metric: str, s: dict, k: int) -> Optional[dict]:
    """Transfer check (owc.transfer): the finished plates on the oversample-``k`` grid. Never fails the run."""
    system = getattr(result, "system", None)
    s["check_oversample"] = int(k)
    if system is None:
        ctx.log("transfer: the compile result has no system; no grid check")
        s["check_error"] = "no system"
        return None
    try:
        from owc.transfer import transfer_metrics

        X_eval = getattr(bundle, "X_eval", None)
        tm = transfer_metrics(system, ctx.cfg, bundle.W, X_eval, oversample=int(k), device=ctx.device, log=ctx.log)
    except Exception as e:                       # OOM, missing module: the noise-free result still stands
        ctx.log(f"transfer: oversample-{k} check failed ({type(e).__name__}: {e}); continuing without it")
        s["check_error"] = f"{type(e).__name__}: {e}"
        if ctx.device.type == "cuda":
            torch.cuda.empty_cache()
        return None
    s["matrix_err_fine"], s["act_err_fine"] = _num(tm.get("matrix_err")), _num(tm.get("act_err"))
    s["err_fine"] = s["act_err_fine"] if metric == "act" else s["matrix_err_fine"]
    ref4 = s.get(f"int4_rtn_{metric}")
    s["int4_ratio_fine"] = (s["err_fine"] / ref4) if (s["err_fine"] is not None and ref4) else None
    s["eta_fine"] = _num(tm.get("eta"))
    s["check_s"] = _num(tm.get("seconds"))
    return tm


def _run_mc(ctx: _Ctx, result: Any, bundle: Any, metric: str, s: dict) -> Optional[dict]:
    cfg, log = ctx.cfg, ctx.log
    system = getattr(result, "system", None)
    if system is None:
        raise RuntimeError("Monte Carlo requested but the compile result has no 'system' (tiled results "
                           "must expose a combined system)")
    gen = torch.Generator().manual_seed(int(cfg.compile.seed) * 1_000_003 + 7)
    log(f"noise: Monte Carlo, {cfg.mc_draws} draws, active {noise_active(cfg.noise)}")
    # probes per effective-matrix batch under the compiler's memory budget (monte_carlo's default of 64 needs
    # ~20 GB on an oversample-4 P=576 grid)
    try:
        from owc.compile import eval_chunk

        chunk = eval_chunk(system, int(cfg.compile.probe_chunk))
    except Exception:
        chunk = int(cfg.compile.probe_chunk)
    t0 = time.perf_counter()
    mc = _call(ctx.reg.get("monte_carlo"), system, bundle.W, getattr(bundle, "X_eval", None), cfg.noise,
               cfg.mc_draws, gen, gain=cfg.compile.gain, chunk=chunk, _log=log)
    s["mc_s"] = time.perf_counter() - t0
    mc = mc if isinstance(mc, dict) else {"per_draw": list(mc)}
    per_draw = mc.get("per_draw") or []
    if per_draw:
        import pandas as pd

        rows = [_flat_row(r) if isinstance(r, dict) else {"err": _num(r)} for r in per_draw]
        pd.DataFrame(rows).to_parquet(ctx.run_dir / "mc.parquet")
    summ = {k: _jsonable(v) for k, v in mc.items() if k != "per_draw"}
    s["mc_draws"] = cfg.mc_draws
    for mt, key in (("fro", "matrix"), ("act", "act")):
        d = summ.get(key) if isinstance(summ.get(key), dict) else {}
        s[f"mc_median_{mt}"] = _num(d.get("median"))
        s[f"mc_p95_{mt}"] = _num(d.get("p95"))
    s["mc_median"] = s[f"mc_median_{metric}"]
    s["mc_p95"] = s[f"mc_p95_{metric}"]
    ref4 = s.get(f"int4_rtn_{metric}")
    s["mc_ratio"] = (s["mc_median"] / ref4) if (s["mc_median"] is not None and ref4) else None
    log(f"noise: median {metric} err {s['mc_median']}, p95 {s['mc_p95']} ({s['mc_s']:.1f} s)")
    return summ


def _bench_error(res: Any, metric: str) -> Optional[float]:
    if not isinstance(res, dict):
        return _num(res)
    keys = ("act_err", "matrix_err") if metric == "act" else ("matrix_err", "act_err")
    for k in (*keys, "err", "bench_err", "error", "median"):
        v = res.get(k)
        if isinstance(v, dict):
            v = v.get("median")
        if _num(v) is not None:
            return _num(v)
    for k in ("metrics", "bench"):
        if isinstance(res.get(k), dict):
            v = _bench_error(res[k], metric)
            if v is not None:
                return v
    return None


def _run_bench(ctx: _Ctx, result: Any, bundle: Any, metric: str, s: dict) -> Any:
    cfg, log = ctx.cfg, ctx.log
    gen = torch.Generator().manual_seed(int(cfg.compile.seed) * 1_000_003 + 11)
    log("bench: evaluating bench-mode emulation (SLM + DMD + camera)")
    t0 = time.perf_counter()
    # owc.bench names the metrics "act" / "matrix" (the runner's "fro" is its "matrix")
    res = _call(ctx.reg.get("evaluate_bench"), result=result, system=getattr(result, "system", None),
                W=bundle.W, X_eval=getattr(bundle, "X_eval", None), X_train=getattr(bundle, "X_train", None),
                bench=cfg.bench, bench_cfg=cfg.bench, bcfg=cfg.bench, cfg=cfg, optics=cfg.optics,
                ccfg=cfg.compile, noise=cfg.noise, generator=gen, device=ctx.device, run_dir=ctx.run_dir,
                log=log, metric="matrix" if metric == "fro" else metric, _log=log)
    s["bench_s"] = time.perf_counter() - t0
    res_j = _jsonable(res)
    s["bench_err"] = _bench_error(res_j, metric)
    s["bench_ratio"] = (s["bench_err"] / s["err"]) if (s["bench_err"] is not None and s["err"]) else None
    log(f"bench: {metric} err {s['bench_err']} (glass {s['err']})")
    return res_j


def _flat_row(d: dict, prefix: str = "") -> dict:
    """Flatten a history / per-draw record into parquet-friendly scalars (non-scalars -> JSON text)."""
    out: dict = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat_row(v, key + "."))
            continue
        if isinstance(v, torch.Tensor) and v.numel() == 1:
            v = v.item()
        if isinstance(v, (np.generic,)):
            v = v.item()
        if v is None or isinstance(v, (bool, int, float, str)):
            out[key] = v
        else:
            out[key] = json.dumps(_jsonable(v))
    return out


def _tile_info(t: Any) -> Any:
    """Small JSON description of one tile (position/size scalars only, never tensors or systems)."""
    if isinstance(t, (list, tuple)) and all(isinstance(v, (int, np.integer)) for v in t):
        return [int(v) for v in t]
    info = {}
    for k in ("r0", "c0", "m", "n", "row", "col", "rows", "cols", "block", "spec", "scale", "matrix_err",
              "act_err"):
        v = getattr(t, k, None)
        if isinstance(v, torch.Tensor) and v.numel() == 1:
            v = v.item()
        if isinstance(v, (int, float, str, bool, np.integer, np.floating)):
            info[k] = _jsonable(v)
        elif isinstance(v, (list, tuple)) and len(v) <= 8 and all(isinstance(x, (int, float)) for x in v):
            info[k] = list(v)
    return info or type(t).__name__


def _write_artefacts(ctx: _Ctx, result: Any, stacks: list, systems: list) -> dict:
    """phases.npy, levels.npy, plate PNGs, history.parquet, scale.json, layout.json."""
    import pandas as pd

    run_dir, cfg = ctx.run_dir, ctx.cfg
    layout: dict = {"stacks": [], "phases_npy": "raw continuous phase parameters (rad, unwrapped; physical "
                                                "phase = value mod 2 pi), float32, plates concatenated",
                    "levels_npy": "quantised level indices, plates concatenated (axis 0)"}
    if stacks:
        same = len({s["phases"].shape[1:] for s in stacks}) == 1
        start = 0
        for s in stacks:
            k = s["phases"].shape[0]
            layout["stacks"].append({"system": s["system"], "stack": s["stack"], "plates": [start, start + k],
                                     "shape": list(s["phases"].shape)})
            start += k
        if same:
            np.save(run_dir / "phases.npy", np.concatenate([s["phases"] for s in stacks], axis=0))
            if all(s["levels"] is not None for s in stacks):
                np.save(run_dir / "levels.npy", np.concatenate([s["levels"] for s in stacks], axis=0))
        else:
            np.savez_compressed(run_dir / "phases_stacks.npz",
                                **{f"{s['system']}s{s['stack']}": s["phases"] for s in stacks})
            layout["phases_npy"] = "stacks differ in shape: see phases_stacks.npz"
        plates_dir = run_dir / "plates"
        export_png = ctx.reg.get("export_phase_png")
        for s in stacks:
            tag = f"{s['system']}s{s['stack']}"
            for k in range(s["phases"].shape[0]):
                if s["levels"] is not None:
                    export_png(s["levels"][k], cfg.optics.levels, plates_dir / f"{tag}_k{k}.png")
                else:                                     # continuous: 16-bit phase, L = 65536
                    q = np.mod(np.rint(np.mod(s["phases"][k], 2 * np.pi) / (2 * np.pi) * 65536), 65536)
                    export_png(q.astype(np.int64), 65536, plates_dir / f"{tag}_k{k}.png")
    try:
        layout["describe"] = _jsonable(systems[0][1].describe()) if systems and hasattr(systems[0][1], "describe") \
            else None
    except Exception as e:
        layout["describe"] = f"describe() failed: {e!r}"
    layout["n_systems"] = len(systems)
    tiles = getattr(result, "tiles", None)
    if isinstance(tiles, (list, tuple)) and tiles:
        layout["tiles"] = [_tile_info(t) for t in tiles]
    # complex effective matrices (DESIGN §1: y = scale * Re(C z)) so that models.swap can build
    # OpticalLinear layers from a finished run without recompiling
    C = getattr(result, "C_opt", None)
    if isinstance(C, torch.Tensor):
        np.save(run_dir / "C_opt.npy", C.detach().cpu().to(torch.complex64).numpy())
        layout["C_opt_npy"] = "complex64 (M, N_lift) effective matrix C; y = scale * Re(C z), z = lift(x)"
    if isinstance(tiles, (list, tuple)) and tiles:
        arrs = {}
        for i, t in enumerate(tiles):
            Ct = getattr(t, "C_opt", None)
            if Ct is None:
                Ct = getattr(getattr(t, "result", None), "C_opt", None)
            if isinstance(Ct, torch.Tensor):
                arrs[f"t{i}"] = Ct.detach().cpu().to(torch.complex64).numpy()
                st = getattr(t, "scale", None)
                if st is None:
                    st = getattr(getattr(t, "result", None), "scale", None)
                if st is not None:               # the tile's detector gain: scalar or per output (m,)
                    arrs[f"s{i}"] = np.asarray(_jsonable(st), dtype=np.float64)
        if arrs:
            np.savez_compressed(run_dir / "C_tiles.npz", **arrs)
            layout["C_tiles_npz"] = ("per-tile complex effective matrices t<i> and detector gains s<i> (scalar or "
                                     "(m,)): y[r0:r0+m] += s<i> * Re(t<i> lift(x[c0:c0+n])); positions in 'tiles'")
    # the compiled device's state: owc.transfer rebuilds the system from it on any field grid (G3 with static
    # noise, transfer checks), see owc/transfer.py
    sysm = getattr(result, "system", None)
    if isinstance(sysm, torch.nn.Module):
        try:
            from owc.transfer import SYSTEM_FILE, save_system

            save_system(sysm, run_dir / SYSTEM_FILE, cfg)
            layout["system_pt"] = "system state for owc.transfer.load_run / rebuild (state_dict + tile boxes)"
        except Exception as e:                           # diagnostics only: the run's numbers are unaffected
            ctx.log(f"artefacts: could not save {e!r}")
    _write_json(run_dir / "layout.json", layout)

    scale = getattr(result, "scale", None)
    _write_json(run_dir / "scale.json", {"scale": _jsonable(scale), "gain": cfg.compile.gain,
                                         "convention": "y = scale * W_opt x (DESIGN §1)"})
    hist = getattr(result, "history", None)
    if hist is not None:
        if isinstance(hist, pd.DataFrame):
            df = hist
        else:
            df = pd.DataFrame([_flat_row(h) for h in hist if isinstance(h, dict)])
        df.to_parquet(run_dir / "history.parquet")
    return layout


def _export_gds(ctx: _Ctx, stacks: list, systems: list) -> dict:
    cfg, log = ctx.cfg, ctx.log
    L = cfg.optics.levels
    if L <= 0:
        log("gds: optics.levels = 0 (continuous phases) -> nothing to export")
        return {"skipped": "continuous phases"}
    pitch = cfg.optics.pitch
    try:
        desc = systems[0][1].describe() if systems and hasattr(systems[0][1], "describe") else {}
        pitch = float(desc.get("plate_pitch", desc.get("pitch", pitch))) if isinstance(desc, dict) else pitch
    except Exception:
        pass
    export = ctx.reg.get("export_plate_gds")
    gds_dir = ctx.run_dir / "gds"
    gds_dir.mkdir(exist_ok=True)
    plates = []
    for s in stacks:
        if s["levels"] is None:
            continue
        tag = f"{s['system']}s{s['stack']}"
        for k in range(s["levels"].shape[0]):
            name = f"{tag}_k{k}".upper()
            side = export(s["levels"][k], L, pitch, gds_dir / f"{tag}_k{k}.gds", cfg.optics.wavelength,
                          cell_name=f"{ctx.hash[:6].upper()}_{name}")
            plates.append({"file": f"gds/{tag}_k{k}.gds", "polygons": (side or {}).get("polygons_total")})
    index = {"plates": plates, "L": L, "pitch_m": pitch, "wavelength_m": cfg.optics.wavelength,
             "polygons_total": int(sum(p["polygons"] or 0 for p in plates))}
    _write_json(gds_dir / "index.json", index)
    log(f"gds: {len(plates)} plates, {index['polygons_total']} polygons -> gds/")
    return index


def compute_gates(s: dict) -> dict:
    """Per-run gate flags (DESIGN §6). 'pass' compares this run; 'eligible' says whether it counts for the gate
    (G1/G2 need the full SmolLM2 q_proj and quantised phases; G2 needs >= 32 Monte Carlo draws). Runs of pipeline
    checks (a sweep name containing "smoke", e.g. configs/g3_smoke.yaml on the real q_proj) are never eligible."""
    metric = s.get("metric", "fro")
    plumbing = "smoke" in str(s.get("sweep") or "").lower()
    quantised = (s.get("levels") or 0) > 0
    g1_matrix = bool(s.get("g1_matrix"))

    def _cmp(err: Optional[float], ref: Optional[float], factor: float = 1.0) -> Optional[bool]:
        return None if (err is None or ref is None) else bool(err <= factor * ref)

    # G1 on the physical plates: the error on the compile grid AND, when the transfer check ran, on the finer
    # check grid (an oversample-2 compile overstates the plates' accuracy ~2x; owc/compile.py "Grid refinement")
    ref1 = s.get(f"int4_rtn_{metric}")
    p_grid = _cmp(s.get("err"), ref1)
    p_fine = _cmp(s.get("err_fine"), ref1)
    os_fin = s.get("oversample_final") or s.get("oversample") or 0
    g1 = {"eligible": g1_matrix and quantised and not plumbing, "metric": metric, "err": s.get("err"),
          "ref": ref1, "pass": p_grid if (p_grid is None or p_fine is None) else (p_grid and p_fine),
          "pass_compile_grid": p_grid, "err_fine": s.get("err_fine"), "fine_pass": p_fine,
          "oversample": os_fin, "check_oversample": s.get("check_oversample"),
          "converged_grid": bool(os_fin >= 4 or (s.get("err_fine") is not None
                                                 and (s.get("check_oversample") or 0) >= 4)),
          "fro_pass": _cmp(s.get("matrix_err"), s.get("int4_rtn_fro")),
          "act_pass": _cmp(s.get("act_err"), s.get("int4_rtn_act"))}
    if s.get("mc_median") is not None or s.get("mc_draws"):
        g2 = {"eligible": g1_matrix and quantised and not plumbing and (s.get("mc_draws") or 0) >= 32,
              "metric": metric,
              "median": s.get("mc_median"), "ref": s.get(f"int4_rtn_{metric}"), "factor": 1.5,
              "pass": _cmp(s.get("mc_median"), s.get(f"int4_rtn_{metric}"), 1.5),
              "corner": s.get("noise_tag") == "G2-corner", "noise_active": s.get("noise_active"),
              # the Monte Carlo runs on the compile grid: oversample 2 inherits its ~2x optimism
              "oversample": os_fin, "converged_grid": bool(os_fin >= 4)}
    else:
        g2 = {"eligible": False, "pass": None, "reason": "no Monte Carlo in this run"}
    if s.get("bench_err") is not None:
        g4 = {"eligible": not plumbing, "metric": metric, "bench_err": s.get("bench_err"), "glass_err": s.get("err"),
              "factor": 2.0, "pass": _cmp(s.get("bench_err"), s.get("err"), 2.0),
              "g1_matrix": g1_matrix}
    else:
        g4 = {"eligible": False, "pass": None, "reason": "no bench evaluation in this run"}
    if plumbing:
        for g in (g1, g2, g4):
            g["plumbing"] = True
    return {"G1": g1, "G2": g2, "G4": g4}


# ================================================================================================
# plots
# ================================================================================================

def _plt():
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    return plt


def _ref_lines(ax: Any, refs: list, horizontal: bool = True) -> list:
    """Dashed muted reference (threshold) lines, each with a direct label: at the right edge for horizontal
    lines, rotated along the line inside the top of the axes for vertical ones. Returns the label artists
    (pass them to ``_spread_labels`` once the layout is final)."""
    styles = [(0, (5, 3)), (0, (2, 2)), (0, (6, 2, 1, 2))]
    anns = []
    for i, (name, v) in enumerate(refs):
        if v is None or not math.isfinite(v):
            continue
        ls = styles[i % len(styles)]
        if horizontal:
            ax.axhline(v, color=INK["muted"], lw=1.0, ls=ls, zorder=1)
            a = ax.annotate(name, xy=(1.0, v), xycoords=("axes fraction", "data"), xytext=(3, 0),
                            textcoords="offset points", va="center", ha="left", fontsize=8,
                            color=INK["secondary"])
        else:
            ax.axvline(v, color=INK["muted"], lw=1.0, ls=ls, zorder=1)
            a = ax.annotate(name, xy=(v, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -3),
                            textcoords="offset points", va="top", ha="left", rotation=90, fontsize=8,
                            color=INK["secondary"])
        a._owc_ref = (float(v), horizontal)
        anns.append(a)
    return anns


def _spread_labels(anns: list, min_px: float = 11.0) -> None:
    """Move reference-line labels apart in display space so that lines closer than ``min_px`` pixels do not
    overprint their labels (call after the final layout, i.e. after tight_layout)."""
    groups: dict = {}
    for a in anns:
        groups.setdefault((id(a.axes), a._owc_ref[1]), []).append(a)
    for (_, horiz), items in groups.items():
        ax = items[0].axes
        x0, y0 = ax.get_xlim()[0], ax.get_ylim()[0]

        def disp(a: Any) -> float:
            v = a._owc_ref[0]
            return float(ax.transData.transform((x0, v))[1] if horiz else ax.transData.transform((v, y0))[0])

        items.sort(key=disp)
        prev = -math.inf
        for a in items:
            p = disp(a)
            q = max(p, prev + min_px)
            shift = (q - p) * 72.0 / ax.figure.dpi
            dx, dy = a.xyann
            a.xyann = (dx, dy + shift) if horiz else (dx + shift, dy)
            prev = q


def _make_plots(ctx: _Ctx, result: Any, bundle: Any, table: dict, metric: str, stacks: list,
                s: dict, mc: Optional[dict]) -> list:
    plt = _plt()
    import pandas as pd

    pdir = ctx.run_dir / "plots"
    pdir.mkdir(exist_ok=True)
    made = []
    refs = [("INT4-RTN", s.get(f"int4_rtn_{metric}")), ("INT3-RTN", s.get(f"int3_rtn_{metric}")),
            ("GPTQ-INT4", s.get(f"gptq4_{metric}"))]
    with plt.rc_context(PLOT_STYLE):
        # 1. training curve
        hp = ctx.run_dir / "history.parquet"
        if hp.exists():
            h = pd.read_parquet(hp)
            ycols = [c for c in ("act_err", "matrix_err", "eval_err", "err", "loss", "train_loss")
                     if c in h.columns and pd.api.types.is_numeric_dtype(h[c]) and h[c].notna().any()]
            if "step" in h.columns and ycols:
                has_beta = "beta" in h.columns and h["beta"].notna().any()
                fig, axes = plt.subplots(2 if has_beta else 1, 1, figsize=(6.4, 4.8 if has_beta else 3.6),
                                         sharex=True, squeeze=False,
                                         gridspec_kw={"height_ratios": [3, 1]} if has_beta else None)
                ax = axes[0, 0]
                for i, c in enumerate(ycols):
                    ok = h[c].notna() & (h[c] > 0)
                    ax.plot(h.loc[ok, "step"], h.loc[ok, c], color=PALETTE[i % 8], marker=MARKERS[i % 8],
                            ms=4, label=c)
                if "stage" in h.columns and (h["stage"] == "refine").any():     # grid-refinement stage
                    x0 = float(h.loc[h["stage"] == "refine", "step"].min())
                    k_ref = s.get("oversample_final")
                    ax.axvline(x0, color=INK["muted"], lw=1.0, ls=(0, (2, 2)), zorder=1)
                    ax.annotate(f"refine, oversample {k_ref}", xy=(x0, 1.0), xycoords=("data", "axes fraction"),
                                xytext=(3, -10), textcoords="offset points", fontsize=8, color=INK["secondary"])
                e_fine = s.get("err_fine")
                if e_fine is not None and e_fine > 0 and "step" in h.columns:
                    ax.plot([float(h["step"].max())], [e_fine], ls="none", marker="*", ms=11,
                            color=INK["primary"], label=f"{metric} err, oversample-{s.get('check_oversample')} check")
                ax.set_yscale("log")
                ax.set_ylabel("relative error")
                anns = _ref_lines(ax, refs)
                ax.legend(loc="upper right")
                ax.set_title(f"{ctx.sweep}/{ctx.hash}  {ctx.label}"[:90], loc="left", fontsize=9)
                if has_beta:
                    axb = axes[1, 0]
                    axb.plot(h["step"], h["beta"], color=PALETTE[0])
                    axb.set_ylabel("quant. blend beta")
                    axb.set_ylim(-0.05, 1.05)
                axes[-1, 0].set_xlabel("step")
                fig.tight_layout()
                _spread_labels(anns)
                fig.savefig(pdir / "training_curve.png")
                plt.close(fig)
                made.append("training_curve.png")

        W_opt, W_t = getattr(result, "W_opt", None), getattr(result, "W_target", None)
        scale = getattr(result, "scale", None)
        if isinstance(W_opt, torch.Tensor) and isinstance(W_t, torch.Tensor) and W_opt.shape == W_t.shape:
            Wo = W_opt.detach().double().cpu()
            Wo = Wo.real if Wo.is_complex() else Wo
            Wt = W_t.detach().double().cpu()
            if isinstance(scale, torch.Tensor) and scale.numel() == Wo.shape[0]:
                sWo = scale.detach().double().cpu().reshape(-1, 1) * Wo
            else:
                sv = _num(scale)
                sWo = (sv if sv is not None else 1.0) * Wo
            x, y = Wt.flatten().numpy(), sWo.flatten().numpy()
            rng = np.random.default_rng(0)
            sel = rng.choice(x.size, size=min(x.size, 20000), replace=False)
            # 2. scatter W vs s W_opt (single series)
            fig, ax = plt.subplots(figsize=(4.6, 4.4))
            ax.scatter(x[sel], y[sel], s=3, alpha=0.35, color=PALETTE[0], linewidths=0, rasterized=True)
            lim = float(np.abs(np.concatenate([x[sel], y[sel]])).max()) * 1.05 or 1.0
            ax.plot([-lim, lim], [-lim, lim], color=INK["muted"], lw=1.0)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.set_xlabel("target weight W")
            ax.set_ylabel("optical s * W_opt")
            ax.set_title(f"matrix err {s.get('matrix_err') or float('nan'):.4g}", loc="left")
            fig.tight_layout()
            fig.savefig(pdir / "scatter.png")
            plt.close(fig)
            made.append("scatter.png")
            # 3. elementwise error histogram, optical vs INT4-RTN
            rms = float(np.sqrt(np.mean(x ** 2))) or 1.0
            e_opt = (y - x) / rms
            series = [("optical", e_opt)]
            try:
                Wq = ctx.reg.get("quantize_rtn")(bundle.W.detach(), 4)
                e4 = ((Wq.detach().double().cpu() - bundle.W.detach().double().cpu()) / rms).flatten().numpy()
                series.append(("INT4-RTN g128", e4))
            except Exception:
                pass
            fig, ax = plt.subplots(figsize=(6.0, 3.6))
            lo, hi = np.percentile(np.concatenate([e for _, e in series]), [0.1, 99.9])
            bins = np.linspace(lo, hi, int(np.clip(np.sqrt(x.size), 10, 120)) + 1)   # ~sqrt(n) bins
            for i, (name, e) in enumerate(series):
                ax.hist(e, bins=bins, histtype="step", lw=1.5, color=PALETTE[i], density=True, label=name)
            ax.set_xlabel("elementwise error / RMS(W)")
            ax.set_ylabel("density")
            if len(series) > 1:
                ax.legend(loc="upper right")
            fig.tight_layout()
            fig.savefig(pdir / "error_hist.png")
            plt.close(fig)
            made.append("error_hist.png")

        # 4. phase maps (first stack, up to 8 plates); phase is cyclic -> cyclic colormap
        if stacks:
            st = stacks[0]
            L = ctx.cfg.optics.levels
            maps = (st["levels"].astype(np.float64) * 2 * np.pi / L) if st["levels"] is not None \
                else np.mod(st["phases"], 2 * np.pi)
            k = min(maps.shape[0], 8)
            cols = min(k, 4)
            rows = int(math.ceil(k / cols))
            fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols + 0.8, 2.6 * rows), squeeze=False)
            im = None
            for i in range(rows * cols):
                ax = axes[i // cols, i % cols]
                ax.axis("off")
                if i < k:
                    im = ax.imshow(maps[i], cmap="twilight", vmin=0, vmax=2 * np.pi, interpolation="nearest")
                    ax.set_title(f"{st['system']}s{st['stack']} plate {i + 1}", fontsize=8)
            if im is not None:
                cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, ticks=[0, np.pi, 2 * np.pi])
                cb.ax.set_yticklabels(["0", "pi", "2 pi"])
                cb.set_label("phase (rad)")
            fig.savefig(pdir / "phase_maps.png")
            plt.close(fig)
            made.append("phase_maps.png")

        # 5. Monte Carlo error distribution
        mp = ctx.run_dir / "mc.parquet"
        if mc is not None and mp.exists():
            d = pd.read_parquet(mp)
            col = next((c for c in (("act_err", "matrix_err") if metric == "act" else ("matrix_err", "act_err"))
                        if c in d.columns), None)
            if col is not None and d[col].notna().any():
                fig, ax = plt.subplots(figsize=(6.0, 3.4))
                ax.hist(d[col].dropna(), bins=min(30, max(5, len(d) // 2)), color=PALETTE[0], alpha=0.85,
                        edgecolor=INK["surface"], linewidth=1.0)
                r4 = s.get(f"int4_rtn_{metric}")
                anns = _ref_lines(ax, [("INT4", r4), ("1.5x INT4 (G2)", 1.5 * r4 if r4 else None),
                                       ("noise-free", s.get("err"))], horizontal=False)
                ax.set_xlabel(f"{col} per device draw")
                ax.set_ylabel("draws")
                from matplotlib.ticker import MaxNLocator

                ax.yaxis.set_major_locator(MaxNLocator(integer=True))
                fig.tight_layout()
                _spread_labels(anns)
                fig.savefig(pdir / "mc_hist.png")
                plt.close(fig)
                made.append("mc_hist.png")
    return made


# ================================================================================================
# one run
# ================================================================================================

def _pipeline(ctx: _Ctx) -> dict:
    cfg, log, reg, run_dir = ctx.cfg, ctx.log, ctx.reg, ctx.run_dir
    t_start = time.perf_counter()
    from owc.utils import provenance, seed_all

    seed_all(int(cfg.compile.seed))
    _atomic_write(run_dir / "config.yaml", dump_yaml(to_dict(cfg)))
    prov = {**provenance(), "config_hash": ctx.hash, "compile_key": ctx.ckey, "sweep": ctx.sweep,
            "label": ctx.label, "host": socket.gethostname(), "pid": os.getpid(), "python": sys.version.split()[0],
            "numpy": np.__version__, "argv": sys.argv, "started": _now(), "device_used": str(ctx.device)}
    _write_json(run_dir / "provenance.json", prov)

    t0 = time.perf_counter()
    bundle = _call(reg.get("load_matrix"), cfg.matrix, device=ctx.device, _log=log)
    W = bundle.W
    M, N = int(W.shape[0]), int(W.shape[1])
    X_eval = getattr(bundle, "X_eval", None)
    log(f"matrix: {matrix_id(cfg.matrix, (M, N))} {M}x{N}, X_train "
        f"{None if getattr(bundle, 'X_train', None) is None else tuple(bundle.X_train.shape)}, X_eval "
        f"{None if X_eval is None else tuple(X_eval.shape)} ({time.perf_counter() - t0:.1f} s)")

    table = get_baselines(cfg.matrix, bundle, ctx.data_dir, reg, log)
    metric = "act" if (cfg.compile.objective == "activation" and X_eval is not None
                       and ref_err(table, "int4_rtn", "act") is not None) else "fro"
    if cfg.compile.objective == "activation" and metric == "fro":
        log("note: activation objective without activations for this matrix -> metrics in the matrix (fro) metric")
    baseline_err = ref_err(table, "int4_rtn", metric)
    log(f"baselines: INT4-RTN {metric} = {baseline_err}, INT3-RTN = {ref_err(table, 'int3_rtn', metric)}, "
        f"GPTQ-INT4 = {ref_err(table, 'gptq4', metric)}")

    result, info = _compile(ctx, bundle, baseline_err)
    systems = _systems_of(result)
    stacks = _phase_stacks(systems, cfg.optics.levels)
    s = _collect_metrics(ctx, result, bundle, table, metric, info, stacks)
    s["noise_active"] = noise_active(cfg.noise)
    s["noise_tag"] = "G2-corner" if "g2-corner" in (cfg.notes or "").lower() else ""
    s["mc_draws"] = 0
    log(f"result: matrix_err {s['matrix_err']}, act_err {s['act_err']}, {metric} ratio vs INT4 "
        f"{s['int4_ratio']}, bits {s['bits']}, eta {s['eta']}, fppw {s['free_phases_per_weight']:.3g}"
        f"{', PRUNED' if s['pruned'] else ''}")

    _write_artefacts(ctx, result, stacks, systems)
    # interim record: if a later stage fails, the noise-free result is still inspectable
    _write_json(run_dir / "metrics.json", {**s, "status": "partial", "baselines": table})
    from owc.transfer import resolve_check_oversample

    check = None
    k_check = resolve_check_oversample(cfg)
    if k_check > 0:
        check = _run_transfer(ctx, result, bundle, metric, s, k_check)
    mc = None
    if cfg.noise is not None and cfg.mc_draws > 0:
        mc = _run_mc(ctx, result, bundle, metric, s)
    bench = None
    if cfg.bench is not None:
        bench = _run_bench(ctx, result, bundle, metric, s)
    gds = None
    if cfg.export_gds:
        gds = _export_gds(ctx, stacks, systems)
        s["gds_plates"] = len(gds.get("plates", [])) if isinstance(gds, dict) else 0
        s["gds_polygons"] = gds.get("polygons_total") if isinstance(gds, dict) else None
    try:
        s["plots"] = _make_plots(ctx, result, bundle, table, metric, stacks, s, mc)
    except Exception as e:                                # diagnostics only: never fail a run on a plot
        log(f"plots: failed ({e!r})")
        s["plots"] = []
    s["gates"] = compute_gates(s)
    s["total_s"] = time.perf_counter() - t_start
    s["finished"] = _now()
    s["started"] = prov["started"]
    s["estimate_s"] = estimate_seconds(cfg)
    s["baselines"] = table
    s["check"] = _jsonable(check)
    s["mc"] = mc
    s["bench"] = bench
    s["gds"] = gds
    s["matrix_meta"] = _jsonable(getattr(bundle, "meta", None))
    _write_json(run_dir / "metrics.json", s)
    g = s["gates"]
    log(f"gates: G1 {g['G1']['pass']} (eligible {g['G1']['eligible']}), G2 {g['G2']['pass']}, "
        f"G4 {g['G4']['pass']}; total {s['total_s']:.1f} s")
    return s


def _store_compile(compiled: Path, cdir: Path, ckey: str, log: Callable) -> None:
    """Move a run's compiled.pt into the shared cache (atomic rename) and drop stale same-key entries."""
    cdir.mkdir(parents=True, exist_ok=True)
    dst = cdir / f"{ckey}_{_source_hash()}.pt"
    for old in cdir.glob(f"{ckey}_*.pt"):
        if old != dst:
            with contextlib.suppress(OSError):
                old.unlink()
    try:
        os.replace(compiled, dst)
    except OSError:                                      # e.g. cross-device: copy then remove
        shutil.copyfile(compiled, dst)
        compiled.unlink()
    log(f"compile kept for reuse: {dst.name}")


def run_one(cfg: RunConfig, run_dir: PathLike, *, sweep: str = "", label: str = "",
            registry: Optional[Registry] = None, device: Optional[Union[str, torch.device]] = None,
            data_dir: Optional[PathLike] = None, cache_dir: Optional[PathLike] = None,
            share_compile: bool = False, keep_compile_min: float = 10.0, force: bool = False,
            echo: bool = True) -> dict:
    """Run one resolved config in ``run_dir`` (DESIGN §5 layout).

    With ``cache_dir`` set, the compile result is kept in ``cache_dir`` when other runs of the plan share its
    compile key (``share_compile``) or when compiling took at least ``keep_compile_min`` minutes (expensive
    design points recur across sweeps); otherwise ``compiled.pt`` is deleted on DONE.
    Returns ``{"status": "done" | "skipped" | "locked" | "error", "metrics": dict | None, "error": str | None,
    "seconds": float}``. Exceptions are caught (traceback -> ``run_dir/ERROR``); KeyboardInterrupt and
    SystemExit propagate after releasing the lock (the run stays resumable).
    """
    from owc.utils import get_device

    run_dir = Path(run_dir)
    cfg = normalize_config(cfg)
    h = config_hash(cfg)
    if (run_dir / "DONE").exists() and not force:
        return {"status": "skipped", "metrics": None, "error": None, "seconds": 0.0}
    if force and run_dir.exists():
        if lock_alive(run_dir / "LOCK"):
            return {"status": "locked", "metrics": None, "error": None, "seconds": 0.0}
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = run_dir / "LOCK"
    if not acquire_lock(lock):
        return {"status": "locked", "metrics": None, "error": None, "seconds": 0.0}
    log = RunLog(run_dir / "log.txt", tag=f"{sweep}/{h[:6]}" if sweep else h[:6], echo=echo)
    dev = torch.device(device) if device is not None else get_device()
    reg = registry or REGISTRY
    ckey = compile_key(cfg)
    cdir = Path(cache_dir) if cache_dir else None
    if cdir is not None and share_compile:
        cdir.mkdir(parents=True, exist_ok=True)
    ctx = _Ctx(cfg=cfg, run_dir=run_dir, log=log, reg=reg, device=dev,
               data_dir=Path(data_dir) if data_dir else REPO_ROOT / "data",
               cache_dir=cdir, share_compile=share_compile, sweep=sweep, label=label or cfg.name, hash=h,
               ckey=ckey)
    t0 = time.perf_counter()
    try:
        err_file = run_dir / "ERROR"
        if err_file.exists():
            os.replace(err_file, run_dir / "ERROR.prev")
            log("retrying after a previous error (see ERROR.prev)")
        log(f"run {h} start: {label or cfg.name} on {dev}")
        metrics = _pipeline(ctx)
        compiled = run_dir / "compiled.pt"
        slow = (metrics.get("compile_s") or 0.0) >= 60.0 * keep_compile_min
        if cdir is not None and compiled.exists() and (share_compile or slow):
            _store_compile(compiled, cdir, ckey, log)
        for leftover in (compiled, run_dir / "ckpt.pt"):
            with contextlib.suppress(FileNotFoundError):
                leftover.unlink()
        shutil.rmtree(run_dir / "refine", ignore_errors=True)      # grid-refinement stage checkpoint
        _write_json(run_dir / "DONE", {"finished": _now(), "hash": h, "seconds": time.perf_counter() - t0})
        log(f"run {h} DONE in {time.perf_counter() - t0:.1f} s")
        return {"status": "done", "metrics": metrics, "error": None, "seconds": time.perf_counter() - t0}
    except (KeyboardInterrupt, SystemExit):
        log("interrupted; the run stays resumable")
        raise
    except Exception as e:
        tb = traceback.format_exc()
        _atomic_write(run_dir / "ERROR", f"{_now()} {type(e).__name__}: {e}\n\n{tb}")
        log(f"ERROR {type(e).__name__}: {e}\n{tb}")
        return {"status": "error", "metrics": None, "error": f"{type(e).__name__}: {e}",
                "seconds": time.perf_counter() - t0}
    finally:
        release_lock(lock)
        gc.collect()
        if torch.cuda.is_initialized():                 # hand freed blocks back to the shared GPU
            torch.cuda.empty_cache()


# ================================================================================================
# sweeps / CLI
# ================================================================================================

def find_done_elsewhere(runs_dir: Path, sweep: str, h: str) -> Optional[Path]:
    """A finished run of the identical config (same hash) in another sweep, if any."""
    for d in sorted(Path(runs_dir).glob(f"*/{h}")):
        if d.parent.name != sweep and not d.parent.name.startswith(("_", ".")) and (d / "DONE").exists():
            return d
    return None


def adopt_run(src: Path, run_dir: Path, cfg: RunConfig, sweep: str, label: str) -> None:
    """Copy a finished identical run (same config hash) from another sweep instead of recomputing it.

    name/notes are not part of the hash, so config.yaml, the sweep/label fields and the notes-dependent G2
    corner tag are rewritten for this sweep."""
    if run_dir.exists():
        shutil.rmtree(run_dir)
    shutil.copytree(src, run_dir, ignore=shutil.ignore_patterns("LOCK", "*.tmp", "ckpt.pt", "compiled.pt",
                                                                "ERROR*", "refine"))
    cfg = normalize_config(cfg)
    _atomic_write(run_dir / "config.yaml", dump_yaml(to_dict(cfg)))
    m = json.loads((run_dir / "metrics.json").read_text())
    m.update(sweep=sweep, label=label, name=cfg.name, notes=cfg.notes, copied_from=str(src),
             noise_tag="G2-corner" if "g2-corner" in (cfg.notes or "").lower() else "")
    m["gates"] = compute_gates(m)
    _write_json(run_dir / "metrics.json", m)
    RunLog(run_dir / "log.txt", echo=False)(f"copied from {src} (identical config {config_hash(cfg)})")
    _write_json(run_dir / "DONE", {"finished": _now(), "hash": config_hash(cfg), "copied_from": str(src)})


def _write_sweep_index(runs_dir: Path, sw: Sweep, runs: list) -> None:
    d = runs_dir / sw.name
    d.mkdir(parents=True, exist_ok=True)
    idx_path = d / "_sweep.json"
    old = {}
    if idx_path.exists():
        with contextlib.suppress(OSError, ValueError):
            old = json.loads(idx_path.read_text())
    known = {r["hash"]: r for r in old.get("runs", [])}
    for r in runs:
        known[r.hash] = {"hash": r.hash, "label": r.label, "index": r.index, "compile_key": r.compile_key,
                         "estimate_s": estimate_seconds(r.cfg)}
    _write_json(idx_path, {"name": sw.name, "source": str(sw.path) if sw.path else None,
                           "description": sw.description, "updated": _now(), "runs": list(known.values())})


def run_sweeps(sweeps: Sequence[Union[PathLike, Sweep]], runs_dir: PathLike = "runs", *, dry_run: bool = False,
               only: Sequence[str] = (), max_runs: Optional[int] = None, force: bool = False,
               device: Optional[str] = None, data_dir: Optional[PathLike] = None,
               max_hours: Optional[float] = None, compile_cache: bool = True, keep_compile_min: float = 10.0,
               registry: Optional[Registry] = None, echo: bool = True) -> dict:
    """Expand and execute sweeps. Returns counts {done, skipped, error, locked, pending, planned} + per-run list.

    A pending config that already finished in another sweep (same hash) is copied, not recomputed (unless
    ``force``). See ``run_one`` for the compile cache (``compile_cache``, ``keep_compile_min``)."""
    runs_dir = Path(runs_dir)
    out = print if echo else (lambda *a, **k: None)
    sws = [s if isinstance(s, Sweep) else load_sweep(s) for s in sweeps]
    plan = []
    for sw in sws:
        for r in expand(sw, log=out):
            plan.append((sw, r))
    prefixes = [p for o in only for p in str(o).split(",") if p]
    if prefixes:
        plan = [(sw, r) for sw, r in plan if any(r.hash.startswith(p) for p in prefixes)]
    key_count: dict = {}
    for _, r in plan:
        key_count[r.compile_key] = key_count.get(r.compile_key, 0) + 1
    counts = {"done": 0, "skipped": 0, "error": 0, "locked": 0, "pending": 0, "planned": len(plan), "runs": []}

    if dry_run:
        total = 0.0
        seen_keys: set = set()
        cache_dir = runs_dir / "_cache" / "compiled"
        out(f"{'#':>4}  {'sweep':<20} {'hash':<10}  {'status':<8} {'estimate':>9} {'GPU GB':>6}  label")
        for i, (sw, r) in enumerate(plan):
            st = run_status(runs_dir / sw.name / r.hash)
            if st != "done" and not force and find_done_elsewhere(runs_dir, sw.name, r.hash) is not None:
                st = "copy"                                   # identical config finished in another sweep
            parts = estimate_parts(r.cfg)
            est = None
            if parts is not None:
                reuse = (r.compile_key in seen_keys and compile_cache) or \
                    (compile_cache and any(cache_dir.glob(f"{r.compile_key}_*.pt")))
                est = (0.0 if reuse else parts[0]) + parts[1]
                if st not in ("done", "copy"):
                    total += est
            seen_keys.add(r.compile_key)
            shared = " [shared compile]" if key_count[r.compile_key] > 1 else ""
            mem = estimate_memory_gb(r.cfg)
            out(f"{i + 1:>4}  {sw.name:<20} {r.hash:<10}  {st:<8} {_fmt_seconds(est):>9} {mem:>6.1f}  "
                f"{r.label}{shared}")
            counts["runs"].append({"sweep": sw.name, "hash": r.hash, "status": st, "label": r.label,
                                   "estimate_s": est, "memory_gb": mem})
        out(f"{len(plan)} runs; estimated remaining compute ~{_fmt_seconds(total)} "
            f"(FFT model, DESIGN §0; each shared compile counted once)")
        counts["estimate_s"] = total
        return counts

    for sw in sws:
        _write_sweep_index(runs_dir, sw, [r for s2, r in plan if s2 is sw])
    cache_dir = (runs_dir / "_cache" / "compiled") if compile_cache else None
    if force and cache_dir is not None and cache_dir.exists():
        # --force recomputes: drop shared compiles of the selected configs once, so that runs of this
        # invocation that share a compile key still share the fresh compile
        for key in key_count:
            for f in cache_dir.glob(f"{key}_*.pt"):
                f.unlink()
    deadline = time.time() + max_hours * 3600 if max_hours else None
    executed = 0
    for i, (sw, r) in enumerate(plan):
        run_dir = runs_dir / sw.name / r.hash
        st = run_status(run_dir)
        if st == "done" and not force:
            counts["skipped"] += 1
            counts["runs"].append({"sweep": sw.name, "hash": r.hash, "status": "skipped"})
            continue
        if st == "running":
            out(f"[runner] {sw.name}/{r.hash} is running in another process; skipped")
            counts["locked"] += 1
            continue
        if not force:
            src = find_done_elsewhere(runs_dir, sw.name, r.hash)
            if src is not None:
                try:
                    adopt_run(src, run_dir, r.cfg, sw.name, r.label)
                    out(f"[runner] {sw.name}/{r.hash}: identical config already finished in {src}; copied")
                    counts["done"] += 1
                    counts["runs"].append({"sweep": sw.name, "hash": r.hash, "status": "copied"})
                    continue
                except Exception as e:
                    out(f"[runner] {sw.name}/{r.hash}: could not copy {src} ({e!r}); running it")
        if max_runs is not None and executed >= max_runs:
            counts["pending"] += 1
            continue
        if deadline is not None and time.time() >= deadline:
            counts["pending"] += 1
            continue
        out(f"[runner] ({i + 1}/{len(plan)}) {sw.name}/{r.hash}  {r.label}  (estimate {_fmt_seconds(estimate_seconds(r.cfg))})")
        res = run_one(r.cfg, run_dir, sweep=sw.name, label=r.label, registry=registry, device=device,
                      data_dir=data_dir, cache_dir=cache_dir,
                      share_compile=compile_cache and key_count[r.compile_key] > 1,
                      keep_compile_min=keep_compile_min, force=force, echo=echo)
        executed += 1
        counts[res["status"] if res["status"] in counts else "error"] += 1
        counts["runs"].append({"sweep": sw.name, "hash": r.hash, "status": res["status"], "error": res["error"]})
    out(f"[runner] finished: {counts['done']} done, {counts['skipped']} already done, {counts['error']} errors, "
        f"{counts['locked']} running elsewhere, {counts['pending']} not started (limits)")
    return counts


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m owc.runner", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sweeps", nargs="+", help="sweep YAML files (processed in order)")
    p.add_argument("--dry-run", action="store_true", help="list resolved runs, status and time estimates only")
    p.add_argument("--only", action="append", default=[], metavar="HASHPREFIX",
                   help="run only configs whose hash starts with this prefix (repeatable, comma-separated ok)")
    p.add_argument("--max-runs", type=int, default=None, help="execute at most N runs (DONE runs not counted)")
    p.add_argument("--force", action="store_true", help="delete and recompute selected runs even if DONE")
    p.add_argument("--runs-dir", default="runs", help="root of the run directories (default: runs)")
    p.add_argument("--data-dir", default=str(REPO_ROOT / "data"), help="cache root (baselines)")
    p.add_argument("--device", default=None, help="torch device (default: OWC_DEVICE or cuda if available)")
    p.add_argument("--max-hours", type=float, default=None, help="do not start new runs after H hours")
    p.add_argument("--no-compile-cache", action="store_true", help="never share compiles between runs")
    p.add_argument("--keep-compile-min", type=float, default=10.0,
                   help="keep compiles that took at least this many minutes in runs/_cache for reuse (default 10)")
    args = p.parse_args(argv)
    counts = run_sweeps(args.sweeps, args.runs_dir, dry_run=args.dry_run, only=args.only,
                        max_runs=args.max_runs, force=args.force, device=args.device, data_dir=args.data_dir,
                        max_hours=args.max_hours, compile_cache=not args.no_compile_cache,
                        keep_compile_min=args.keep_compile_min)
    return 1 if counts.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
