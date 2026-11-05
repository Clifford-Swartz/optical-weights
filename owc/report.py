"""Morning report: collect ``runs/**/metrics.json`` (+ ``config.yaml``) and write a Markdown summary.

    python -m owc.report [--runs-dir runs] [--out reports] [--date YYYY-MM-DD]

Writes ``<out>/<date>_summary.md``, ``<out>/<date>_summary.csv`` (one row per run, the table twin of every
chart) and ``<out>/<date>_*.png``. Sections (each degrades to a short note when its data is missing):

* run status per sweep, gate table G1-G4 (DESIGN §6; G3 from ``reports/g3_*.json`` written by models.swap),
  best result per matrix;
* capacity curves (§8.1): error vs free phases per weight ``K P^2 / (m n)`` (log-x), one line per
  (arch, K, objective), INT4-RTN / INT3-RTN / GPTQ-INT4 reference lines, and the capacity knee: the smallest
  phases/weight whose error reaches INT4-RTN, interpolated log-log between the bracketing points;
* architectures, precision (§8.2), pitch (§8.3), geometry (§8.4), tile size (§8.5), noise tolerances (§7),
  bench mode (G4), efficiency;
* cost-tally feedback (§14), errors, and a rule-based proposed next sweep with a YAML snippet.

Section membership follows sweep-name prefixes (``capacity*``/``archs*``, ``precision*``, ``pitch*``,
``geometry*``, ``tiles*``, ``noise*``, ``bench*``); gates, best results, noise tolerances and efficiency use
every finished run. Compiles shared by several runs (same compile key) are counted once in noise-free tables.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from owc import runner
from owc.runner import INK, MARKERS, PALETTE, PLOT_STYLE

PathLike = Union[str, Path]
H_PLANCK = 6.62607015e-34
C_LIGHT = 299792458.0
G2_FACTOR = 1.5

# noise sources where *larger* values are *better* (bits, photons); every other source: larger = worse
_HIGHER_IS_BETTER = {"enc_bits", "adc_bits", "photons"}
_NOISE_UNITS = {"etch_sigma": "rad", "level_offset": "rad", "shift_px": "px", "rotation_mrad": "mrad",
                "gap_rel": "rel", "wavelength_drift": "m", "edge_rounding": "pitch", "enc_amp_sigma": "rel",
                "enc_phase_sigma": "rad", "ref_phase_sigma": "rad", "enc_bits": "bit", "photons": "photons",
                "read_noise": "sqrt-photon", "adc_bits": "bit", "ref_phase_jitter": "rad"}


# ================================================================================================
# collection
# ================================================================================================

def _scalar(v: Any) -> bool:
    return v is None or isinstance(v, (bool, int, float, str))


def _first_line(path: Path) -> str:
    try:
        return path.read_text(errors="replace").strip().splitlines()[0][:300]
    except (OSError, IndexError):
        return ""


def collect(runs_dir: PathLike) -> pd.DataFrame:
    """One row per run directory under ``runs_dir/<sweep>/<hash>/`` (metrics.json scalars, flattened gates,
    ``cfg.*`` config fields, status). Empty DataFrame if there are no runs."""
    runs_dir = Path(runs_dir)
    rows = []
    if not runs_dir.exists():
        return pd.DataFrame()
    labels: dict = {}
    for idx in runs_dir.glob("*/_sweep.json"):
        try:
            for r in json.loads(idx.read_text()).get("runs", []):
                labels[(idx.parent.name, r["hash"])] = r.get("label")
        except (OSError, ValueError, KeyError):
            pass
    run_dirs = set()
    for marker in ("metrics.json", "ERROR", "config.yaml", "DONE"):
        for p in runs_dir.rglob(marker):
            if not any(part.startswith(("_", ".")) for part in p.relative_to(runs_dir).parts[:-1]):
                run_dirs.add(p.parent)
    for d in sorted(run_dirs):
        rel = d.relative_to(runs_dir)
        sweep = rel.parts[0] if len(rel.parts) > 1 else ""
        row: dict = {"sweep": sweep, "hash": d.name, "run_dir": str(rel).replace("\\", "/"),
                     "status": runner.run_status(d), "label": labels.get((sweep, d.name))}
        mp = d / "metrics.json"
        if mp.exists():
            try:
                m = json.loads(mp.read_text())
            except (OSError, ValueError):
                m = {}
            if isinstance(m, dict) and m.get("gates") is not None:
                # gate flags under the current rules (runner.compute_gates is the single definition)
                try:
                    m["gates"] = runner.compute_gates(m)
                except Exception:
                    pass
            for k, v in m.items():
                if _scalar(v) and k != "status":
                    row[k] = v
            row["metrics_status"] = m.get("status")
            for g, gd in (m.get("gates") or {}).items():
                if isinstance(gd, dict):
                    for k, v in gd.items():
                        if _scalar(v):
                            row[f"{g}_{k}"] = v
            row["noise_active"] = m.get("noise_active") or {}
        cp = d / "config.yaml"
        if cp.exists():
            try:
                cfg = runner.load_yaml(cp)
                for k, v in runner.flatten_overrides(cfg or {}).items():
                    row[f"cfg.{k}"] = v if _scalar(v) else json.dumps(v)
            except Exception:
                pass
        if row["status"] == "error":
            row["error"] = _first_line(d / "ERROR")
        if row.get("label") is None:
            row["label"] = (row.get("cfg.name") or "").split("/", 1)[-1] or d.name
        rows.append(row)
    df = pd.DataFrame(rows)
    if "noise_active" not in df.columns and len(df):
        df["noise_active"] = [{} for _ in range(len(df))]
    return df


def _col(df: pd.DataFrame, name: str, default: Any = None) -> pd.Series:
    return df[name] if name in df.columns else pd.Series([default] * len(df), index=df.index, dtype=object)


def _true(s: pd.Series) -> pd.Series:
    return s.map(lambda v: bool(v) if isinstance(v, (bool, np.bool_)) else False)


def _num(v: Any) -> Optional[float]:
    return runner._num(v)


def _done(df: pd.DataFrame) -> pd.DataFrame:
    """Finished runs with results. Pipeline-check sweeps (name containing "smoke": configs/smoke.yaml,
    configs/g3_smoke.yaml) are not results: they appear under Run status only."""
    if df.empty or "status" not in df.columns:
        return df.iloc[0:0]
    d = df[(df["status"] == "done") & _col(df, "err").notna()]
    return d[~_col(d, "sweep", "").astype(str).str.lower().str.contains("smoke")]


def _dedupe_compile(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per compile key (noise-free numbers are identical across runs sharing a compile)."""
    if df.empty or "compile_key" not in df.columns:
        return df
    d = df.copy()
    d["_mc"] = _col(d, "mc_draws", 0).fillna(0)
    d = d.sort_values(["_mc"]).drop_duplicates(subset=["compile_key"], keep="first")
    return d.drop(columns=["_mc"])


def _prefix(df: pd.DataFrame, *prefixes: str) -> pd.DataFrame:
    if df.empty:
        return df
    return df[df["sweep"].astype(str).str.startswith(prefixes)]


# ================================================================================================
# formatting
# ================================================================================================

def _f(v: Any, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if pd.isna(v):
            return "-"
        return f"{float(v):.{nd}g}"
    s = str(v)
    return s if s and s != "nan" and s != "None" else "-"


def _md_table(rows: list, headers: list) -> str:
    if not rows:
        return "_none_\n"
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "/") for c in r) + " |")
    return "\n".join(out) + "\n"


def _series_name(r: pd.Series) -> str:
    name = f"{r.get('arch', '?')} K={_f(r.get('K'))} {r.get('objective', '')}"
    if r.get("cfg.compile.noise_train") is True:
        name += " +noise-train"
    t = _num(r.get("tile"))
    if t:
        name += f" tile={int(t)}"
    return name


def _noise_str(d: Any) -> str:
    if not isinstance(d, dict) or not d:
        return "ideal"
    return ", ".join(f"{k}={_f(v, 3)}" for k, v in d.items())


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:60]


# ================================================================================================
# plotting
# ================================================================================================

def _plt():
    return runner._plt()


def _refs_for(df: pd.DataFrame, metric: str) -> list:
    out = []
    for name, col in (("INT4-RTN", f"int4_rtn_{metric}"), ("INT3-RTN", f"int3_rtn_{metric}"),
                      ("GPTQ-INT4", f"gptq4_{metric}")):
        v = _col(df, col).dropna()
        out.append((name, float(v.iloc[0]) if len(v) else None))
    return out


def _series_colors(series: list) -> dict:
    """Fixed categorical order by series name; series 8+ fold into a muted 'other'."""
    cmap = {}
    for i, s in enumerate(series):
        cmap[s] = (PALETTE[i], MARKERS[i]) if i < 8 else (INK["muted"], ".")
    return cmap


def plot_capacity(df_m: pd.DataFrame, title: str, path: Path) -> Optional[Path]:
    """Error vs free phases per weight (log-log), panels for act and fro metrics, lines per series."""
    plt = _plt()
    panels = [(c, m) for c, m in (("act_err", "act"), ("matrix_err", "fro")) if _col(df_m, c).notna().any()]
    if not panels or df_m.empty:
        return None
    df_m = df_m.assign(_series=df_m.apply(_series_name, axis=1))
    counts = df_m.groupby("_series").size().sort_values(ascending=False)
    series = sorted(counts.index[:8]) + sorted(counts.index[8:])
    colors = _series_colors(series)
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.4), squeeze=False)
        anns: list = []
        for pi, (col, metric) in enumerate(panels):
            ax = axes[0, pi]
            other_drawn = False
            for s in series:
                d = df_m[(df_m["_series"] == s) & df_m[col].notna()].sort_values("free_phases_per_weight")
                if d.empty:
                    continue
                c, mk = colors[s]
                lab = s if c != INK["muted"] else (None if other_drawn else "other series")
                other_drawn |= c == INK["muted"]
                ax.plot(d["free_phases_per_weight"], d[col], color=c, marker=mk,
                        lw=1.5 if c != INK["muted"] else 1.0, label=lab)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("free phases per weight  K P^2 / (m n)")
            ax.set_ylabel(f"relative error ({metric})")
            anns += runner._ref_lines(ax, _refs_for(df_m, metric))
            ax.set_title(f"{title} - {metric}", loc="left")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if len(set(labels)) >= 2:
            ncol = min(len(labels), 4)
            rows = int(math.ceil(len(labels) / ncol))
            fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=8, bbox_to_anchor=(0.5, 0.0))
            fig.tight_layout(rect=(0, 0.05 + 0.055 * rows, 1, 1))
        else:
            fig.tight_layout()
        runner._spread_labels(anns)
        fig.savefig(path)
        plt.close(fig)
    return path


def plot_xy(groups: list, xlabel: str, ylabel: str, title: str, path: Path, logx: bool = False,
            logy: bool = True, refs: Optional[list] = None, invert_x: bool = False) -> Optional[Path]:
    """Generic line chart: groups = [(name, x array, y array)] (<= 8 drawn in the fixed palette order)."""
    plt = _plt()
    groups = [g for g in groups if len(g[1])]
    if not groups:
        return None
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for i, (name, x, y) in enumerate(groups[:8]):
            order = np.argsort(np.asarray(x, dtype=float))
            ax.plot(np.asarray(x, float)[order], np.asarray(y, float)[order], color=PALETTE[i],
                    marker=MARKERS[i], label=name)
        xs = sorted({float(v) for _, x, _ in groups for v in np.asarray(x, float) if np.isfinite(v)})
        if logx:
            pow2 = all(v > 0 and abs(math.log2(v) - round(math.log2(v))) < 1e-9 for v in xs)
            ax.set_xscale("log", base=2 if pow2 else 10)
            if 0 < len(xs) <= 8:                          # few settings (L, pitch, tile): label them plainly
                from matplotlib.ticker import NullFormatter, NullLocator

                ax.set_xticks(xs)
                ax.set_xticklabels([_f(v, 4) for v in xs])
                ax.xaxis.set_minor_locator(NullLocator())
                ax.xaxis.set_minor_formatter(NullFormatter())
        if logy:
            ax.set_yscale("log")
        if invert_x:
            ax.invert_xaxis()
        anns = runner._ref_lines(ax, refs) if refs else []
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        if len(groups) >= 2:
            ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        runner._spread_labels(anns)
        fig.savefig(path)
        plt.close(fig)
    return path


def plot_noise(tol: dict, path: Path) -> Optional[Path]:
    """Small multiples: Monte Carlo median error / INT4 vs severity, one panel per noise source."""
    plt = _plt()
    items = [(k, v) for k, v in tol.items() if len(v["points"]) >= 1]
    if not items:
        return None
    cols = min(4, len(items))
    rows = int(math.ceil(len(items) / cols))
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 2.6 * rows), squeeze=False)
        for i in range(rows * cols):
            ax = axes[i // cols, i % cols]
            if i >= len(items):
                ax.axis("off")
                continue
            src, v = items[i]
            pts = sorted(v["points"])
            x = np.array([p[0] for p in pts], float)
            y = np.array([p[1] for p in pts], float)
            ax.plot(x, y, color=PALETTE[0], marker="o", ms=5)
            if len(x) > 1 and x.min() > 0 and x.max() / x.min() > 20:
                ax.set_xscale("log")
            ax.axhline(1.0, color=INK["muted"], lw=1.0, ls=(0, (5, 3)))
            ax.axhline(G2_FACTOR, color=INK["secondary"], lw=1.0, ls=(0, (2, 2)))
            ax.set_title(src, loc="left", fontsize=9)
            ax.set_xlabel(_NOISE_UNITS.get(src.split(" ")[0], ""), fontsize=8)
            if i % cols == 0:
                ax.set_ylabel("MC median / INT4")
        fig.suptitle("noise tolerance (dashed: INT4 = 1.0; dotted: G2 limit 1.5)", x=0.01, ha="left", fontsize=9)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    return path


def plot_eta(df: pd.DataFrame, path: Path) -> Optional[Path]:
    """Strip plot of optical efficiency per architecture (position encodes arch; one color)."""
    plt = _plt()
    d = df[_col(df, "eta").notna()]
    if d.empty:
        return None
    archs = sorted(d["arch"].astype(str).unique())
    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(5.0, 3.4))
        rng = np.random.default_rng(0)
        for i, a in enumerate(archs):
            y = d[d["arch"].astype(str) == a]["eta"].astype(float).to_numpy()
            ax.scatter(i + rng.uniform(-0.15, 0.15, size=y.size), y, s=28, color=PALETTE[0],
                       edgecolors=INK["surface"], linewidths=1.0, alpha=0.9)
        ax.set_xticks(range(len(archs)))
        ax.set_xticklabels([f"arch {a}" for a in archs])
        ax.set_xlim(-0.6, len(archs) - 0.4)                 # fixed slot per category (jitter +-0.15)
        ax.grid(axis="x", visible=False)
        ax.set_yscale("log")
        ax.set_ylabel("eta (detected / input power)")
        ax.set_title("optical efficiency per run", loc="left")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    return path


# ================================================================================================
# analysis
# ================================================================================================

def knee(points: list, ref: float) -> dict:
    """Capacity knee of one series: smallest x with err(x) <= ref.

    ``points`` = [(fppw, err)]. Between the last failing point (x0, r0 = err0/ref > 1) and the first passing
    point (x1, r1 <= 1), log r is interpolated linearly in log x: ``log x* = log x0 + log r0 / (log r0 - log r1)
    * (log x1 - log x0)``. Returns {"value", "kind": "interp" | "upper" (first point already passes) |
    "none" (never reaches ref), "best_ratio"}."""
    pts = sorted((float(x), float(e)) for x, e in points if x and e and x > 0 and e > 0)
    if not pts or not ref:
        return {"value": None, "kind": "none", "best_ratio": None}
    ratios = [(x, e / ref) for x, e in pts]
    best = min(r for _, r in ratios)
    for i, (x, r) in enumerate(ratios):
        if r <= 1.0:
            if i == 0:
                return {"value": x, "kind": "upper", "best_ratio": best}
            x0, r0 = ratios[i - 1]
            if r0 <= 1.0 or x0 == x:
                return {"value": x, "kind": "upper", "best_ratio": best}
            lr0, lr1 = math.log(r0), math.log(max(r, 1e-300))
            t = lr0 / (lr0 - lr1) if lr0 != lr1 else 1.0
            return {"value": math.exp(math.log(x0) + t * (math.log(x) - math.log(x0))), "kind": "interp",
                    "best_ratio": best}
    return {"value": None, "kind": "none", "best_ratio": best, "max_x": pts[-1][0]}


def capacity_knees(cap: pd.DataFrame) -> list:
    """Knee per (matrix, metric, series) from noise-free, quantised runs."""
    out = []
    if cap.empty:
        return out
    cap = cap.assign(_series=cap.apply(_series_name, axis=1))
    for (mid, s), d in cap.groupby(["matrix_id", "_series"]):
        for col, metric in (("act_err", "act"), ("matrix_err", "fro")):
            ref = _col(d, f"int4_rtn_{metric}").dropna()
            dd = d[d[col].notna()]
            if dd.empty or ref.empty:
                continue
            k = knee(list(zip(dd["free_phases_per_weight"], dd[col])), float(ref.iloc[0]))
            out.append({"matrix_id": mid, "series": s, "metric": metric, "K": int(dd["K"].iloc[0]),
                        "arch": dd["arch"].iloc[0], "points": len(dd), **k,
                        "objective": dd["objective"].iloc[0], "tile": _num(dd["tile"].iloc[0])
                        if "tile" in dd.columns else None})
    return out


def noise_tolerances(mc: pd.DataFrame) -> dict:
    """One-at-a-time noise sweeps -> per source: points [(severity, median/INT4)], tolerance (worst passing
    severity before the first G2 failure, ordered from mild to severe)."""
    res: dict = {}
    for _, r in mc.iterrows():
        act = r.get("noise_active")
        if not isinstance(act, dict) or not act or _num(r.get("mc_ratio")) is None:
            continue
        keys = set(act)
        if len(keys) == 1:
            src = next(iter(keys))
        elif keys == {"photons", "read_noise"}:
            src = f"read_noise (photons={_f(act['photons'], 3)})"
        else:
            continue
        sev_key = src.split(" ")[0]
        sev = _num(act.get(sev_key))
        if sev is None:
            continue
        key = f"{src} @ {r.get('matrix_id')}"
        res.setdefault(key, {"source": sev_key, "label": src, "matrix_id": r.get("matrix_id"), "points": [],
                             "runs": [], "draws": None, "g1_matrix": bool(r.get("g1_matrix") is True)})
        res[key]["points"].append((sev, float(r["mc_ratio"])))
        res[key]["runs"].append(r.get("run_dir"))
        d = _num(r.get("mc_draws"))
        if d is not None:
            res[key]["draws"] = int(d) if res[key]["draws"] is None else min(res[key]["draws"], int(d))
    for key, v in res.items():
        better_high = v["source"] in _HIGHER_IS_BETTER
        pts = sorted(v["points"], key=lambda p: -p[0] if better_high else p[0])    # mild -> severe
        tol, fail = None, None
        for sev, ratio in pts:
            if ratio <= G2_FACTOR:
                tol = sev
            else:
                fail = sev
                break
        v["tolerance"] = tol
        v["first_fail"] = fail
        v["direction"] = ">=" if better_high else "<="
    return res


def preferred_tolerances(tol: dict, min_draws: int = 32) -> dict:
    """One entry per noise source: G2-grade evidence (>= min_draws draws) first, then the G1 matrix, then the
    matrix with the most severity points."""
    best: dict = {}
    for v in tol.values():
        rank = ((v.get("draws") or 0) >= min_draws, v.get("g1_matrix", False), len(v["points"]))
        cur = best.get(v["label"])
        if cur is None or rank > cur[0]:
            best[v["label"]] = (rank, v)
    return {k: r[1] for k, r in best.items()}


def _read_json_safe(p: Path) -> dict:
    try:
        d = json.loads(Path(p).read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def g3_status(reports_dir: Path) -> dict:
    """G3 (DESIGN §6) from ``reports/g3_*.json`` (models.swap).

    Understood layouts, newest file first wins for explicit flags:
    * an explicit boolean ``G3`` / ``pass`` / ``g3_pass`` (top level or under ``gates``/``result``);
    * per-layer results ``{"layers": {"<L>": {"delta": {"optical_all": dPPL, ...}, "g3_threshold_delta":
      dPPL_INT4-RTN(all linears)}}}``: PASS if some layer's optical full-layer increase <= its INT4-RTN
      increase (thresholds may come from another file, e.g. ``g3_baselines.json``). A layer's ``g3_delta``
      (``owc.g3``: the noisy delta when noise was evaluated) takes precedence over the ``delta`` entries; layers
      with ``"complete": false`` (not every linear optical) and files with ``"smoke": true`` never count;
    * top-level ``ppl_base`` / ``ppl_optical`` / ``ppl_int4``;
    * ``g3_baselines.json`` alone (``models.swap baselines``) holds only the INT4-RTN reference: NOT RUN, with
      the reference deltas as evidence.
    """
    files = sorted(reports_dir.glob("g3_*.json"), key=lambda p: p.stat().st_mtime) if reports_dir.exists() else []
    if not files:
        return {"status": "NOT RUN", "evidence": "no reports/g3_*.json (run the models.swap layer-swap evaluation)"}
    thresholds: dict = {}
    optical: dict = {}
    flag, flag_file, triple = None, None, None
    for f in files:                                               # oldest -> newest: newer values win
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or d.get("smoke") is True:       # plumbing checks are never gate evidence
            continue
        lower = {k.lower(): v for k, v in runner.flatten_overrides(d).items()}
        for k in ("g3", "pass", "passed", "g3_pass", "gates.g3", "gate.g3", "result.pass", "result.g3"):
            if isinstance(lower.get(k), bool):
                flag, flag_file = lower[k], f.name
                break
        for layer, e in (d.get("layers") or {}).items():
            if not isinstance(e, dict):
                continue
            delta = e.get("delta") if isinstance(e.get("delta"), dict) else {}
            thr = _num(e.get("g3_threshold_delta"))
            thr = thr if thr is not None else _num(delta.get("rtn4_all"))
            if thr is not None:
                thresholds[str(layer)] = thr
            if e.get("complete") is False:                          # not every linear optical: no G3 claim
                continue
            if _num(e.get("g3_delta")) is not None:                 # owc.g3: the gate value (noisy if noise ran)
                optical[str(layer)] = (_num(e.get("g3_delta")), f.name)
                continue
            opts = {k: _num(v) for k, v in delta.items() if "opt" in k.lower() and _num(v) is not None}
            if opts:
                full = {k: v for k, v in opts.items() if "all" in k.lower()} or opts
                optical[str(layer)] = (min(full.values()), f.name)
        base, opt, i4 = (_num(d.get(k)) for k in ("ppl_base", "ppl_optical", "ppl_int4"))
        if None not in (base, opt, i4):
            triple = (base, opt, i4, f.name)
    if flag is not None:
        return {"status": "PASS" if flag else "FAIL", "evidence": f"explicit G3 flag in {flag_file}"}
    both = sorted(set(optical) & set(thresholds), key=lambda s: int(s) if s.lstrip("-").isdigit() else 0)
    if both:
        ok = [L for L in both if optical[L][0] <= thresholds[L]]
        ev = "; ".join(f"layer {L}: optical dPPL {_f(optical[L][0])} vs INT4-RTN {_f(thresholds[L])}" for L in both)
        return {"status": "PASS" if ok else "FAIL", "evidence": f"{ev} [{optical[both[0]][1]}]"}
    if triple is not None:
        base, opt, i4, name = triple
        ok = (opt - base) <= (i4 - base)
        return {"status": "PASS" if ok else "FAIL",
                "evidence": f"ppl base {_f(base)}, optical {_f(opt)} (+{_f(opt - base)}), INT4-RTN {_f(i4)} "
                            f"(+{_f(i4 - base)}) [{name}]"}
    if thresholds:
        ev = ", ".join(f"layer {L}: +{_f(v)}" for L, v in sorted(thresholds.items(), key=lambda t: t[0]))
        return {"status": "NOT RUN", "evidence": f"INT4-RTN reference only ({ev} PPL); no optical layer swap yet"}
    return {"status": "NOT RUN", "evidence": f"no G3 result in {', '.join(p.name for p in files)}"}


def gate_table(df: pd.DataFrame, reports_dir: Path) -> list:
    done = _done(df)
    rows = []
    # G1
    e = done[_true(_col(done, "G1_eligible"))] if not done.empty else done
    if e.empty:
        rows.append(("G1", "NOT RUN", "no finished run on the full SmolLM2-135M q_proj (576x576) with quantised phases"))
    else:
        # rank by the plates' error on the converged check grid when the run has one (owc.transfer)
        rk = _col(e, "int4_ratio_fine").astype(float).fillna(_col(e, "int4_ratio").astype(float))
        b = e.loc[rk.idxmin()]
        st = "PASS" if _true(_col(e, "G1_pass")).any() else "FAIL"
        fine = (f", {_f(b.get('err_fine'))} on the oversample-{_f(b.get('check_oversample'))} check grid"
                if _num(b.get("err_fine")) is not None else "")
        grid = f" (compile grid oversample {_f(b.get('oversample_final'))}{fine})"
        rows.append(("G1", st, f"best {b['metric']} err {_f(b['err'])}{grid} vs INT4-RTN "
                     f"{_f(b.get('int4_rtn_' + b['metric']))} (ratio {_f(b['int4_ratio'], 3)}, {_f(b.get('bits'), 3)} "
                     f"bits); {b['arch']} K={_f(b['K'])} P={_f(b['P'])} L={_f(b['levels'])}; `{b['run_dir']}`; "
                     f"{len(e)} eligible runs"))
    # G2
    e2 = done[_true(_col(done, "G2_eligible"))] if not done.empty else done
    corner = e2[_col(e2, "noise_tag").astype(str) == "G2-corner"] if not e2.empty else e2
    use, note = (corner, "realistic corner") if not corner.empty else (e2, "no G2-corner run; evidence from other noise settings")
    if use.empty:
        rows.append(("G2", "NOT RUN", "no Monte Carlo run (>= 32 draws) on the G1 matrix"))
    else:
        b = use.loc[use["mc_ratio"].astype(float).idxmin()]
        st = "PASS" if _true(_col(use, "G2_pass")).any() else "FAIL"
        grid_note = "" if (_num(b.get("G2_oversample")) or 4) >= 4 else \
            f" [Monte Carlo on an oversample-{_f(b.get('G2_oversample'))} grid: not converged, optimistic]"
        note = note + grid_note
        rows.append(("G2", st, f"{note}: median {_f(b.get('mc_median'))} = {_f(b.get('mc_ratio'), 3)}x INT4 "
                     f"(limit 1.5x), p95 {_f(b.get('mc_p95'))}; noise {_noise_str(b.get('noise_active'))}; "
                     f"`{b['run_dir']}`"))
    g3 = g3_status(reports_dir)
    rows.append(("G3", g3["status"], g3["evidence"]))
    e4 = done[_true(_col(done, "G4_eligible"))] if not done.empty else done
    if e4.empty:
        rows.append(("G4", "NOT RUN", "no bench-mode run (configs/bench_mode.yaml)"))
    else:
        pref = e4[_true(_col(e4, "g1_matrix"))]
        use = pref if not pref.empty else e4
        b = use.loc[use["bench_ratio"].astype(float).idxmin()] if _col(use, "bench_ratio").notna().any() else use.iloc[0]
        st = "PASS" if _true(_col(use, "G4_pass")).any() else "FAIL"
        rows.append(("G4", st, f"bench err {_f(b.get('bench_err'))} vs glass {_f(b.get('err'))} "
                     f"(ratio {_f(b.get('bench_ratio'), 3)}, limit 2x) on {b.get('matrix_id')}"
                     f"{'' if not pref.empty else ' (not the G1 matrix)'}; `{b['run_dir']}`"))
    return rows


# ================================================================================================
# proposed next sweep
# ================================================================================================

def _fft_friendly(p: float) -> int:
    """Round a plate size up to a multiple of 32 with small prime factors (n = 4P stays FFT-friendly)."""
    p = int(math.ceil(p / 32.0) * 32)
    while True:
        q = p
        for f in (2, 3, 5):
            while q % f == 0:
                q //= f
        if q == 1:
            return p
        p += 32


def _cfg_of(row: pd.Series, runs_dir: Path) -> dict:
    """The run's config as a minimal sweep base (fields that differ from the defaults; name/notes dropped)."""
    try:
        cfg = runner.load_yaml(runs_dir / row["run_dir"] / "config.yaml") or {}
        return runner.minimal_config(cfg)
    except Exception:
        return {}


def propose_next(df: pd.DataFrame, gates: list, knees: list, tol: dict, runs_dir: Path) -> tuple:
    """Rule-based proposal -> (markdown text, yaml snippet or None)."""
    done = _done(df)
    status = {g: s for g, s, _ in gates}
    sweeps = set(df["sweep"].astype(str)) if not df.empty else set()
    has = lambda p: any(s.startswith(p) for s in sweeps)          # noqa: E731
    errors = df[df["status"] == "error"] if not df.empty else df
    if df.empty:
        return ("No runs yet. Start with the end-to-end smoke test, then the synthetic capacity curve:\n\n"
                "    scripts/wsl python -m owc.queue add configs/smoke.yaml configs/capacity_synth.yaml", None)
    lines = []
    if not errors.empty:
        oom = errors[_col(errors, "error").astype(str).str.contains("OutOfMemory|out of memory", case=False)]
        lines.append(f"{len(errors)} run(s) ended in ERROR (see the Errors section); fix and re-queue their sweeps."
                     + (f" {len(oom)} are GPU out-of-memory: enable compile.grad_checkpoint or halve "
                        f"compile.batch for those configs." if len(oom) else ""))
    if not has("smoke") or done.empty:
        msg = ("Once those errors are fixed, re-queue the smoke test: `scripts/wsl python -m owc.queue add "
               "configs/smoke.yaml`." if has("smoke") else
               "Run the smoke test first: `scripts/wsl python -m owc.queue add configs/smoke.yaml`.")
        return "\n".join(lines + [msg]), None
    if not has("capacity_synth"):
        return ("\n".join(lines + ["Next: the synthetic capacity curve (week 2): `configs/capacity_synth.yaml`."]), None)
    if not _true(_col(done, "g1_matrix")).any():
        return ("\n".join(lines + ["Next: the first real-matrix capacity sweep (week 3, G1 read): "
                                   "`configs/capacity_smollm_q.yaml`."]), None)
    g1m = done[_true(_col(done, "g1_matrix")) & (_col(done, "levels").fillna(0).astype(float) > 0)]
    if status.get("G1") != "PASS":
        if g1m.empty:
            return ("\n".join(lines + ["Next: `configs/capacity_smollm_q.yaml` (no quantised G1-matrix run yet)."]), None)
        b = g1m.loc[g1m["int4_ratio"].astype(float).idxmin()]
        ratio = float(b["int4_ratio"])
        cfg = _cfg_of(b, runs_dir)
        P, K = int(b["P"]), int(b["K"])
        maxf = float(g1m["free_phases_per_weight"].max())
        if ratio <= 1.5 and float(b["free_phases_per_weight"]) >= 0.99 * maxf:
            Ps = sorted({_fft_friendly(P * f) for f in (1.25, 1.5, 2.0)})
            text = (f"G1 not yet met: best ratio {ratio:.3f}x INT4 sits at the largest budget tried "
                    f"({maxf:.3g} phases/weight). Extend the capacity curve upward at K={K} and K={2 * K}, and "
                    f"train longer (steps x2).")
            snippet = {"name": "capacity_extend", "base": cfg,
                       "sweep": {"optics.P": Ps, "optics.K": [K, 2 * K]},
                       "runs": [{"compile.steps": int(b.get("steps") or 2000) * 2}]}
        else:
            text = (f"G1 not yet met: best ratio {ratio:.3f}x INT4 ({b['arch']}, K={K}, P={P}). Compare "
                    f"architectures at the same budget (B: SVD split, C: low-rank + residual) and the activation "
                    f"objective: `configs/archs.yaml`; and try the wavefront-matching warm start.")
            snippet = {"name": "g1_push", "base": cfg,
                       "runs": [{"arch": "B", "arch_params": {"K1": max(1, K // 2), "K2": max(1, K // 2)}},
                                {"arch": "C", "arch_params": {"rank": 128, "residual_bits": 4, "inner_arch": "A"}},
                                {"compile.init": "wfm"}, {"compile.steps": int(b.get("steps") or 2000) * 2}]}
        return ("\n".join(lines + [text]), snippet)
    # G1 passes
    if status.get("G2") == "NOT RUN":
        b = g1m[_true(_col(g1m, "G1_pass"))]
        b = b.loc[b["int4_ratio"].astype(float).idxmin()]
        cfg = _cfg_of(b, runs_dir)
        return ("\n".join(lines + [f"G1 passes ({b['run_dir']}). Next: noise Monte Carlo on the passing design "
                                   f"(`configs/noise_g2.yaml`, set its base to this config)."]),
                {"name": "noise_g2_best", "base": {**cfg, "mc_draws": 32}, "runs": [
                    {"name": "realistic_corner", "notes": "G2-corner", "noise": {
                        "etch_sigma": 0.05, "level_offset": 0.05, "shift_px": 0.25, "rotation_mrad": 0.5,
                        "gap_rel": 0.005, "wavelength_drift": 1.0e-10, "edge_rounding": 0.1, "enc_bits": 8,
                        "enc_amp_sigma": 0.01, "enc_phase_sigma": 0.02, "ref_phase_sigma": 0.05, "photons": 1000.0,
                        "read_noise": 0.5, "adc_bits": 8, "ref_phase_jitter": 0.02}}]})
    if status.get("G2") == "FAIL":
        worst = sorted(((v["source"], v.get("first_fail")) for v in tol.values() if v.get("first_fail") is not None),
                       key=lambda t: t[0])
        corner = done[_col(done, "noise_tag").astype(str) == "G2-corner"]
        cfg = _cfg_of(corner.iloc[0], runs_dir) if not corner.empty else {}
        return ("\n".join(lines + [
            "G2 fails under the realistic corner. Limiting sources (first failing severity): "
            + (", ".join(f"{s} at {_f(v, 3)}" for s, v in worst) or "see noise table")
            + ". Next: noise-aware training (QAT on glass, §5.2) at the corner noise."]),
            {"name": "g2_noise_train", "base": {**cfg, "mc_draws": 32, "notes": "G2-corner"},
             "sweep": {"compile.noise_train": [True], "compile.noise_train_scale": [0.5, 1.0, 1.5]}})
    for prefix, cfgfile, why in (("precision", "precision.yaml", "phase levels / ADC / photons (§8.2)"),
                                 ("pitch", "pitch.yaml", "pixel pitch (§8.3)"),
                                 ("tiles", "tiles.yaml", "tile size (§8.5)"),
                                 ("geometry", "geometry.yaml", "geometry (§8.4)"),
                                 ("bench", "bench_mode.yaml", "bench mode (G4)")):
        if not has(prefix):
            return ("\n".join(lines + [f"G1/G2 pass. Next: {why}: `configs/{cfgfile}`."]), None)
    if status.get("G3") == "NOT RUN":
        return ("\n".join(lines + ["Next: G3 - swap one SmolLM2 layer for the compiled optics and measure "
                                   "perplexity (models.swap, writes reports/g3_*.json)."]), None)
    return ("\n".join(lines + ["All Stage 1 sweeps have data. Next: export GDS of the best plates "
                               "(`export_gds: true` on the best config) and write the Stage 2 go/no-go."]), None)


# ================================================================================================
# report
# ================================================================================================

def _section(title: str, fn: Callable[[], str]) -> str:
    try:
        body = fn()
    except Exception as e:                                       # degrade, never lose the whole report
        body = f"_section failed: {type(e).__name__}: {e}_\n"
    return f"## {title}\n\n{body}\n"


def build_report(runs_dir: PathLike = "runs", out_dir: PathLike = "reports", date: Optional[str] = None) -> Path:
    runs_dir, out_dir = Path(runs_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    date = date or _dt.date.today().isoformat()
    pre = f"{date}_"
    df = collect(runs_dir)
    done = _done(df)
    nf = _dedupe_compile(done)                                   # noise-free view, one row per compile
    figs: list = []

    def fig(name: str) -> Path:
        return out_dir / f"{pre}{name}.png"

    def img(p: Optional[Path], alt: str) -> str:
        if p is None:
            return ""
        figs.append(p)
        return f"![{alt}]({p.name})\n\n"

    md = [f"# Stage 1 summary {date}\n",
          f"Runs directory `{runs_dir}`; generated {_dt.datetime.now().isoformat(timespec='minutes')}. "
          f"Errors are relative (not squared); `ratio` = error / INT4-RTN (g128) error of the same matrix in the "
          f"same metric (act = activation-weighted, fro = Frobenius); bits = equivalent RTN bit-width. "
          f"Every chart has a table twin here and in `{pre}summary.csv`. Pipeline-check sweeps (names "
          f"containing `smoke`) appear under Run status only.\n"]

    def s_status() -> str:
        if df.empty:
            return "No runs found.\n"
        rows = []
        for sw, d in df.groupby("sweep"):
            planned = None
            idx = runs_dir / sw / "_sweep.json"
            if idx.exists():
                try:
                    planned = len(json.loads(idx.read_text()).get("runs", []))
                except (OSError, ValueError):
                    pass
            c = d["status"].value_counts()
            started = len(d)
            rows.append((sw, _f(planned), int(c.get("done", 0)), int(c.get("error", 0)), int(c.get("partial", 0)),
                         int(c.get("running", 0)), _f(None if planned is None else max(planned - started, 0)),
                         int(_true(_col(d, "pruned")).sum())))
        return _md_table(rows, ["sweep", "planned", "done", "error", "partial", "running", "not started",
                                "pruned"])

    md.append(_section("Run status", s_status))
    gates = gate_table(df, out_dir)
    md.append(_section("Gates (DESIGN §6)", lambda: _md_table(gates, ["gate", "status", "evidence"])))

    def s_best() -> str:
        if nf.empty:
            return "_no finished runs_\n"
        rows = []
        for mid, d in nf.groupby("matrix_id"):
            q = d[_col(d, "levels").fillna(0).astype(float) > 0]
            d2 = q if not q.empty else d
            d2 = d2[d2["int4_ratio"].notna()] if d2["int4_ratio"].notna().any() else d2
            b = d2.loc[d2["int4_ratio"].astype(float).idxmin()] if d2["int4_ratio"].notna().any() else d2.iloc[0]
            rows.append((mid, b["metric"], _f(b["err"]), _f(b.get("int4_ratio"), 3), _f(b.get("bits"), 3), b["arch"],
                         _f(b["K"]), _f(b["P"]), _f(b["levels"]), _f(b["free_phases_per_weight"], 3), _f(b.get("eta"), 3),
                         f"`{b['run_dir']}`"))
        return _md_table(rows, ["matrix", "metric", "err", "ratio", "bits", "arch", "K", "P", "L", "phases/w",
                                "eta", "run"])

    md.append(_section("Best result per matrix (noise-free)", s_best))

    cap = _prefix(nf, "capacity", "archs")
    cap = cap if not cap.empty else nf
    cap = cap[_col(cap, "levels").fillna(0).astype(float) > 0] if not cap.empty else cap
    knees = capacity_knees(cap) if not cap.empty else []

    def s_capacity() -> str:
        if cap.empty:
            return "_no capacity data (configs/capacity_synth.yaml, configs/capacity_smollm_q.yaml)_\n"
        body = ""
        for mid, d in cap.groupby("matrix_id"):
            if len(d) < 2:
                continue
            body += f"### {mid}\n\n" + img(plot_capacity(d, mid, fig(f"capacity_{_slug(mid)}")), f"capacity {mid}")
        rows = [(k["matrix_id"], k["series"], k["metric"], k["points"],
                 ("<= " if k["kind"] == "upper" else "") + _f(k["value"], 3) if k["value"] else
                 f"> {_f(k.get('max_x'), 3)}", _f(k["best_ratio"], 3)) for k in knees]
        body += ("Capacity knee = smallest free phases per weight whose error reaches INT4-RTN "
                 "(log-log interpolation between bracketing runs; `<=` = already met at the smallest budget).\n\n")
        return body + _md_table(rows, ["matrix", "series", "metric", "points", "knee (phases/weight)",
                                       "best ratio"])

    md.append(_section("Capacity curves (§8.1)", s_capacity))

    def s_archs() -> str:
        a = _prefix(nf, "archs")
        if a.empty:
            return "_not run (configs/archs.yaml)_\n"
        rows = [(r["matrix_id"], r["arch"], _f(r.get("phase_pixels")), _f(r["free_phases_per_weight"], 3),
                 r["metric"], _f(r["err"]), _f(r.get("int4_ratio"), 3), _f(r.get("eta"), 3), r.get("label"))
                for _, r in a.sort_values(["matrix_id", "free_phases_per_weight", "arch"]).iterrows()]
        return _md_table(rows, ["matrix", "arch", "phase pixels", "phases/w", "metric", "err", "ratio", "eta",
                                "label"])

    md.append(_section("Architectures A/B/C/D", s_archs))

    def s_precision() -> str:
        p = _prefix(done, "precision")
        if p.empty:
            return "_not run (configs/precision.yaml)_\n"
        body = ""
        lv = _dedupe_compile(p)
        groups = []
        rows = []
        for mid, d in lv.groupby("matrix_id"):
            d = d.sort_values("levels")
            groups.append((mid, d["levels"].astype(float), d["int4_ratio"].astype(float)))
            rows += [(mid, _f(r["levels"]), r["metric"], _f(r["err"]), _f(r.get("int4_ratio"), 3), _f(r.get("bits"), 3))
                     for _, r in d.iterrows()]
        body += img(plot_xy(groups, "phase levels L", "error / INT4-RTN", "phase levels (noise-free)",
                            fig("precision_levels"), logx=True, refs=[("INT4", 1.0)]), "levels")
        body += _md_table(rows, ["matrix", "L", "metric", "err", "ratio", "bits"])
        det = p[_col(p, "mc_median").notna()]
        if not det.empty:
            drows = [(r["matrix_id"], _f(r.get("levels")), _noise_str(r.get("noise_active")), _f(r.get("mc_median")),
                      _f(r.get("mc_p95")), _f(r.get("mc_ratio"), 3), "yes" if r.get("G2_pass") else "no")
                     for _, r in det.iterrows()]
            body += "\nDetector precision (Monte Carlo):\n\n" + _md_table(
                drows, ["matrix", "L", "noise", "median", "p95", "median/INT4", "<= 1.5x"])
        return body

    md.append(_section("Precision (§8.2)", s_precision))

    def s_pitch() -> str:
        rig = _read_json_safe(out_dir / "rigorous_pitch.json").get("smallest_valid_pitch")
        rig_note = (f"\nRigorous check (RCWA + multislice, owc/rigorous, `rigorous_pitch.md`): smallest pitch meeting "
                    f"G1 with rigorous plate response = {rig} (small compiled system).\n" if rig else "")
        p = _prefix(nf, "pitch")
        if p.empty:
            return "_not run (configs/pitch.yaml)_\n" + rig_note
        groups = [(mid, d["pitch_wl"].astype(float), d["int4_ratio"].astype(float)) for mid, d in p.groupby("matrix_id")]
        body = img(plot_xy(groups, "pixel pitch (wavelengths)", "error / INT4-RTN", "pitch (scalar model)",
                           fig("pitch"), logx=True, refs=[("INT4", 1.0)], invert_x=True), "pitch")
        rows = [(r["matrix_id"], _f(r["pitch_wl"]), _f(r["err"]), _f(r.get("int4_ratio"), 3), _f(r.get("eta"), 3))
                for _, r in p.sort_values(["matrix_id", "pitch_wl"]).iterrows()]
        return body + _md_table(rows, ["matrix", "pitch / lambda", "err", "ratio", "eta"]) + (
            "\nScalar model only; the rigorous check (owc/rigorous) decides which pitches survive.\n") + rig_note

    md.append(_section("Pixel pitch (§8.3)", s_pitch))

    def s_geometry() -> str:
        p = _prefix(nf, "geometry")
        if p.empty:
            return "_not run (configs/geometry.yaml)_\n"
        base = p[_col(p, "label").astype(str) == "base"]
        bref = float(base["err"].iloc[0]) if not base.empty else None
        rows = [(r.get("label"), r["metric"], _f(r["err"]), _f(r.get("int4_ratio"), 3),
                 _f((float(r["err"]) / bref - 1) * 100, 3) + " %" if bref else "-", _f(r.get("eta"), 3))
                for _, r in p.sort_values("err").iterrows()]
        return _md_table(rows, ["variant", "metric", "err", "ratio", "vs base", "eta"])

    md.append(_section("Geometry (§8.4)", s_geometry))

    def s_tiles() -> str:
        p = _prefix(nf, "tiles")
        if p.empty:
            return "_not run (configs/tiles.yaml)_\n"
        groups = [(mid, d["tile"].astype(float), d["int4_ratio"].astype(float)) for mid, d in p.groupby("matrix_id")
                  if d["tile"].notna().any()]
        body = img(plot_xy(groups, "tile size", "error / INT4-RTN", "tile size", fig("tiles"), logx=True,
                           refs=[("INT4", 1.0)]), "tiles")
        rows = [(r["matrix_id"], _f(r.get("tile")), _f(r.get("n_tiles")), _f(r["P"]), _f(r["K"]), _f(r["err"]),
                 _f(r.get("int4_ratio"), 3), _f(r.get("eta"), 3), _f(r.get("phase_pixels")), _f(r.get("compile_s"), 3))
                for _, r in p.sort_values(["matrix_id", "tile"]).iterrows()]
        return body + _md_table(rows, ["matrix", "tile", "tiles", "P", "K", "err", "ratio", "eta", "total pixels",
                                       "compile s"])

    md.append(_section("Tile size (§8.5)", s_tiles))

    mc = done[_col(done, "mc_median").notna()] if not done.empty else done
    tol = noise_tolerances(mc) if not mc.empty else {}

    def s_noise() -> str:
        if mc.empty:
            return "_no Monte Carlo runs (configs/noise_g2.yaml)_\n"
        pref = preferred_tolerances(tol)
        body = img(plot_noise(pref, fig("noise")), "noise tolerance")
        body += ("One panel per source (G2-grade runs with >= 32 draws first, then the G1 matrix); the table "
                 "lists every matrix.\n\n")
        rows = [(v["label"], v["matrix_id"], len(v["points"]), _f(v.get("draws")),
                 (f"{v['direction']} {_f(v['tolerance'], 3)}" if v["tolerance"] is not None else "fails at mildest"),
                 _f(v.get("first_fail"), 3)) for k, v in sorted(tol.items())]
        body += _md_table(rows, ["source", "matrix", "points", "draws", "tolerance (median <= 1.5x INT4)",
                                 "first failing"])
        corner = mc[_col(mc, "noise_tag").astype(str) == "G2-corner"]
        if not corner.empty:
            crow = [(r["matrix_id"], _f(r.get("mc_median")), _f(r.get("mc_p95")), _f(r.get("mc_ratio"), 3),
                     _f(r.get("mc_draws")), f"`{r['run_dir']}`") for _, r in corner.iterrows()]
            body += "\nRealistic corner (all sources at once):\n\n" + _md_table(
                crow, ["matrix", "median", "p95", "median/INT4", "draws", "run"])
        return body

    md.append(_section("Noise tolerance (§7, G2)", s_noise))

    def s_bench() -> str:
        b = done[_col(done, "bench_err").notna()] if not done.empty else done
        if b.empty:
            return "_not run (configs/bench_mode.yaml)_\n"
        rows = [(r["matrix_id"], r.get("label"), _f(r.get("err")), _f(r.get("bench_err")), _f(r.get("bench_ratio"), 3),
                 "yes" if r.get("G4_pass") else "no") for _, r in b.iterrows()]
        return _md_table(rows, ["matrix", "variant", "glass err", "bench err", "bench/glass", "<= 2x"])

    md.append(_section("Bench mode (G4)", s_bench))

    def s_eta() -> str:
        if nf.empty or not _col(nf, "eta").notna().any():
            return "_no efficiency data_\n"
        body = img(plot_eta(nf, fig("eta")), "efficiency")
        rows = []
        for (mid, arch), d in nf[nf["eta"].notna()].groupby(["matrix_id", "arch"]):
            best = d.loc[d["int4_ratio"].astype(float).idxmin()] if d["int4_ratio"].notna().any() else d.iloc[0]
            rows.append((mid, arch, len(d), _f(d["eta"].median(), 3), _f(_col(d, "eta_signal").median(), 3),
                         _f(_col(d, "eta_plane").median(), 3), _f(best.get("eta"), 3)))
        return body + _md_table(rows, ["matrix", "arch", "runs", "median eta", "median eta_signal",
                                       "median eta_plane", "eta of best run"])

    md.append(_section("Optical efficiency", s_eta))

    def s_tally() -> str:
        rows = []
        g1k = [k for k in knees if k["value"] is not None and str(k["matrix_id"]).startswith("smollm2")]
        anyk = [k for k in knees if k["value"] is not None]
        kk = g1k or anyk
        if kk:
            b = min(kk, key=lambda k: k["value"])
            rows.append(("One pixel per weight", "capacity knee (8.1)",
                         f"{'<= ' if b['kind'] == 'upper' else ''}{_f(b['value'], 3)} phase pixels per weight "
                         f"({b['series']}, {b['metric']})", b["matrix_id"]))
        else:
            rows.append(("One pixel per weight", "capacity knee (8.1)", "not reached yet", "-"))
        pv = _prefix(nf, "pitch")
        pr = (_col(pv, "int4_ratio_fine").astype(float).fillna(_col(pv, "int4_ratio").astype(float))
              if not pv.empty else None)
        okp = pv[pr <= 1.0] if not pv.empty else pv
        scal = (f"{_f(okp['pitch_wl'].min(), 3)} lambda (scalar model)" if not okp.empty else
                ("no pitch reaches INT4 (scalar model)" if not pv.empty else "scalar sweep not run"))
        rig = _read_json_safe(out_dir / "rigorous_pitch.json").get("smallest_valid_pitch")
        rows.append(("lambda/2 pixel pitch", "smallest valid pitch (8.3)",
                     scal + (f"; rigorous (RCWA, small system): {rig}" if rig else ""),
                     "pitch sweep" + (" + rigorous_pitch.md" if rig else "")))
        pl = _prefix(nf, "precision")
        okl = pl[_col(pl, "int4_ratio").astype(float) <= 1.0] if not pl.empty else pl
        rows.append(("4-bit phase etch", "phase levels needed (8.2)",
                     f"L = {_f(okl['levels'].min())} ({_f(math.log2(float(okl['levels'].min())), 2)} bit)" if not okl.empty
                     else ("no L reaches INT4" if not pl.empty else "not run"), "precision sweep"))
        pref = preferred_tolerances(tol)
        ph = [v for v in pref.values() if v["source"] == "photons" and v["tolerance"] is not None]
        g1d = nf[_true(_col(nf, "G1_pass")) & _true(_col(nf, "g1_matrix"))] if not nf.empty else nf
        eta_v = float(g1d["eta"].median()) if not g1d.empty and g1d["eta"].notna().any() else (
            float(nf["eta"].median()) if not nf.empty and _col(nf, "eta").notna().any() else None)
        if ph and eta_v:
            nph = min(v["tolerance"] for v in ph)
            M = int(g1d["m"].iloc[0]) if not g1d.empty else 576
            Nn = int(g1d["n"].iloc[0]) if not g1d.empty else 576
            wl = 940e-9
            e_mvm = nph * M / eta_v * H_PLANCK * C_LIGHT / wl
            val = (f"eta = {eta_v:.3g}; >= {nph:.3g} photons/detection -> {e_mvm * 1e12:.3g} pJ per {M}x{Nn} MVM "
                   f"({e_mvm / (M * Nn) * 1e15:.3g} fJ/MAC, signal light only, lambda 940 nm)")
        else:
            val = f"eta = {_f(eta_v, 3)}; photon threshold not measured yet" if eta_v else "not measured yet"
        rows.append(("Laser power", "eta + photons-per-detection threshold (8.2)", val, "noise/precision sweeps"))
        if kk:
            b = min(kk, key=lambda k: k["value"])
            rows.append(("Plate count", "K at the knee x tiles", f"K = {b['K']} per block"
                         + (f", tile {int(b['tile'])}" if b.get("tile") else " (untiled)"), b["matrix_id"]))
        else:
            rows.append(("Plate count", "K at the knee x tiles", "knee not reached yet", "-"))
        fab = [f"{v['source']} {v['direction']} {_f(v['tolerance'], 3)}" for v in pref.values()
               if v["tolerance"] is not None and v["source"] not in ("photons", "adc_bits", "enc_bits", "read_noise")]
        weak = [v["label"] for v in pref.values() if (v.get("draws") or 0) < 32]
        rows.append(("Fab tolerance", "noise levels still passing G2",
                     ("; ".join(sorted(fab)) if fab else "not measured yet")
                     + (f" (fewer than 32 draws for: {', '.join(sorted(weak))})" if weak and fab else ""),
                     "noise sweeps"))
        return _md_table(rows, ["tally assumption", "replaced by", "value from data", "evidence"])

    md.append(_section("Cost-tally feedback (§14)", s_tally))

    def s_errors() -> str:
        e = df[df["status"] == "error"] if not df.empty else df
        if e.empty:
            return "_none_\n"
        rows = [(f"`{r['run_dir']}`", r.get("label"), r.get("error")) for _, r in e.iterrows()]
        return _md_table(rows, ["run", "label", "error"])

    md.append(_section("Errors", s_errors))

    def s_next() -> str:
        text, snippet = propose_next(df, gates, knees, tol, runs_dir)
        body = text + "\n"
        if snippet:
            try:                                      # the proposal must be a valid sweep: expand it for real
                rs = runner.expand(runner.load_sweep(snippet), log=lambda *a, **k: None)
                est = sum(runner.estimate_seconds(r.cfg) or 0.0 for r in rs)
                check = f"{len(rs)} runs, ~{runner._fmt_seconds(est)} estimated (FFT model)."
            except Exception as e:
                check = f"WARNING: the snippet does not validate ({type(e).__name__}: {e}); edit before queueing."
            body += ("\nProposed sweep (save under configs/, review, then `python -m owc.queue add <file>`): "
                     + check + "\n\n```yaml\n" + runner.dump_yaml(snippet) + "```\n")
        return body

    md.append(_section("Proposed next sweep", s_next))

    out = out_dir / f"{pre}summary.md"
    out.write_text("\n".join(md), encoding="utf-8")
    if not df.empty:
        cols = [c for c in df.columns if c != "noise_active"]
        csv = df[cols].copy()
        csv["noise_active"] = [_noise_str(v) for v in _col(df, "noise_active", {})]
        csv.to_csv(out_dir / f"{pre}summary.csv", index=False)
    else:
        pd.DataFrame().to_csv(out_dir / f"{pre}summary.csv", index=False)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m owc.report", description=__doc__.split("\n\n")[0])
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="reports")
    p.add_argument("--date", default=None, help="date stamp of the output files (default: today)")
    args = p.parse_args(argv)
    out = build_report(args.runs_dir, args.out, args.date)
    print(f"report written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
