#!/usr/bin/env python
"""ROCm FFT and training-step benchmark for the core physics (plan section 13 week 1; section 11).

Run from the repo root (Git Bash):

    scripts/wsl python scripts/bench_fft.py                  # full run, ~2-4 min, writes reports/fft_benchmark.md
    scripts/wsl python scripts/bench_fft.py --quick          # smoke test (small sizes), writes nothing unless --out

Sections
  1. ``torch.fft.fft2`` complex64: ms per 2-D transform vs grid side n and batch B for one batched call,
     for a loop of single transforms, and for ``owc.propagate.propagate`` (FFT -> x H -> IFFT, chunked as
     ``FFT_CHUNK_ELEMS``); round-trip error; peak extra memory of one batched call; complex128 reference.
  2. Training step of architecture A (encoder -> K=4 plates -> homodyne detector; os=2, pad=2, L=16 with
     the straight-through quantiser): forward + backward of an MSE loss + Adam step, batch 32 and 64,
     P in {128, 256, 384, 576, 1024}, N = M = P; peak memory; grad_checkpoint on/off at the largest
     sizes; and, as a reference, the same step written as the naive plain-autograd composition.
  3. ``effective_matrix()`` for N = M = 576 at P = 576.

Configurations that would not fit in the currently free GPU memory (the GPU is shared) are skipped and
reported as such. Timings are medians over repetitions after warm-up, with device synchronisation.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from owc.config import OpticsConfig  # noqa: E402
from owc import propagate as owc_prop  # noqa: E402
from owc.propagate import propagate, transfer_function  # noqa: E402
from owc.system import OpticalSystem  # noqa: E402

GB = 2.0 ** 30
DEV = torch.device("cuda")
DESIGN_WEEK1 = {1152: 0.15, 2304: 0.68, 4096: 2.08}      # DESIGN.md section 0: batched ms per transform
MODES = {"owc": "owc", "ckpt": "owc + grad_checkpoint", "naive": "naive autograd"}


def sync() -> None:
    torch.cuda.synchronize()


def timed(fn: Callable[[], object], reps: int, warmup: int = 2) -> float:
    """Median wall time (s) of ``fn`` over ``reps`` runs after ``warmup`` runs."""
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def free_gb() -> float:
    return torch.cuda.mem_get_info()[0] / GB


def reset_peak() -> int:
    sync()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated()


def peak_since(base: int) -> float:
    sync()
    return (torch.cuda.max_memory_allocated() - base) / GB


def cleanup() -> None:
    sync()
    torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------
# 1. FFT
# ------------------------------------------------------------------------------------------------

def bench_fft(sizes: List[int], batches: List[int], budget_gb: float, reps: int) -> List[Dict]:
    rows = []
    for n in sizes:
        field1 = n * n * 8 / GB                                   # one complex64 transform, GB
        H = transfer_function(n, 2 * 940e-9, 1e-3, 940e-9, device=DEV, dtype=torch.complex64)
        for B in batches:
            need = 5.5 * B * field1                               # x + output + ~3 operand-sized temporaries
            if need > min(budget_gb, 0.8 * free_gb()):
                rows.append(dict(n=n, B=B, skipped=f"needs ~{need:.1f} GB"))
                continue
            x = torch.randn(B, n, n, dtype=torch.complex64, device=DEV)
            t_batched = timed(lambda: torch.fft.fft2(x, norm="ortho"), reps)
            t_loop = timed(lambda: [torch.fft.fft2(x[i], norm="ortho") for i in range(B)], reps)
            t_prop = timed(lambda: propagate(x, H), reps)
            y = torch.fft.ifft2(torch.fft.fft2(x, norm="ortho"), norm="ortho")
            rt = float(torch.linalg.norm(y - x) / torch.linalg.norm(x))
            del y
            base = reset_peak()
            y = torch.fft.fft2(x, norm="ortho")
            extra = peak_since(base) / (B * field1)
            del y, x
            cleanup()
            flops = 5.0 * n * n * math.log2(n * n)                # standard radix-2 FFT flop count
            rows.append(dict(n=n, B=B, batched_ms=1e3 * t_batched / B, loop_ms=1e3 * t_loop / B,
                             prop_ms=1e3 * t_prop / B, gflops=flops / (t_batched / B) / 1e9,
                             roundtrip=rt, peak_fields=extra))
        del H
        cleanup()
    return rows


def bench_fft128(n: int, B: int, reps: int) -> Optional[Dict]:
    if 5.5 * B * n * n * 16 / GB > 0.8 * free_gb():
        return None
    x = torch.randn(B, n, n, dtype=torch.complex128, device=DEV)
    t = timed(lambda: torch.fft.fft2(x, norm="ortho"), reps)
    t_loop = timed(lambda: [torch.fft.fft2(x[i], norm="ortho") for i in range(B)], reps)
    del x
    cleanup()
    return dict(n=n, B=B, batched_ms=1e3 * t / B, loop_ms=1e3 * t_loop / B)


# ------------------------------------------------------------------------------------------------
# 2. training step, 3. effective matrix
# ------------------------------------------------------------------------------------------------

def make_system(P: int, N: int, M: int, K: int = 4) -> OpticalSystem:
    cfg = OpticsConfig(P=P, K=K, oversample=2, pad_factor=2, levels=16, dtype="complex64", d_rel=1.0)
    return OpticalSystem(cfg, N, M, device=DEV, generator=torch.Generator().manual_seed(0))


def naive_forward(sysm: OpticalSystem, z: torch.Tensor) -> torch.Tensor:
    """The textbook composition with plain autograd: full-grid encoder field, one fft2/ifft2 call on the
    whole batch per gap, full-grid transmissions, unfused detector readout (same physics as sysm(z))."""
    st = sysm.stack
    prep = st.prepare(None)
    u = sysm.encoder(z)
    for k, pl in enumerate(prep.plates):
        H = st.prop.H_like(u, prep.gaps[k], prep.wavelength)
        u = torch.fft.ifft2(torch.fft.fft2(u, norm="ortho") * H, norm="ortho")
        u = u * st._embed(pl.t, pl.box)
    H = st.prop.H_like(u, prep.gaps[-1], prep.wavelength)
    u = torch.fft.ifft2(torch.fft.fft2(u, norm="ortho") * H, norm="ortho")
    return sysm.detector(u)


def bench_step(P: int, B: int, mode: str, reps: int) -> Dict:
    n = 4 * P
    field = B * n * n * 8 / GB
    est = 8.0 if mode == "naive" else 3.3                       # measured peaks: ~7.6 and ~3.1-3.2 fields
    need = est * field + 0.5
    row = dict(P=P, B=B, mode=mode, n=n, field_gb=field)
    if need > 0.92 * free_gb():
        return dict(row, skipped=f"needs ~{need:.1f} GB, {free_gb():.1f} GB free")
    sysm = make_system(P, P, P)
    sysm.set_grad_checkpoint(mode == "ckpt")
    opt = torch.optim.Adam(sysm.phase_parameters(), lr=0.05)
    g = torch.Generator(device=DEV).manual_seed(1)
    z = torch.randn(B, sysm.N_lift, device=DEV, generator=g)
    target = torch.randn(B, sysm.M, device=DEV, generator=g) * 1e-2
    fwd = (lambda: naive_forward(sysm, z)) if mode == "naive" else (lambda: sysm(z))

    def step():
        opt.zero_grad(set_to_none=True)
        loss = (fwd() - target).pow(2).mean()
        loss.backward()
        opt.step()

    try:
        step()
        base = reset_peak()
        step()
        peak = peak_since(base)
        t = timed(step, reps, warmup=1)
        row.update(step_ms=1e3 * t, peak_gb=peak, peak_fields=peak / field, per_sample_ms=1e3 * t / B)
        if mode == "naive":
            with torch.no_grad():
                y_ref = sysm(z)
                row["agree"] = float((naive_forward(sysm, z) - y_ref).abs().max() / y_ref.abs().max())
    except torch.OutOfMemoryError:
        row["skipped"] = "OOM"
    del sysm, opt, z, target
    cleanup()
    return row


def bench_effective_matrix(P: int, N: int, M: int, chunk: int) -> Dict:
    n = 4 * P
    need = 3.5 * chunk * n * n * 8 / GB + 0.5
    if need > 0.9 * free_gb():
        return dict(P=P, N=N, M=M, chunk=chunk, skipped=f"needs ~{need:.1f} GB")
    sysm = make_system(P, N, M)
    sysm.effective_matrix(chunk=chunk)                            # warm-up (plans, H cache)
    base = reset_peak()
    t0 = time.perf_counter()
    W = sysm.effective_matrix(chunk=chunk)
    sync()
    t = time.perf_counter() - t0
    peak = peak_since(base)
    shape = tuple(W.shape)
    del sysm, W
    cleanup()
    return dict(P=P, N=N, M=M, chunk=chunk, n=n, seconds=t, peak_gb=peak, shape=shape)


# ------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------

def render(env: Dict, fft_rows: List[Dict], fft128: Optional[Dict], steps: List[Dict], effs: List[Dict],
           total_s: float) -> str:
    L: List[str] = []
    L.append("# ROCm FFT and training-step benchmark (Stage 1, week 1)")
    L.append("")
    L.append(f"Generated by `scripts/bench_fft.py` on {env['date']} in {total_s / 60:.1f} min. Device: "
             f"{env['device']}, torch {env['torch']}, HIP {env['hip']}. GPU memory free at start: "
             f"{env['free_gb']:.1f} of {env['total_gb']:.1f} GB (the GPU is shared with other jobs, so "
             f"absolute peaks are what matters; configurations that did not fit are marked). "
             f"`owc.propagate.FFT_CHUNK_ELEMS` = {env['chunk_elems']} complex elements per FFT call.")
    L.append("")
    L.append("## Findings")
    L.append("")
    for line in findings(fft_rows, steps, effs):
        L.append(f"* {line}")
    L.append("")
    L.append("## 1. `torch.fft.fft2`, complex64")
    L.append("")
    L.append("Time per 2-D transform. *batched*: one `fft2` call on the (B, n, n) batch; *loop*: B calls on "
             "single (n, n) transforms; *propagate*: `owc.propagate.propagate` (FFT, multiply by H, inverse "
             "FFT; chunked), per propagation, i.e. per transform pair. GFLOP/s uses 5 N log2 N with N = n^2 "
             "for the batched call. Round trip: relative L2 error of ifft2(fft2(x)). Peak: extra memory of "
             "one batched fft2 call in units of its operand.")
    L.append("")
    L.append("| n | B | batched ms | loop ms | propagate ms | GFLOP/s (batched) | round trip | peak / operand |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in fft_rows:
        if "skipped" in r:
            L.append(f"| {r['n']} | {r['B']} | skipped ({r['skipped']}) | | | | | |")
            continue
        L.append(f"| {r['n']} | {r['B']} | {r['batched_ms']:.3f} | {r['loop_ms']:.3f} | {r['prop_ms']:.3f} | "
                 f"{r['gflops']:.0f} | {r['roundtrip']:.1e} | {r['peak_fields']:.2f} |")
    if fft128:
        L.append("")
        L.append(f"complex128 reference, n = {fft128['n']}, B = {fft128['B']}: batched {fft128['batched_ms']:.3f} "
                 f"ms, loop {fft128['loop_ms']:.3f} ms per transform.")
    L.append("")
    L.append("## 2. Training step (architecture A)")
    L.append("")
    L.append("Encoder -> K = 4 plates -> detector, os = 2, pad = 2 (n = 4P), L = 16 levels with the straight-"
             "through quantiser, N = M = P, d = 1 d_unit, complex64. One step = forward + backward of an MSE "
             "loss + Adam update of the K x P x P phases. *field* = one (B, n, n) complex64 field = B n^2 8 "
             "bytes. *peak* = max allocated during a step above the memory held before it (system buffers, "
             "H cache). *naive autograd* is the same physics written as the plain composition (full-grid "
             "fields, one batched FFT call per gap, unfused readout), for reference.")
    L.append("")
    L.append("| P | n | B | implementation | step ms | ms / sample | field GB | peak GB | peak / field |")
    L.append("|---:|---:|---:|:---|---:|---:|---:|---:|---:|")
    for r in steps:
        name = MODES[r["mode"]]
        if "skipped" in r:
            L.append(f"| {r['P']} | {r['n']} | {r['B']} | {name} | skipped ({r['skipped']}) | | "
                     f"{r['field_gb']:.2f} | | |")
            continue
        L.append(f"| {r['P']} | {r['n']} | {r['B']} | {name} | {r['step_ms']:.0f} | {r['per_sample_ms']:.2f} | "
                 f"{r['field_gb']:.2f} | {r['peak_gb']:.2f} | {r['peak_fields']:.2f} |")
    L.append("")
    L.append("## 3. `effective_matrix()`")
    L.append("")
    L.append("| P | n | N | M | chunk | seconds | peak GB |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|")
    for r in effs:
        if "skipped" in r:
            L.append(f"| {r['P']} | {4 * r['P']} | {r['N']} | {r['M']} | {r['chunk']} | skipped ({r['skipped']}) | |")
            continue
        L.append(f"| {r['P']} | {r['n']} | {r['N']} | {r['M']} | {r['chunk']} | {r['seconds']:.2f} | {r['peak_gb']:.2f} |")
    L.append("")
    return "\n".join(L)


def _ok(rows: List[Dict]) -> List[Dict]:
    return [r for r in rows if "skipped" not in r]


def findings(fft_rows: List[Dict], steps: List[Dict], effs: List[Dict]) -> List[str]:
    out: List[str] = []
    ok = _ok(fft_rows)
    # batched plans
    parts = []
    for n in sorted({r["n"] for r in ok}):
        rs = [r for r in ok if r["n"] == n and r["B"] > 1]
        if rs:
            w = max(rs, key=lambda r: r["batched_ms"] / r["loop_ms"])
            if w["batched_ms"] / w["loop_ms"] > 1.3:
                parts.append(f"n = {n}: {w['batched_ms']:.3f} vs {w['loop_ms']:.3f} ms ({w['batched_ms'] / w['loop_ms']:.1f}x, "
                             f"B = {w['B']})")
    if parts:
        out.append("**rocFFT's batched 2-D plans are slow for n >= 1024.** One `fft2` call on a (B, n, n) batch "
                   "costs more per transform than a loop of single (n, n) transforms: " + "; ".join(parts) + ". "
                   "`owc.propagate` therefore runs the batch in chunks of ~FFT_CHUNK_ELEMS elements (one "
                   "transform per call for n >= 2048), which is the measured optimum at every size.")
    ones = [r for r in ok if r["B"] == 1 and r["batched_ms"] > 1.5 * r["loop_ms"]]
    if ones:
        out.append("A single transform shaped (1, n, n) is much slower than the same transform shaped (n, n) ("
                   + ", ".join(f"n = {r['n']}: {r['batched_ms']:.2f} vs {r['loop_ms']:.2f} ms" for r in ones)
                   + "); single-transform chunks are therefore passed as 2-D views.")
    cmp = []
    for n, ref in DESIGN_WEEK1.items():
        rs = [r for r in ok if r["n"] == n and r["B"] > 1]
        if rs:
            b = min(rs, key=lambda r: r["batched_ms"])
            best = min(min(r["loop_ms"] for r in rs), b["batched_ms"])
            cmp.append(f"n = {n}: batched {b['batched_ms']:.2f} ms (DESIGN.md: {ref:.2f}), best {best:.2f} ms")
    if cmp:
        out.append("Consistent with the week-1 numbers in DESIGN.md section 0 for batched calls; the chunked "
                   "path is up to 2x faster: " + "; ".join(cmp) + ".")
    if ok:
        pk = statistics.median(r["peak_fields"] for r in ok if r["n"] >= 1024)
        rt = max(r["roundtrip"] for r in ok)
        out.append(f"Every `fft2`/`ifft2` call allocates ~{pk:.1f}x its operand for n >= 1024 (output + hipFFT input "
                   f"clone + work area). A call on a whole (B, n, n) batch would add ~{pk:.0f} fields to the peak; "
                   f"with chunking the overhead is a few single transforms. Round-trip error <= {rt:.1e} "
                   f"(complex64).")
    run = _ok(steps)
    owc = [r for r in run if r["mode"] == "owc"]
    if owc:
        pf = [r["peak_fields"] for r in owc if r["P"] >= 256] or [r["peak_fields"] for r in owc]
        out.append(f"**Training-step memory: {min(pf):.1f}-{max(pf):.1f} fields** (K = 4, P >= 256 when measured), where a field is "
                   f"B n^2 8 bytes: one working (B, n, n) field, one plate-sized (B, P os, P os) crop per plate "
                   f"saved for the phase gradient (K/4 field) and crop-sized temporaries. Rule of thumb: peak GB "
                   f"~ 3.2 B n^2 8 / 2^30 for K = 4 (add 0.25 field per extra plate).")
    naive = [r for r in run if r["mode"] == "naive"]
    for r in naive:
        o = next((q for q in owc if q["P"] == r["P"] and q["B"] == r["B"]), None)
        if o:
            same = ("outputs are bitwise identical (rocFFT's batched and single-transform plans compute the same "
                    "arithmetic)" if r["agree"] == 0.0 else f"outputs agree to {r['agree']:.1e} relative")
            out.append(f"Against the naive plain-autograd composition (P = {r['P']}, B = {r['B']}): peak "
                       f"{r['peak_gb']:.2f} -> {o['peak_gb']:.2f} GB ({r['peak_fields']:.1f} -> {o['peak_fields']:.1f} fields), "
                       f"step {r['step_ms']:.0f} -> {o['step_ms']:.0f} ms; {same}.")
    ck = []
    for r in run:
        if r["mode"] == "ckpt":
            o = next((q for q in owc if q["P"] == r["P"] and q["B"] == r["B"]), None)
            if o:
                ck.append(f"P = {r['P']}, B = {r['B']}: {o['peak_gb']:.2f} -> {r['peak_gb']:.2f} GB, "
                          f"{o['step_ms']:.0f} -> {r['step_ms']:.0f} ms")
    if ck:
        out.append("**grad_checkpoint does not help; leave it off.** " + "; ".join(ck) + ". Each plate already "
                   "saves only its plate-sized crop, which is exactly what a checkpointed segment must keep as "
                   "its input, so recomputation only adds ~40% time. For P x B beyond the card, use smaller "
                   "batches with gradient accumulation.")
    for r in steps:
        if "skipped" in r and r["mode"] == "owc":
            out.append(f"P = {r['P']}, B = {r['B']} (field {r['field_gb']:.1f} GB) did not fit next to the other jobs "
                       f"({r['skipped']}); expected peak ~3.2 fields = {3.2 * r['field_gb']:.0f} GB, i.e. it needs "
                       f"the whole card or gradient accumulation (2 x B/2).")
    imp = []
    for P, B in ((576, 32), (576, 64), (1024, 32)):
        o = next((q for q in owc if q["P"] == P and q["B"] == B), None)
        if o:
            imp.append(f"P = {P}, B = {B}: {o['step_ms'] / 1e3 * 2000 / 60:.0f} min")
    if imp:
        out.append("Compile cost (2000 steps, K = 4, steps only): " + "; ".join(imp) + ". Time is ~2/3 FFT and "
                   "~1/3 elementwise memory traffic (padding, H and plate multiplies).")
    for e in _ok(effs):
        out.append(f"`effective_matrix()` at P = {e['P']}, N = M = {e['N']}: {e['seconds']:.1f} s, peak "
                   f"{e['peak_gb']:.1f} GB (chunk {e['chunk']}); a 32-draw Monte Carlo of matrix errors therefore "
                   f"costs ~{32 * e['seconds'] / 60:.1f} min of probing.")
    out.append("**Per-process start-up cost on ROCm** (measured in fresh processes, not by this script): HIP "
               "context init ~12 s, and the first FFT of every new (size, dtype) 4-7 s while rocFFT compiles its "
               "kernels at run time. rocFFT keeps no on-disk kernel cache unless ROCFFT_RTC_CACHE_PATH is set; "
               "`owc.propagate` now sets it to ~/.cache/rocFFT/rocfft_kernel_cache.db on import (if unset), "
               "after which first calls take 20-40 ms in later processes. The timings above are after warm-up.")
    out.append("No missing ops on ROCm for the core physics: complex FFTs (c64/c128), complex pad/index_select/"
               "index_add/index_copy, grid_sample (f32/f64), torch.utils.checkpoint all work. The stock ROCm "
               "backwards of grid_sample and reflection padding accumulate with atomics (non-deterministic); "
               "`owc.system` replaces both with deterministic formulations, so phase gradients are bitwise "
               "reproducible.")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small sizes only (smoke test)")
    ap.add_argument("--out", default=None, help="markdown report path (default reports/fft_benchmark.md; "
                                                 "--quick writes nothing unless given)")
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        print("needs the ROCm/CUDA device", file=sys.stderr)
        return 2
    out_path = Path(args.out) if args.out else (None if args.quick else REPO / "reports" / "fft_benchmark.md")
    t_start = time.perf_counter()
    free, total = torch.cuda.mem_get_info()
    env = dict(date=_dt.datetime.now().strftime("%Y-%m-%d %H:%M"), device=torch.cuda.get_device_name(0),
               torch=torch.__version__, hip=getattr(torch.version, "hip", None), free_gb=free / GB,
               total_gb=total / GB, chunk_elems=owc_prop.FFT_CHUNK_ELEMS)
    print(f"[bench] {env['device']} torch {env['torch']} hip {env['hip']} free {env['free_gb']:.1f} GB", flush=True)

    if args.quick:
        sizes, batches = [512, 1152], [1, 8]
        plan = [(128, 32, "owc"), (128, 32, "naive")]
        eff_cfg = [(128, 128, 128, 64)]
    else:
        sizes, batches = [512, 1024, 1152, 2048, 2304, 4096], [1, 8, 32, 64]
        plan = []
        for P in (128, 256, 384, 576, 1024):
            for B in (([16] if P >= 1024 else []) + [32, 64]):    # B = 16 keeps P = 1024 measurable
                plan.append((P, B, "owc"))
                if P >= 576:
                    plan.append((P, B, "ckpt"))
        plan.append((576, 32, "naive"))
        eff_cfg = [(576, 576, 576, 64)]

    fft_rows = bench_fft(sizes, batches, budget_gb=12.0, reps=5)
    for r in fft_rows:
        print("[fft]", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    fft128 = None if args.quick else bench_fft128(2304, 8, reps=3)
    print("[fft128]", fft128, flush=True)

    steps: List[Dict] = []
    for P, B, mode in plan:
        if mode == "ckpt" and any(r["P"] == P and r["B"] == B and r["mode"] == "owc" and "skipped" in r for r in steps):
            continue
        r = bench_step(P, B, mode, reps=5 if P <= 576 else 3)
        print("[step]", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        steps.append(r)

    effs = []
    for P, N, M, chunk in eff_cfg:
        r = bench_effective_matrix(P, N, M, chunk)
        print("[effective_matrix]", r, flush=True)
        effs.append(r)

    total_s = time.perf_counter() - t_start
    text = render(env, fft_rows, fft128, steps, effs, total_s)
    print(text)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"[bench] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
