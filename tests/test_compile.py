"""Compiler and tiling tests (owc/compile.py, owc/tiling.py; DESIGN.md section 4, plan sections 4 and 5).

Problems are tiny (P <= 24, n <= 48 samples per side, oversample 1) and run on the CPU in complex128, where
every operation is deterministic, so resume and tiling identities are checked bitwise. ``owc.archs`` and
``owc.noise`` are being written in parallel: the compiler is exercised with the built-in architecture A
(``owc.archs`` masked) and with local stand-ins for both packages; one optional test uses the real
``owc.noise`` when it imports.

Note: the first ``backward()`` of a process starts the autograd engine's device threads, which initialises
HIP (~14 s on the ROCm box); whichever test trains first pays it once.
"""
from __future__ import annotations

import dataclasses
import io
import math
import sys
import types

import pytest
import torch

from owc.compile import (CompileResult, WarmupCosine, build_system, compile_matrix, eval_chunk, evaluate,
                         quant_beta, wavefront_matching, wfm_supported)
from owc.config import CompileConfig, NoiseConfig, OpticsConfig
from owc.metrics import act_rel_error, matrix_rel_error, rel_error
from owc.system import TWO_PI, DeviceDraw, OpticalSystem
from owc.tiling import TiledSystem, compile_tiled, lifted_columns, split_tiles, tile_seed

TIMING_KEYS = {"seconds", "eval_seconds", "gpu_mem", "compile_seconds", "train_seconds", "seconds_per_step",
               "gpu_peak_gb", "resumed", "wfm", "tile_compile_seconds"}


@pytest.fixture(autouse=True)
def _builtin_arch(monkeypatch):
    """Use the built-in architecture A: ``from owc.archs import build_system`` raises ImportError."""
    monkeypatch.setitem(sys.modules, "owc.archs", None)


@pytest.fixture(autouse=True, scope="module")
def _one_thread():
    """These grids are tiny (n <= 48): intra-op threads only add contention (10x slower on a loaded box)."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def optics(**kw) -> OpticsConfig:
    base = dict(P=24, K=3, oversample=1, pad_factor=2, levels=0, dtype="complex128", d_rel=0.5, pitch_wl=4.0)
    base.update(kw)
    return OpticsConfig(**base)


def ccfg(**kw) -> CompileConfig:
    base = dict(objective="matrix", steps=300, batch=16, lr=0.1, warmup_steps=10, eval_every=100,
                eval_samples=512, prune=False, seed=0, checkpoint_every=0)
    base.update(kw)
    return CompileConfig(**base)


def gauss(M: int, N: int, seed: int) -> torch.Tensor:
    return torch.randn(M, N, generator=torch.Generator().manual_seed(seed), dtype=torch.float64).float() / N ** 0.5


def strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in TIMING_KEYS}


class _Crash(Exception):
    pass


def crash_on(text: str):
    """A log callable that raises (a simulated kill) right after the compiler logs ``text``."""
    def log(*args, **kw):
        if text in " ".join(str(a) for a in args):
            raise _Crash(text)
    return log


# ------------------------------------------------------------------------------------------------
# schedules
# ------------------------------------------------------------------------------------------------

def test_quant_beta_schedule():
    T = 100
    assert [quant_beta(t, T, 0, 0.3, 0.7) for t in (0, 50, 99)] == [0.0, 0.0, 0.0]        # continuous plates
    assert quant_beta(0, T, 16, 0.3, 0.7) == 0.0
    assert quant_beta(29, T, 16, 0.3, 0.7) == 0.0
    assert quant_beta(30, T, 16, 0.3, 0.7) == 0.0                                           # ramp starts
    assert quant_beta(50, T, 16, 0.3, 0.7) == pytest.approx(0.5, abs=1e-15)
    assert quant_beta(70, T, 16, 0.3, 0.7) == 1.0
    assert quant_beta(99, T, 16, 0.3, 0.7) == 1.0
    assert [quant_beta(t, T, 4, 0.5, 0.5) for t in (49, 50, 51)] == [0.0, 1.0, 1.0]         # step function
    betas = [quant_beta(t, T, 8, 0.2, 0.9) for t in range(T)]
    assert all(b2 >= b1 for b1, b2 in zip(betas, betas[1:]))


def test_warmup_cosine_schedule():
    f = WarmupCosine(steps=100, warmup=10, final_frac=0.05)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0) and f(10) == pytest.approx(1.0)
    assert f(99) == pytest.approx(0.05, abs=1e-15)
    vals = [f(t) for t in range(10, 100)]
    assert all(b <= a + 1e-15 for a, b in zip(vals, vals[1:]))                              # monotone decay
    assert f(55) == pytest.approx(0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * 45 / 89)))
    assert WarmupCosine(10, 0, 0.1)(0) == 1.0 and WarmupCosine(1, 0, 0.1)(0) == 1.0


def test_training_follows_the_beta_and_lr_schedules(monkeypatch):
    seen = []
    orig = OpticalSystem.forward

    def recording_forward(self, z, draw=None, return_complex=False):
        if torch.is_grad_enabled():                       # training forwards only (evaluation is no_grad)
            seen.append(self.stack.beta)
        return orig(self, z, draw, return_complex)

    monkeypatch.setattr(OpticalSystem, "forward", recording_forward)
    c = ccfg(steps=40, eval_every=5, anneal_start=0.25, anneal_end=0.75, warmup_steps=4)
    r = compile_matrix(gauss(6, 6, 0), optics(levels=8), c, device="cpu", log=None)
    assert seen == [quant_beta(t, 40, 8, 0.25, 0.75) for t in range(40)]
    f = WarmupCosine(40, 4, c.lr_final_frac)
    for row in r.history:
        assert row["beta"] == quant_beta(row["step"], 40, 8, 0.25, 0.75)
        assert row["lr"] == pytest.approx(c.lr * f(row["step"]), rel=1e-12)
    seen.clear()
    compile_matrix(gauss(6, 6, 0), optics(levels=0), ccfg(steps=10), device="cpu", log=None)
    assert seen == [0.0] * 10                             # continuous plates never quantise


# ------------------------------------------------------------------------------------------------
# training
# ------------------------------------------------------------------------------------------------

def test_loss_decreases_tenfold_on_a_tiny_problem():
    W = gauss(8, 8, 1)
    r = compile_matrix(W, optics(P=24, K=3), ccfg(steps=300), device="cpu", log=None)
    h = r.history
    assert [row["step"] for row in h] == [0, 100, 200, 300]
    err0 = h[0]["matrix_err"]
    # the training loss is a squared relative error whose expectation for x ~ N(0, I) (signed encoding) is
    # matrix_err^2, so err0^2 is the initial loss
    assert h[-1]["loss"] <= 0.1 * err0 ** 2
    assert r.metrics["matrix_err"] <= 0.1 * err0
    assert r.metrics["steps_done"] == 300 and not r.pruned
    for key in ("step", "loss", "lr", "beta", "matrix_err", "act_err", "eta", "seconds", "gpu_mem",
                "matrix_err_cont", "act_err_cont", "quant_penalty"):
        assert key in h[-1]
    for key in ("steps_done", "compile_seconds", "gpu_peak_gb", "free_phases_per_weight", "n_params", "init",
                "objective", "matrix_err", "act_err", "scale", "eta", "eta_signal", "eta_plane", "imag_frac",
                "quant_penalty", "gaussian_eval", "seconds_per_step"):
        assert key in r.metrics
    assert r.metrics["free_phases_per_weight"] == pytest.approx(3 * 24 ** 2 / 64)
    assert r.metrics["n_params"] == 3 * 24 ** 2
    assert r.metrics["gaussian_eval"] is True
    assert r.W_opt.shape == (8, 8) and r.C_opt.is_complex() and torch.equal(r.W_opt, r.C_opt.real)


def test_evaluation_uses_the_fabricated_quantised_plates():
    L = 4
    r = compile_matrix(gauss(6, 6, 2), optics(levels=L), ccfg(steps=60, eval_every=20), device="cpu", log=None)
    st = r.system.stack
    assert st.beta == 1.0                                  # returned in the fabricated state
    delta = TWO_PI / L
    for k in range(st.K):                                  # exactly L etch depths
        ph = st.fab_phase(k).detach()
        lv = torch.round(ph / delta)
        assert torch.equal(ph, lv * delta)
        assert set(lv.unique().tolist()) <= set(range(L))
    C1 = r.system.effective_matrix(complex=True)
    assert torch.equal(C1, r.C_opt)
    e1, _ = matrix_rel_error(C1.real, r.W_target)
    r.system.set_quant_beta(0.0)
    C0 = r.system.effective_matrix(complex=True)
    r.system.set_quant_beta(1.0)
    e0, _ = matrix_rel_error(C0.real, r.W_target)
    assert r.metrics["matrix_err"] == pytest.approx(e1, rel=1e-12)
    assert r.metrics["matrix_err_cont"] == pytest.approx(e0, rel=1e-12)
    assert e1 != e0 and r.metrics["quant_penalty"] == pytest.approx(e1 - e0, rel=1e-9, abs=1e-15)
    row0 = r.history[0]                                    # beta = 0 while training, eval still at beta = 1
    assert row0["beta"] == 0.0 and row0["matrix_err"] != row0["matrix_err_cont"]


def test_activation_objective_beats_matrix_objective_on_anisotropic_inputs():
    g = torch.Generator().manual_seed(3)
    N = M = 16
    W = torch.randn(M, N, generator=g) / N ** 0.5
    Q, _ = torch.linalg.qr(torch.randn(N, N, generator=g))
    s = torch.tensor([10.0, 6.0, 3.0] + [0.03] * (N - 3))          # three dominant input directions

    def acts(n):
        return (torch.randn(n, N, generator=g) * s) @ Q.T

    Xtr, Xev = acts(2048), acts(512)
    o, c = optics(P=16, K=2), ccfg(steps=200)          # fppw = 2: not enough to fit every direction
    ra = compile_matrix(W, o, dataclasses.replace(c, objective="activation"), X_train=Xtr, X_eval=Xev,
                        device="cpu", log=None)
    rm = compile_matrix(W, o, c, X_train=Xtr, X_eval=Xev, device="cpu", log=None)
    # measured: 0.014 vs 0.55; the activation fit only spends capacity on the occupied subspace
    assert ra.metrics["act_err"] < 0.25 * rm.metrics["act_err"]
    assert ra.metrics["matrix_err"] > rm.metrics["matrix_err"]
    assert ra.metrics["gaussian_eval"] is False and ra.metrics["objective_metric"] == "act_err"
    assert isinstance(ra.scale, float) and ra.scale == ra.metrics["act_scale"]
    assert rm.scale == rm.metrics["scale"]


def test_per_channel_gains_do_not_lose_to_a_global_gain():
    W = gauss(16, 16, 4) * torch.logspace(-1, 1, 16)[:, None]   # output rows spanning 100x in norm
    o = optics(P=16, K=2)                                       # fppw 2: the optics cannot also equalise rows
    c = ccfg(steps=300, batch=32, eval_every=100)
    rg = compile_matrix(W, o, c, device="cpu", log=None)
    rp = compile_matrix(W, o, dataclasses.replace(c, gain="per_channel"), device="cpu", log=None)
    # measured 0.075 vs 0.146 here (median over 6 matrices 0.083 vs 0.185, see the owc.compile docstring)
    assert rp.metrics["matrix_err"] < 0.8 * rg.metrics["matrix_err"]
    assert isinstance(rp.scale, torch.Tensor) and rp.scale.shape == (16,)
    assert len(rp.metrics["learned_rel_gain"]) == 16 and rp.metrics["n_gain_params"] == 16
    assert rp.history[0]["gain_range"] == 1.0 and rp.history[-1]["gain_range"] > 2.0     # equal start, learned
    # same plates: per-channel least squares nests the global fit, so it can only be lower
    for X in (None, gauss(256, 16, 5)):
        eg = evaluate(rg.system, W, X, gain="global", n_probe=256)
        ep = evaluate(rg.system, W, X, gain="per_channel", n_probe=256)
        assert ep["matrix_err"] <= eg["matrix_err"] and ep["act_err"] <= eg["act_err"]
    # the closed-form initialisation is available too (signs and magnitudes of the initial LS gains)
    rc = compile_matrix(W, o, dataclasses.replace(c, gain="per_channel", steps=0), device="cpu", log=None,
                        gain_init="closed_form")
    assert rc.metrics["gain_init"] == "closed_form" and rc.history[0]["gain_range"] > 1.0


def test_auto_prune_stops_clearly_losing_runs():
    W, o = gauss(6, 6, 6), optics(P=16, K=2)
    c = ccfg(steps=50, eval_every=100, prune=True, prune_at=0.2, prune_factor=3.0)
    r = compile_matrix(W, o, c, baseline_err=1e-6, device="cpu", log=None)
    assert r.pruned and r.metrics["pruned"] and r.metrics["steps_done"] == 10
    assert [h["step"] for h in r.history] == [0, 10]
    assert r.metrics["prune"]["pruned"] and r.metrics["prune"]["limit"] == pytest.approx(3e-6)
    r2 = compile_matrix(W, o, c, baseline_err=10.0, device="cpu", log=None)
    assert not r2.pruned and r2.metrics["steps_done"] == 50 and r2.metrics["prune"]["pruned"] is False
    r3 = compile_matrix(W, o, dataclasses.replace(c, prune=False), baseline_err=1e-6, device="cpu", log=None)
    assert not r3.pruned and r3.metrics["steps_done"] == 50


# ------------------------------------------------------------------------------------------------
# checkpoint / resume
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("gain", ["global", "per_channel"])
def test_resume_reproduces_an_uninterrupted_run_exactly(tmp_path, gain):
    W, o = gauss(6, 6, 7), optics(P=16, K=2, levels=8)
    c = ccfg(steps=50, eval_every=10, checkpoint_every=20, batch=8, gain=gain, objective="activation")
    Xtr, Xev = gauss(128, 6, 8) * 3.0, gauss(64, 6, 9) * 3.0
    ref = compile_matrix(W, o, c, X_train=Xtr, X_eval=Xev, device="cpu", log=None)
    for i, crash in enumerate(["ckpt: saved step 20", "eval step 30/"]):     # just after / 10 steps after a ckpt
        rd = tmp_path / f"run{i}"
        with pytest.raises(_Crash):
            compile_matrix(W, o, c, X_train=Xtr, X_eval=Xev, device="cpu", run_dir=rd, log=crash_on(crash))
        assert (rd / "ckpt.pt").exists()
        logs = []
        res = compile_matrix(W, o, c, X_train=Xtr, X_eval=Xev, device="cpu", run_dir=rd, log=logs.append)
        assert any("resumed" in m and "step 20/50" in m for m in logs)
        assert torch.equal(res.system.stack.phases, ref.system.stack.phases)
        assert torch.equal(res.C_opt, ref.C_opt)
        assert [strip(h) for h in res.history] == [strip(h) for h in ref.history]
        assert strip(res.metrics) == strip(ref.metrics) and res.metrics["resumed"] is True
        if gain == "per_channel":
            assert torch.equal(res.scale, ref.scale)
        else:
            assert res.scale == ref.scale
        # a finished checkpoint returns the stored result without training or evaluating again
        logs2 = []
        again = compile_matrix(W, o, c, X_train=Xtr, X_eval=Xev, device="cpu", run_dir=rd, log=logs2.append)
        assert any("holds the finished compile" in m for m in logs2) and not any("eval step" in m for m in logs2)
        assert torch.equal(again.C_opt, ref.C_opt) and strip(again.metrics) == strip(ref.metrics)
        assert torch.equal(again.system.effective_matrix(complex=True), ref.C_opt)


def test_checkpoint_of_a_different_problem_is_set_aside(tmp_path):
    o, c = optics(P=16, K=2), ccfg(steps=20, eval_every=10, checkpoint_every=10)
    compile_matrix(gauss(6, 6, 10), o, c, device="cpu", run_dir=tmp_path, log=None)
    logs = []
    r = compile_matrix(gauss(6, 6, 11), o, c, device="cpu", run_dir=tmp_path, log=logs.append)
    assert (tmp_path / "ckpt.pt.stale").exists() and any("different problem" in m for m in logs)
    fresh = compile_matrix(gauss(6, 6, 11), o, c, device="cpu", log=None)
    assert torch.equal(r.C_opt, fresh.C_opt)


# ------------------------------------------------------------------------------------------------
# wavefront matching
# ------------------------------------------------------------------------------------------------

def test_wfm_warm_start_beats_random_init_at_step_zero():
    W, o = gauss(8, 8, 1), optics(P=24, K=3)
    rw = compile_matrix(W, o, ccfg(steps=0, init="wfm", wfm_iters=10), device="cpu", log=None)
    rr = compile_matrix(W, o, ccfg(steps=0, init="random"), device="cpu", log=None)
    # measured 0.756 vs 0.999: WFM aligns every column's output with its target at the reference phase
    assert rw.metrics["matrix_err"] < 0.85 * rr.metrics["matrix_err"]
    assert rw.metrics["wfm"]["sweeps"] == 10 and rw.metrics["wfm"]["fidelity"] > 0.3        # measured 0.465
    # the classic per-mode phase alignment (MPLC mode sorters) leaves every column's output phase free, which
    # a homodyne readout cannot tolerate: hardly better than random (measured 0.972)
    rp = compile_matrix(W, o, ccfg(steps=0, init="wfm", wfm_iters=10), device="cpu", log=None, wfm_phase="per_mode")
    assert rw.metrics["matrix_err"] < rp.metrics["matrix_err"] - 0.1
    # WFM then trains further
    rt = compile_matrix(W, o, ccfg(steps=100, init="wfm", wfm_iters=10), device="cpu", log=None)
    assert rt.metrics["matrix_err"] < 0.5 * rw.metrics["matrix_err"]


@pytest.mark.parametrize("mode", ["common", "per_mode"])
def test_wfm_sweeps_are_monotone_coordinate_ascent(mode):
    N = M = 8
    sysm = OpticalSystem(optics(P=24, K=3), N, M, device="cpu", init="wfm")
    W_t = sysm.target_lift(gauss(M, N, 12))
    recs = wavefront_matching(sysm, W_t, sweeps=8, max_modes=0, phase_mode=mode)
    obj = [r["objective"] for r in recs]
    assert len(obj) == 9 and obj[-1] > obj[0]
    # every plate update maximises a linear functional exactly; allow complex128 round-off of the sums
    for a, b in zip(obj, obj[1:]):
        assert b >= a - 1e-10 * abs(a)


def test_wfm_overlap_equals_the_effective_matrix_correlation():
    """sum_j <o_j, u_j> computed by WFM's forward/adjoint fields = <W_t, C>_F / s0 from unit-vector probes."""
    N, M = 6, 5
    sysm = OpticalSystem(optics(P=24, K=3, oversample=2), N, M, device="cpu", init="random",
                         generator=torch.Generator().manual_seed(0))
    W_t = sysm.target_lift(gauss(M, N, 13)).double()
    recs = wavefront_matching(sysm, W_t, sweeps=2, max_modes=0, phase_mode="common")
    C = sysm.effective_matrix(complex=True)
    s0 = float(torch.linalg.vector_norm(W_t, dim=0).max())
    expect = float((W_t * C.real).sum()) / s0
    # two independent complex128 paths (cropped segments + adjoint fields vs fused probe readout)
    assert recs[-1]["objective"] == pytest.approx(expect, rel=1e-10, abs=1e-13)
    assert wfm_supported(sysm)


def test_wfm_with_activation_inputs_fits_the_occupied_subspace():
    g = torch.Generator().manual_seed(3)
    N = M = 16
    W = torch.randn(M, N, generator=g) / N ** 0.5
    Q, _ = torch.linalg.qr(torch.randn(N, N, generator=g))
    X = (torch.randn(1024, N, generator=g) * torch.tensor([10.0, 6.0, 3.0] + [0.03] * 13)) @ Q.T
    o, c = optics(P=16, K=2), ccfg(steps=0, objective="activation", init="wfm", wfm_iters=20)
    ra = compile_matrix(W, o, c, X_train=X, X_eval=X[:256], device="cpu", log=None)            # auto
    rb = compile_matrix(W, o, c, X_train=X, X_eval=X[:256], device="cpu", log=None, wfm_inputs="basis")
    assert ra.metrics["wfm"]["inputs"] == "activations" and rb.metrics["wfm"]["inputs"] == "basis"
    assert ra.metrics["act_err"] < rb.metrics["act_err"]               # measured 0.47 vs 0.84


# ------------------------------------------------------------------------------------------------
# evaluation conventions, encodings, construction, noise
# ------------------------------------------------------------------------------------------------

def test_evaluate_conventions():
    N, M = 7, 5
    sysm = OpticalSystem(optics(P=16, K=2), N, M, device="cpu", generator=torch.Generator().manual_seed(1))
    W, X = gauss(M, N, 14), gauss(300, N, 15)
    m = evaluate(sysm, W, X)
    C = sysm.effective_matrix(complex=True)
    e, s = matrix_rel_error(C.real, W)
    ea, sa = act_rel_error(C.real, W, X)
    assert m["matrix_err"] == pytest.approx(e, rel=1e-12) and m["scale"] == pytest.approx(s, rel=1e-12)
    assert m["act_err"] == pytest.approx(ea, rel=1e-12) and m["act_scale"] == pytest.approx(sa, rel=1e-12)
    assert m["imag_frac"] == pytest.approx(float(C.imag.norm() / C.norm()), rel=1e-12)
    assert 0.0 <= m["eta_signal"] <= m["eta"] <= m["eta_plane"] <= 1.0 + 1e-12
    assert m["gaussian_eval"] is False and m["n_eval"] == 300
    fixed = evaluate(sysm, W, X, gain=m["scale"])                         # a fixed gain is not refitted
    assert fixed["matrix_err"] == pytest.approx(m["matrix_err"], rel=1e-12)
    assert fixed["act_err"] >= m["act_err"] - 1e-15
    gm = evaluate(sysm, W, None, n_probe=1000, probe_seed=3)
    assert gm["gaussian_eval"] is True and gm["n_eval"] == 1000
    assert evaluate(sysm, W, None, n_probe=1000, probe_seed=3)["act_err"] == gm["act_err"]


def test_pair_encoding_reports_signed_equivalent_and_common_mode():
    N = M = 6
    o = optics(P=24, K=3, encoding="pair", pair_layout="split")
    W = gauss(M, N, 16)
    r = compile_matrix(W, o, ccfg(steps=150), device="cpu", log=None)
    assert r.W_opt.shape == (M, 2 * N) and r.W_target.shape == (M, 2 * N)
    assert torch.equal(r.W_target, torch.cat([W, -W], 1))
    A, B = r.W_opt[:, :N].double(), r.W_opt[:, N:].double()
    e, sd = rel_error((A - B) / 2, W)
    assert r.metrics["matrix_err_signed"] == pytest.approx(e, rel=1e-12)
    assert r.metrics["common_mode"] == pytest.approx(float((sd * (A + B) / 2).norm() / W.double().norm()),
                                                     rel=1e-12)
    assert r.metrics["matrix_err"] < 0.5 * r.history[0]["matrix_err"]


def test_build_system_and_prepare_hook(monkeypatch, tmp_path):
    o = optics(P=16, K=2)
    assert isinstance(build_system("A", o, 5, 6, device="cpu"), OpticalSystem)
    with pytest.raises(RuntimeError, match="owc.archs"):
        build_system("B", o, 5, 6)
    calls = {"n_prepare": 0}

    class Prepared(OpticalSystem):
        def prepare(self, W_target, X_train, ccfg_, log):
            calls["n_prepare"] += 1
            calls["prepare"] = (tuple(W_target.shape), None if X_train is None else tuple(X_train.shape),
                                ccfg_.objective)

    def fake_build(arch, optics_, M, N, W=None, arch_params=None, device=None, generator=None, init="random",
                   init_scale=1.0):
        calls["build"] = (arch, M, N, tuple(W.shape), arch_params)
        return Prepared(optics_, N, M, device=device, generator=generator, init=init, init_scale=init_scale)

    fake = types.ModuleType("owc.archs")
    fake.build_system = fake_build
    monkeypatch.setitem(sys.modules, "owc.archs", fake)
    r = compile_matrix(gauss(5, 6, 17), o, ccfg(steps=5), X_train=gauss(32, 6, 18), arch="Z",
                       arch_params={"k": 1}, device="cpu", log=None, run_dir=tmp_path)
    assert calls["build"] == ("Z", 5, 6, (5, 6), {"k": 1})                # build_system(arch, optics, M, N, ...)
    assert calls["prepare"] == ((5, 6), (32, 6), "matrix") and calls["n_prepare"] == 1
    assert isinstance(r.system, Prepared) and r.metrics["arch"] == "Z"
    again = compile_matrix(gauss(5, 6, 17), o, ccfg(steps=5), X_train=gauss(32, 6, 18), arch="Z",
                           arch_params={"k": 1}, device="cpu", log=None, run_dir=tmp_path)
    assert calls["n_prepare"] == 1 and torch.equal(again.C_opt, r.C_opt)   # restored from the checkpoint
    r1 = compile_matrix(gauss(5, 6, 17), o, ccfg(steps=0, init="wfm"), arch="Z", device="cpu", log=None)
    assert wfm_supported(r1.system) and r1.metrics["wfm"]["sweeps"] == 20     # unchanged forward: WFM applies

    class Modified(Prepared):                             # a different forward model: WFM does not apply
        def forward(self, z, draw=None, return_complex=False):
            return 2.0 * super().forward(z, draw, return_complex)

    fake.build_system = lambda arch, optics_, M, N, **kw: Modified(
        optics_, N, M, device=kw["device"], generator=kw["generator"], init=kw["init"])
    logs = []
    r2 = compile_matrix(gauss(5, 6, 17), o, ccfg(steps=0, init="wfm"), arch="Z", device="cpu", log=logs.append)
    assert not wfm_supported(r2.system) and r2.metrics["wfm"] is None
    assert any("not available" in m for m in logs) and float(r2.system.stack.phases.detach().abs().sum()) > 0


def test_activation_objective_without_activations_warns_and_uses_gaussians():
    with pytest.warns(UserWarning, match="without X_train"):
        r = compile_matrix(gauss(5, 5, 19), optics(P=16, K=2), ccfg(steps=5, objective="activation"),
                           device="cpu", log=None)
    assert r.metrics["gaussian_eval"] is True and r.metrics["objective_metric"] == "matrix_err"


def test_invalid_settings_raise():
    W, o = gauss(4, 4, 0), optics(P=16, K=1)
    for bad in (dict(objective="nope"), dict(gain="nope"), dict(init="nope")):
        with pytest.raises(ValueError):
            compile_matrix(W, o, ccfg(steps=1, **bad), device="cpu", log=None)
    with pytest.raises(ValueError):
        compile_matrix(W, o, ccfg(steps=1), X_train=gauss(8, 5, 0), device="cpu", log=None)


def test_noise_injection_samples_a_device_every_step(monkeypatch):
    calls = []

    def sample_draw(noise, system, generator, scale=1.0):
        calls.append(scale)
        st = system.stack
        pn = noise.etch_sigma * scale * torch.randn(st.K, st.P, st.P, generator=generator, dtype=torch.float64)
        return DeviceDraw(phase_noise=pn.to(st.phases.dtype))

    fake = types.ModuleType("owc.noise")
    fake.sample_draw = sample_draw
    monkeypatch.setitem(sys.modules, "owc.noise", fake)
    W, o, nz = gauss(6, 6, 20), optics(P=16, K=2), NoiseConfig(etch_sigma=0.2)
    c = ccfg(steps=30, eval_every=10, noise_train=True, noise_train_scale=0.5)
    r = compile_matrix(W, o, c, noise=nz, device="cpu", log=None)
    assert calls == [0.5] * 30 and r.metrics["noise_train"] is True
    r0 = compile_matrix(W, o, dataclasses.replace(c, noise_train=False), noise=nz, device="cpu", log=None)
    assert not torch.equal(r.system.stack.phases, r0.system.stack.phases)
    r1 = compile_matrix(W, o, c, noise=nz, device="cpu", log=None)        # draws are seeded: reproducible
    assert torch.equal(r.system.stack.phases, r1.system.stack.phases)
    calls.clear()
    logs = []
    compile_matrix(W, o, c, noise=None, device="cpu", log=logs.append)    # nothing to inject
    assert calls == [] and any("no NoiseConfig" in m for m in logs)
    monkeypatch.setitem(sys.modules, "owc.noise", None)
    with pytest.raises(RuntimeError, match="owc.noise"):
        compile_matrix(W, o, c, noise=nz, device="cpu", log=None)


def test_noise_injection_with_the_real_noise_module():
    noise = pytest.importorskip("owc.noise")
    assert hasattr(noise, "sample_draw")
    W, o = gauss(6, 6, 21), optics(P=16, K=2, levels=8)
    nz = NoiseConfig(etch_sigma=0.05, shift_px=0.1, level_offset=0.05)
    r = compile_matrix(W, o, ccfg(steps=20, eval_every=10, noise_train=True), noise=nz, device="cpu", log=None)
    assert r.metrics["noise_train"] is True and math.isfinite(r.metrics["matrix_err"])


def test_evaluation_chunk_is_capped_by_memory():
    class _Stack:
        def __init__(self, n, cd):
            self.n, self.cdtype = n, cd

    class _Sys(torch.nn.Module):
        def __init__(self, n, cd=torch.complex64):
            super().__init__()
            self.s = _Stack(n, cd)

        def plate_stacks(self):
            return [self.s]

    budget = eval_chunk.__globals__["EVAL_MEM_BYTES"]
    assert eval_chunk(_Sys(256), 64) == 64                                  # small grids: as requested
    assert eval_chunk(_Sys(4096), 64) == max(1, int(budget // (4 * 4096 ** 2 * 8)))   # 8 at the 4 GiB default
    assert eval_chunk(_Sys(4096, torch.complex128), 64) == max(1, int(budget // (4 * 4096 ** 2 * 16)))
    assert eval_chunk(_Sys(65536), 64) == 1


def test_results_are_picklable():
    r = compile_matrix(gauss(5, 5, 22), optics(P=16, K=2), ccfg(steps=5), device="cpu", log=None)
    buf = io.BytesIO()
    torch.save(r, buf)
    buf.seek(0)
    r2 = torch.load(buf, weights_only=False)
    assert isinstance(r2, CompileResult)
    assert torch.equal(r2.system.effective_matrix(complex=True), r.C_opt)


# ------------------------------------------------------------------------------------------------
# tiling
# ------------------------------------------------------------------------------------------------

def test_split_tiles_covers_the_matrix_once():
    assert split_tiles(12, 10, 8) == [(0, 0, 8, 8), (0, 8, 8, 2), (8, 0, 4, 8), (8, 8, 4, 2)]
    assert split_tiles(4, 4, 8) == [(0, 0, 4, 4)]
    assert split_tiles(6, 9, (4, 3)) == [(0, 0, 4, 3), (0, 3, 4, 3), (0, 6, 4, 3),
                                         (4, 0, 2, 3), (4, 3, 2, 3), (4, 6, 2, 3)]
    for M, N, t in [(17, 5, 4), (2048, 2048, 576), (3, 1000, 128)]:
        cover = torch.zeros(M, N, dtype=torch.int32)
        for r0, c0, m, n in split_tiles(M, N, t):
            assert 0 < m <= t and 0 < n <= t
            cover[r0:r0 + m, c0:c0 + n] += 1
        assert bool((cover == 1).all())
    with pytest.raises(ValueError):
        split_tiles(4, 4, 0)
    assert tile_seed(5, 0) == 5 and len({tile_seed(5, i) for i in range(50)}) == 50
    assert lifted_columns(2, 3, 10, "signed").tolist() == [2, 3, 4]
    assert lifted_columns(2, 3, 10, "pair").tolist() == [2, 3, 4, 12, 13, 14]


@pytest.mark.parametrize("encoding", ["signed", "pair"])
def test_compile_tiled_equals_independent_tile_compiles(encoding):
    M, N, tile = (12, 10, 8) if encoding == "signed" else (6, 6, 4)
    o = optics(P=16, K=2, encoding=encoding, pair_layout="split")
    c = ccfg(steps=30, eval_every=10, objective="activation", eval_samples=200)
    W = gauss(M, N, 23)
    Xtr, Xev = gauss(256, N, 24) * 2.0, gauss(200, N, 25) * 2.0
    res = compile_tiled(W, tile, o, c, X_train=Xtr, X_eval=Xev, device="cpu", log=None)
    boxes = split_tiles(M, N, tile)
    assert [(t.r0, t.c0, t.m, t.n) for t in res.tiles] == boxes and len(res.systems) == len(boxes)
    # each tile is exactly the stand-alone compile of its block (same seed, sliced activations)
    for i, t in enumerate(res.tiles):
        r0, c0, m, n = boxes[i]
        d = compile_matrix(W[r0:r0 + m, c0:c0 + n], o, dataclasses.replace(c, seed=tile_seed(c.seed, i)),
                           X_train=Xtr[:, c0:c0 + n], X_eval=Xev[:, c0:c0 + n], device="cpu", log=None)
        assert torch.equal(t.result.C_opt, d.C_opt) and t.scale == d.scale
        assert torch.equal(t.system.stack.phases, d.system.stack.phases)
    # assembled effective matrix = per-tile matrices times their gains, placed on (rows, lifted cols)
    NL = N if encoding == "signed" else 2 * N
    manual = torch.zeros(M, NL, dtype=torch.complex128)
    for t in res.tiles:
        manual[t.r0:t.r0 + t.m, lifted_columns(t.c0, t.n, N, encoding)] += t.scale * t.C_opt
    torch.testing.assert_close(res.C_opt, manual, rtol=1e-14, atol=1e-16)
    assert torch.equal(res.W_opt_full, res.C_opt.real)
    # electronic sum of lifted per-tile forwards == assembled matrix on the full lifted input
    x = Xev[:7].double()
    tsys = res.system
    y = tsys(tsys.lift(x))
    y_manual = torch.zeros(7, M, dtype=torch.float64)
    for t in res.tiles:
        y_manual[:, t.r0:t.r0 + t.m] += t.scale * t.system(t.system.lift(x[:, t.c0:t.c0 + t.n]))
    torch.testing.assert_close(y, y_manual, rtol=1e-13, atol=1e-15)
    # linearity of each tile (probe extraction vs field simulation), complex128
    torch.testing.assert_close(y, tsys.lift(x) @ res.W_opt_full.T, rtol=1e-10, atol=1e-12)
    # assembled metrics on the full matrix
    e, _ = rel_error(res.W_opt_full, res.W_target)
    ea, _ = rel_error(tsys.lift(Xev.double()) @ res.W_opt_full.T.double(), Xev.double() @ W.double().T)
    assert res.metrics["matrix_err"] == pytest.approx(e, rel=1e-12)
    assert res.metrics["act_err"] == pytest.approx(ea, rel=1e-12)
    e1, _ = rel_error(res.W_opt_full, res.W_target, fit_scale=False)
    assert res.metrics["matrix_err_norefit"] == pytest.approx(e1, rel=1e-12)
    assert res.metrics["matrix_err"] <= res.metrics["matrix_err_norefit"] + 1e-15
    assert res.metrics["n_tiles"] == len(boxes) and len(res.tile_table) == len(boxes)
    assert res.metrics["free_phases_per_weight"] == pytest.approx(len(boxes) * 2 * 16 ** 2 / (M * N))
    if encoding == "pair":
        assert "matrix_err_signed" in res.metrics and "common_mode" in res.metrics
    # the aggregated curve's matrix_err is the exact norm-weighted combination of the tile errors
    last = res.history[-1]
    wts = [float(t.system.target_lift(W[t.r0:t.r0 + t.m, t.c0:t.c0 + t.n].double()).pow(2).sum())
           for t in res.tiles]
    agg = math.sqrt(sum(w * t.result.metrics["matrix_err"] ** 2 for w, t in zip(wts, res.tiles)) / sum(wts))
    assert last["step"] == 30 and last["matrix_err"] == pytest.approx(agg, rel=1e-12)
    buf = io.BytesIO()                                         # the runner pickles results (compiled.pt)
    torch.save(res, buf)
    buf.seek(0)
    back = torch.load(buf, weights_only=False)
    torch.testing.assert_close(back.system.effective_matrix(complex=True), res.C_opt, rtol=0, atol=0)


def test_tiled_system_splits_device_draws_per_tile():
    M, N = 9, 7
    o = optics(P=16, K=2)
    boxes = split_tiles(M, N, 5)
    systems = [OpticalSystem(o, n, m, device="cpu", generator=torch.Generator().manual_seed(i))
               for i, (_, _, m, n) in enumerate(boxes)]
    scales = [0.5, 2.0, torch.linspace(1.0, 2.0, 4), -1.0]
    tsys = TiledSystem(boxes, systems, scales, M, N, o)
    g = torch.Generator().manual_seed(7)
    stack_draws = [DeviceDraw(phase_noise=0.3 * torch.randn(2, 16, 16, generator=g, dtype=torch.float64))
                   for _ in boxes]
    enc = torch.polar(1 + 0.1 * torch.randn(N, generator=g, dtype=torch.float64),
                      0.2 * torch.randn(N, generator=g, dtype=torch.float64))
    draw = DeviceDraw(stack_draws=stack_draws, enc_gain=enc, ref_offset=0.05)
    C = tsys.effective_matrix(draw, complex=True)
    manual = torch.zeros(M, N, dtype=torch.complex128)
    for i, ((r0, c0, m, n), s) in enumerate(zip(boxes, systems)):
        d = DeviceDraw(phase_noise=stack_draws[i].phase_noise, enc_gain=enc[c0:c0 + n], ref_offset=0.05)
        sc = torch.as_tensor(scales[i], dtype=torch.float64).reshape(-1, 1)
        manual[r0:r0 + m, c0:c0 + n] += sc * s.effective_matrix(d, complex=True)
    torch.testing.assert_close(C, manual, rtol=1e-14, atol=1e-16)
    z = gauss(4, N, 26).double()
    torch.testing.assert_close(tsys(z, draw, return_complex=True), z.to(C.dtype) @ C.T, rtol=1e-10, atol=1e-12)
    # input-power-weighted efficiency
    eff = tsys.efficiency(z, draw)
    num = den = 0.0
    for i, ((r0, c0, m, n), s) in enumerate(zip(boxes, systems)):
        zt = z[:, c0:c0 + n]
        d = DeviceDraw(phase_noise=stack_draws[i].phase_noise, enc_gain=enc[c0:c0 + n], ref_offset=0.05)
        pin = float((zt.pow(2) * enc[c0:c0 + n].abs().pow(2)).sum())
        num += pin * s.efficiency(zt, d)["eta"]
        den += pin
    assert eff["eta"] == pytest.approx(num / den, rel=1e-12)
    assert len(tsys.plate_stacks()) == 4 and len(tsys.quantized_levels()) == 4
    assert tsys.describe()["n_tiles"] == 4
    with pytest.raises(ValueError, match="stack draws"):
        tsys.effective_matrix(DeviceDraw(stack_draws=stack_draws[:2]))


def test_tiled_compile_resumes_after_a_crash(tmp_path):
    M, N = 8, 8
    o, c = optics(P=16, K=2), ccfg(steps=20, eval_every=10, checkpoint_every=10)
    W = gauss(M, N, 27)
    ref = compile_tiled(W, 4, o, c, device="cpu", log=None)
    with pytest.raises(_Crash):                               # killed inside tile 3 after its first checkpoint
        compile_tiled(W, 4, o, c, device="cpu", run_dir=tmp_path, log=crash_on("[tile 3/4 r4 c0 4x4] ckpt: saved step 10"))
    assert (tmp_path / "ckpt.pt").exists() and (tmp_path / "ckpt_tiles" / "t0002" / "ckpt.pt").exists()
    logs = []
    res = compile_tiled(W, 4, o, c, device="cpu", run_dir=tmp_path, log=logs.append)
    assert sum("holds the finished compile" in m for m in logs) == 2           # tiles 1 and 2 reloaded
    assert any("[tile 3/4" in m and "resumed" in m for m in logs)
    assert torch.equal(res.C_opt, ref.C_opt)
    assert strip(res.metrics) == strip(ref.metrics)
    assert not (tmp_path / "ckpt_tiles").exists() and not (tmp_path / "ckpt.pt").exists()


# ------------------------------------------------------------------------------------------------
# GPU
# ------------------------------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the ROCm/CUDA device")
def test_gpu_complex64_compile_trains_and_is_deterministic():
    W, o = gauss(16, 16, 28), optics(P=32, K=3, oversample=2, levels=16, dtype="complex64", d_rel=1.0)
    c = ccfg(steps=60, eval_every=30, batch=16, lr=0.1)
    r1 = compile_matrix(W, o, c, device="cuda", log=None)
    r2 = compile_matrix(W, o, c, device="cuda", log=None)
    assert r1.system.stack.phases.is_cuda and r1.metrics["gpu_peak_gb"] is not None
    assert torch.equal(r1.system.stack.phases, r2.system.stack.phases)     # bitwise reproducible phase gradients
    assert r1.metrics["matrix_err"] < 0.6 * r1.history[0]["matrix_err"]
