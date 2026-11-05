"""Tests for the experiment infrastructure (owc.runner, owc.queue, owc.report).

Sweep expansion and hashing, the run lifecycle (DONE skip, ERROR capture, checkpoint resume, compile reuse,
cross-sweep adoption, locking), artefacts and gates, every configs/*.yaml, the queue and the report. The
physics modules are replaced by small deterministic fakes injected through ``owc.runner.Registry``, so these
tests run on CPU without owc.compile / owc.baselines / owc.matrices / owc.noise / owc.bench.
"""
from __future__ import annotations

import collections
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from owc import runner
from owc.config import RunConfig, config_hash, from_dict, to_dict
from owc.metrics import equivalent_bits as _eqbits, summarize_mc
from owc.utils import REPO_ROOT

CONFIGS = sorted((REPO_ROOT / "configs").glob("*.yaml"))

# ------------------------------------------------------------------------------------------------
# fakes
# ------------------------------------------------------------------------------------------------

CALLS: collections.Counter = collections.Counter()
SEEN: dict = {"compile_run_dirs": [], "resumed_from": []}
BEHAVIOUR: dict = {}


class FakeSystem(torch.nn.Module):
    """Stand-in for an optical system: K random phase plates, quantised level maps, describe()."""

    def __init__(self, K: int, P: int, L: int):
        super().__init__()
        g = torch.Generator().manual_seed(K * 1000 + P)
        self.phases = torch.nn.Parameter(torch.rand(K, P, P, generator=g) * 2 * math.pi)
        self.L = L

    def phase_parameters(self):
        return [self.phases]

    def quantized_levels(self):
        d = 2 * math.pi / self.L
        return [torch.remainder(torch.round(self.phases.detach() / d), self.L).to(torch.uint8)]

    def describe(self):
        return {"fake": True, "K": int(self.phases.shape[0]), "P": int(self.phases.shape[1])}


def fake_load_matrix(spec, device=None):
    CALLS["load_matrix"] += 1
    if spec.source == "smollm2" and spec.name == "q_proj" and not spec.block:
        m = n = 576
    else:
        m, n = (spec.block[2], spec.block[3]) if spec.block else (spec.m, spec.n)
    g = torch.Generator().manual_seed(1000 + spec.seed)
    W = torch.randn(m, n, generator=g)
    X = torch.randn(64, n, generator=g) if spec.source != "synthetic" else None
    return types.SimpleNamespace(W=W, X_train=X, X_eval=X, meta={"fake": True})


def fake_baseline_table(W, X_eval=None, X_calib=None, rtn_bits=(2, 3, 4, 5, 6, 8), group_size=128):
    CALLS["baseline_table"] += 1
    act = X_eval is not None
    rtn = {b: {"fro": 0.1 * 2.0 ** (4 - b), "act": 0.08 * 2.0 ** (4 - b) if act else None} for b in rtn_bits}
    return {"rtn": rtn, "int4_rtn": rtn[4], "int3_rtn": rtn[3],
            "gptq4": {"fro": 0.09, "act": 0.06 if act else None}, "gptq3": {"fro": 0.18, "act": 0.12 if act else None}}


def fake_equivalent_bits(err, table, metric="fro"):
    pts = sorted((int(b), v[metric]) for b, v in table["rtn"].items() if v[metric] is not None)
    return _eqbits(err, [b for b, _ in pts], [e for _, e in pts])


def fake_quantize_rtn(W, bits, group_size=128, sym=False):
    s = W.abs().amax(dim=1, keepdim=True) / (2 ** (bits - 1) - 0.5)
    return torch.round(W / s) * s


def _fake_result(W, X_eval, optics, ccfg, start=0):
    m, n = W.shape
    fppw = optics.K * optics.P ** 2 / float(m * n)
    err = 0.2 / math.sqrt(fppw)                                # synthetic capacity law: INT4 (0.1) at fppw 4
    g = torch.Generator().manual_seed(7)
    noise = torch.randn(W.shape, generator=g)
    C_opt = (W + noise * (err * W.norm() / noise.norm())).to(torch.complex64)
    W_opt = C_opt.real            # a float view of the complex storage, as a real compiler returns it
    act = None if X_eval is None else 0.8 * err
    metrics = {"matrix_err": err, "act_err": act, "scale": 1.0, "eta": 0.2 * optics.P / 64, "eta_signal": 0.1,
               "eta_plane": 0.5, "imag_frac": 0.3}
    steps = ccfg.steps
    hist = [{"step": s, "matrix_err": err * (1 + 1.0 / (1 + s)), "act_err": None if act is None else act * 1.1,
             "beta": min(1.0, s / steps)} for s in range(0, steps + 1, max(1, ccfg.eval_every))]
    return types.SimpleNamespace(system=FakeSystem(optics.K, optics.P, optics.levels or 16), W=W, W_target=W,
                                 scale=1.0, metrics=metrics, history=hist, pruned=False, W_opt=W_opt,
                                 C_opt=C_opt, resumed_from=start)


def fake_compile_matrix(W, optics, ccfg, X_train=None, X_eval=None, arch="A", arch_params=None, noise=None,
                        baseline_err=None, device=None, run_dir=None, log=print):
    CALLS["compile"] += 1
    SEEN["compile_run_dirs"].append(Path(run_dir))
    ckpt = Path(run_dir) / "ckpt.pt"
    start = 0
    if ckpt.exists():
        start = int(torch.load(ckpt)["step"])
        log(f"fake compile: resumed at step {start}")
    SEEN["resumed_from"].append(start)
    crash_at = BEHAVIOUR.get("crash_at")
    if crash_at is not None and start < crash_at:
        torch.save({"step": crash_at}, ckpt)
        raise RuntimeError("simulated crash after checkpoint")
    if BEHAVIOUR.get("fail_K") == optics.K:
        raise ValueError(f"fake failure for K={optics.K}")
    return _fake_result(W, X_eval, optics, ccfg, start)


def fake_compile_tiled(W, tile, optics, ccfg, X_train=None, X_eval=None, arch="A", **kw):
    CALLS["compile_tiled"] += 1
    return _fake_result(W, X_eval, optics, ccfg)


def fake_compile_lowrank(W, optics, ccfg, X_train=None, X_eval=None, rank=64, residual_bits=4, inner_arch="A",
                         **kw):
    CALLS["compile_lowrank"] += 1
    return _fake_result(W, X_eval, optics, ccfg)


def fake_monte_carlo(system, W, X_eval, noise, draws, generator, gain="global"):
    CALLS["mc"] += 1
    if BEHAVIOUR.get("mc_fail"):
        raise RuntimeError("fake Monte Carlo failure")
    sev = (noise.etch_sigma + 0.1 * noise.shift_px + (1.0 / math.sqrt(noise.photons) if noise.photons else 0.0))
    base = 0.08 + 2.0 * sev
    errs = (base * (1 + 0.1 * torch.rand(draws, generator=generator))).tolist()
    per = [{"draw": i, "matrix_err": e, "act_err": 0.8 * e} for i, e in enumerate(errs)]
    return {"per_draw": per, "matrix": summarize_mc([p["matrix_err"] for p in per]),
            "act": summarize_mc([p["act_err"] for p in per])}


def fake_evaluate_bench(result, W, X_eval=None, bench=None, generator=None, log=print):
    CALLS["bench"] += 1
    return {"matrix_err": 1.5 * result.metrics["matrix_err"],
            "act_err": None if result.metrics["act_err"] is None else 1.5 * result.metrics["act_err"]}


FAKES = dict(load_matrix=fake_load_matrix, baseline_table=fake_baseline_table, equivalent_bits=fake_equivalent_bits,
             quantize_rtn=fake_quantize_rtn, compile_matrix=fake_compile_matrix, compile_tiled=fake_compile_tiled,
             compile_lowrank=fake_compile_lowrank, monte_carlo=fake_monte_carlo,
             evaluate_bench=fake_evaluate_bench)


@pytest.fixture
def reg():
    CALLS.clear()
    SEEN["compile_run_dirs"].clear()
    SEEN["resumed_from"].clear()
    BEHAVIOUR.clear()
    return runner.Registry(dict(FAKES))


def base_cfg(**over) -> dict:
    d = {"matrix": {"source": "synthetic", "kind": "gaussian", "m": 16, "n": 16, "seed": 0},
         "arch": "A",
         "optics": {"P": 16, "K": 2, "levels": 16, "oversample": 1, "pad_factor": 2},
         "compile": {"objective": "matrix", "steps": 4, "batch": 2, "eval_every": 2, "prune": False}}
    return runner.apply_overrides(d, runner.flatten_overrides(over)) if over else d


def run(sweeps, tmp_path, reg, **kw):
    kw.setdefault("echo", False)
    return runner.run_sweeps(sweeps, tmp_path / "runs", registry=reg, device="cpu", data_dir=tmp_path / "data", **kw)


# ------------------------------------------------------------------------------------------------
# YAML, expansion, labels
# ------------------------------------------------------------------------------------------------

def test_yaml_loader_reads_scientific_floats():
    d = runner.load_yaml("wavelength: 940e-9\nP: 256\nx: 1.5e+3\ny: -2E-3\nz: '1e3'\nlevels: 16\n")
    assert d == {"wavelength": 940e-9, "P": 256, "x": 1500.0, "y": -0.002, "z": "1e3", "levels": 16}
    assert isinstance(d["wavelength"], float) and isinstance(d["P"], int)


def test_sweep_expansion_counts_and_semantics():
    sw = runner.load_sweep({
        "name": "t", "base": base_cfg(),
        "sweep": {"optics.K": [1, 2, 4], "matrix.kind": ["gaussian", "orthogonal"]},
        "zip": {"optics.P": [16, 24], "compile.batch": [4, 2]},
        "runs": [{}, {"compile.lr": 0.1}, {"name": "special", "optics": {"levels": 8}}]})
    runs = runner.expand(sw, log=lambda *a: None)
    assert len(runs) == 3 * 2 * 2 * 3
    assert len({r.hash for r in runs}) == len(runs)
    for r in runs:
        assert (r.cfg.optics.P, r.cfg.compile.batch) in {(16, 4), (24, 2)}   # zipped, not crossed
        assert r.cfg.matrix.m == 16 and r.cfg.optics.oversample == 1      # nested override merged into base
        assert r.cfg.name.startswith("t/")
    special = [r for r in runs if r.label.endswith("special")]
    assert len(special) == 12 and all(r.cfg.optics.levels == 8 for r in special)
    assert sum(r.cfg.compile.lr == 0.1 for r in runs) == 12
    # several zip groups are crossed with each other
    sw2 = runner.load_sweep({"name": "t2", "base": base_cfg(),
                             "zip": [{"optics.P": [16, 24], "compile.batch": [4, 2]},
                                     {"optics.K": [1, 3, 5], "compile.lr": [0.01, 0.02, 0.03]}]})
    assert len(runner.expand(sw2, log=lambda *a: None)) == 6
    # no factors: one run with the base config
    assert len(runner.expand(runner.load_sweep({"name": "t3", "base": base_cfg()}), log=lambda *a: None)) == 1


def test_order_cost_runs_cheapest_first():
    # grids n = 2P >= 192: above the FFT model's launch-overhead floor, so the estimates differ
    runs = [{"optics.P": 256}, {"optics.P": 96}, {"optics.P": 128, "optics.K": 1}, {"optics.P": 128}]
    listed = runner.expand(runner.load_sweep({"name": "o", "base": base_cfg(), "runs": runs}), log=lambda *a: None)
    assert [r.cfg.optics.P for r in listed] == [256, 96, 128, 128]
    cost = runner.expand(runner.load_sweep({"name": "o", "base": base_cfg(), "runs": runs, "order": "cost"}),
                         log=lambda *a: None)
    est = [runner.estimate_seconds(r.cfg) for r in cost]
    assert est == sorted(est) and len(set(est)) == 4
    assert cost[-1].cfg.optics.P == 256
    # fewer plates on the same grid cost less
    k1 = [i for i, r in enumerate(cost) if (r.cfg.optics.P, r.cfg.optics.K) == (128, 1)][0]
    k2 = [i for i, r in enumerate(cost) if (r.cfg.optics.P, r.cfg.optics.K) == (128, 2)][0]
    assert k1 < k2


def test_duplicate_configs_run_once():
    sw = runner.load_sweep({"name": "dup", "base": base_cfg(), "runs": [{"optics.K": 2}, {}, {"notes": "x"}]})
    msgs = []
    runs = runner.expand(sw, log=msgs.append)
    assert len(runs) == 1 and len(msgs) == 2            # K=2 is the base value; notes are not hashed


def test_dotted_base_and_section_creation():
    sw = runner.load_sweep({"name": "dot", "base": {**base_cfg(), "optics.P": 24, "noise": None},
                            "runs": [{"noise.etch_sigma": 0.05}, {"noise": {"shift_px": 0.5}}, {}]})
    runs = runner.expand(sw, log=lambda *a: None)
    assert all(r.cfg.optics.P == 24 and r.cfg.optics.K == 2 for r in runs)
    assert runs[0].cfg.noise.etch_sigma == 0.05 and runs[0].cfg.noise.shift_px == 0.0
    assert runs[1].cfg.noise.shift_px == 0.5 and runs[2].cfg.noise is None


@pytest.mark.parametrize("bad, exc", [
    ({"zip": {"optics.P": [16, 24], "optics.K": [1]}}, ValueError),            # unequal zip lengths
    ({"sweep": {"optics.P": 16}}, ValueError),                                  # sweep values must be a list
    ({"runs": [{"optics.Pee": 3}]}, KeyError),                                  # unknown field
    ({"runs": [{"optics.wavelength": "abc"}]}, TypeError),                      # string in a float field
    ({"runs": [{"optics.levels": True}]}, TypeError),                           # bool in an int field
    ({"runs": [{"arch": "Z"}]}, ValueError),                                    # unknown architecture
    ({"runs": [{"export_gds": True, "optics.levels": 12}]}, ValueError),        # GDS needs L = 2^k
    ({"bogus": 1}, KeyError),                                                   # unknown sweep key
])
def test_expansion_errors(bad, exc):
    with pytest.raises(exc):
        runner.expand(runner.load_sweep({"name": "bad", "base": base_cfg(), **bad}), log=lambda *a: None)


def test_minimal_config_round_trip():
    for p in CONFIGS:
        for r in runner.expand(runner.load_sweep(p), log=lambda *a: None):
            mini = runner.minimal_config(r.cfg)
            back = runner.normalize_config(from_dict(runner.apply_overrides({}, runner.flatten_overrides(mini))))
            assert config_hash(back) == r.hash, (p.name, r.label, mini)
    assert runner.minimal_config(RunConfig()) == {}
    assert runner.minimal_config(from_dict({"noise": {}})) == {"noise": {}}       # ideal-noise section kept
    assert runner.minimal_config(from_dict({"optics": {"K": 3}, "notes": "x"})) == {"optics": {"K": 3}}


def test_labels():
    assert runner.make_label({}) == "base"
    assert runner.make_label({"optics.K": 4, "optics.P": 256}) == "K=4,P=256"
    assert runner.make_label({"matrix.seed": 1, "compile.seed": 2}) == "matrix.seed=1,compile.seed=2"
    assert runner.make_label({"noise.wavelength_drift": 1e-10, "matrix.block": [0, 0, 8, 8]}) == \
        "wavelength_drift=1e-10,block=[0,0,8,8]"


# ------------------------------------------------------------------------------------------------
# hashing
# ------------------------------------------------------------------------------------------------

def _h(d: dict) -> str:
    return config_hash(runner.normalize_config(from_dict(d)))


def test_hash_stable_and_spelling_independent():
    d = base_cfg()
    h = _h(d)
    assert h == _h(json.loads(json.dumps(d)))                                     # copies
    rev = {k: (dict(reversed(list(v.items()))) if isinstance(v, dict) else v) for k, v in reversed(list(d.items()))}
    assert h == _h(rev)                                                           # key order
    assert h == _h(base_cfg(optics={"d_rel": 1}))                                 # 1 == 1.0 (default d_rel)
    assert h == _h({**d, "name": "other", "notes": "free text"})                  # name/notes not hashed
    assert h == _h(runner.apply_overrides(base_cfg(), {"optics.P": 16}))           # dotted vs nested
    assert len(h) == 10 and all(c in "0123456789abcdef" for c in h)
    # stable across processes with different string-hash seeds
    code = ("import json,sys; from owc import runner; from owc.config import from_dict, config_hash;"
            "print(config_hash(runner.normalize_config(from_dict(json.loads(sys.argv[1])))))")
    for seed in ("0", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(REPO_ROOT)}
        out = subprocess.run([sys.executable, "-c", code, json.dumps(d)], capture_output=True, text=True,
                             env=env, cwd=str(REPO_ROOT), timeout=120)
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == h


def test_hash_uniqueness_and_compile_key():
    variants = [base_cfg(), base_cfg(optics={"K": 3}), base_cfg(optics={"levels": 8}),
                base_cfg(compile={"seed": 1}), base_cfg(matrix={"seed": 1}), base_cfg(arch="B"),
                base_cfg(noise={"etch_sigma": 0.01}), base_cfg(mc_draws=4), base_cfg(optics={"pitch_wl": 2.0})]
    hashes = [_h(v) for v in variants]
    assert len(set(hashes)) == len(hashes)
    ck = lambda d: runner.compile_key(runner.normalize_config(from_dict(d)))    # noqa: E731
    # evaluation-only settings share the compile; training settings do not
    assert ck(base_cfg()) == ck(base_cfg(noise={"etch_sigma": 0.01}, mc_draws=4)) == ck(base_cfg(export_gds=True))
    assert ck(base_cfg()) == ck(base_cfg(bench={}))
    assert ck(base_cfg()) != ck(base_cfg(optics={"K": 3}))
    nt = base_cfg(compile={"noise_train": True}, noise={"etch_sigma": 0.01})
    assert ck(nt) != ck(base_cfg(compile={"noise_train": True}, noise={"etch_sigma": 0.02}))


# ------------------------------------------------------------------------------------------------
# run lifecycle
# ------------------------------------------------------------------------------------------------

def _sweep(name="s", runs=None, **base_over):
    return runner.load_sweep({"name": name, "base": base_cfg(**base_over), "runs": runs or [{}]})


def test_run_one_writes_all_artefacts(tmp_path, reg):
    over = {"noise": {"etch_sigma": 0.05, "photons": 1000.0}, "mc_draws": 3, "bench": {}, "export_gds": True,
            "notes": "G2-corner"}
    cfg = runner.normalize_config(from_dict(base_cfg(**over)))
    rd = tmp_path / "runs" / "x" / config_hash(cfg)
    res = runner.run_one(cfg, rd, sweep="x", label="lbl", registry=reg, device="cpu", data_dir=tmp_path / "data",
                         echo=False)
    assert res["status"] == "done", res["error"]
    for f in ("config.yaml", "provenance.json", "metrics.json", "history.parquet", "mc.parquet", "phases.npy",
              "levels.npy", "scale.json", "layout.json", "log.txt", "DONE", "gds/index.json"):
        assert (rd / f).exists(), f
    for f in ("ckpt.pt", "compiled.pt", "LOCK", "ERROR"):
        assert not (rd / f).exists(), f
    assert {p.name for p in (rd / "plots").glob("*.png")} >= {"training_curve.png", "scatter.png",
                                                             "error_hist.png", "phase_maps.png", "mc_hist.png"}
    # config.yaml round-trips to the same config hash
    assert config_hash(runner.normalize_config(from_dict(runner.load_yaml(rd / "config.yaml")))) == config_hash(cfg)
    m = json.loads((rd / "metrics.json").read_text())
    assert m["status"] == "done" and m["sweep"] == "x" and m["label"] == "lbl" and m["hash"] == config_hash(cfg)
    assert m["matrix_err"] == pytest.approx(0.2 / math.sqrt(2 * 16 ** 2 / 256.0))
    assert m["free_phases_per_weight"] == pytest.approx(2.0) and m["phase_pixels"] == 2 * 16 * 16
    assert m["metric"] == "fro" and m["int4_rtn_fro"] == pytest.approx(0.1)
    assert m["bits_fro"] == pytest.approx(_eqbits(m["matrix_err"], [2, 3, 4, 5, 6, 8],
                                                  [0.1 * 2.0 ** (4 - b) for b in (2, 3, 4, 5, 6, 8)]))
    assert m["mc_draws"] == 3 and m["mc_median_fro"] is not None and m["noise_tag"] == "G2-corner"
    assert m["bench_err"] == pytest.approx(1.5 * m["matrix_err"])
    assert set(m["gates"]) == {"G1", "G2", "G4"}
    assert m["gates"]["G1"]["eligible"] is False                      # synthetic matrix
    assert m["gates"]["G4"]["pass"] is True                           # bench 1.5x <= 2x glass
    assert m["noise_active"] == {"etch_sigma": 0.05, "photons": 1000.0}
    assert m["baselines"]["rtn"]["4"]["fro"] == pytest.approx(0.1)
    ph, lv = np.load(rd / "phases.npy"), np.load(rd / "levels.npy")
    assert ph.shape == (2, 16, 16) and ph.dtype == np.float32 and lv.dtype == np.uint8 and lv.max() < 16
    # the GDS round-trips to the saved levels
    from owc.export_gds import read_plate_gds

    idx = json.loads((rd / "gds" / "index.json").read_text())
    assert len(idx["plates"]) == 2
    np.testing.assert_array_equal(read_plate_gds(rd / idx["plates"][1]["file"]), lv[1])
    C = np.load(rd / "C_opt.npy")
    assert C.dtype == np.complex64 and C.shape == (16, 16)
    prov = json.loads((rd / "provenance.json").read_text())
    assert prov["config_hash"] == config_hash(cfg) and "source_hash" in prov
    assert len(list((rd / "plates").glob("*.png"))) == 2
    assert CALLS["compile"] == 1 and CALLS["mc"] == 1 and CALLS["bench"] == 1


def test_g1_gate_on_the_real_matrix(tmp_path, reg):
    over = {"matrix": {"source": "smollm2", "name": "q_proj", "layer": 15}, "compile": {"objective": "activation"},
            "optics": {"P": 24, "K": 4}}
    cfg = runner.normalize_config(from_dict(base_cfg(**over)))
    rd = tmp_path / "runs" / "g1" / config_hash(cfg)
    assert runner.run_one(cfg, rd, sweep="g1", registry=reg, device="cpu", data_dir=tmp_path / "d",
                          echo=False)["status"] == "done"
    m = json.loads((rd / "metrics.json").read_text())
    fppw = 4 * 24 ** 2 / 576 ** 2
    assert m["g1_matrix"] is True and m["metric"] == "act" and m["m"] == 576
    assert m["act_err"] == pytest.approx(0.8 * 0.2 / math.sqrt(fppw))
    assert m["gates"]["G1"]["eligible"] is True
    assert m["gates"]["G1"]["pass"] is (m["act_err"] <= 0.08)
    assert m["gates"]["G2"]["eligible"] is False


def test_done_runs_are_skipped(tmp_path, reg):
    sw = _sweep(runs=[{"optics.K": 1}, {"optics.K": 2}])
    c1 = run([sw], tmp_path, reg)
    assert c1["done"] == 2 and CALLS["compile"] == 2
    c2 = run([sw], tmp_path, reg)
    assert c2["skipped"] == 2 and c2["done"] == 0 and CALLS["compile"] == 2
    c3 = run([sw], tmp_path, reg, force=True)                         # --force recomputes
    assert c3["done"] == 2 and CALLS["compile"] == 4


def test_error_is_captured_and_other_runs_continue(tmp_path, reg):
    BEHAVIOUR["fail_K"] = 2
    sw = _sweep(runs=[{"optics.K": 1}, {"optics.K": 2}, {"optics.K": 3}])
    c = run([sw], tmp_path, reg)
    assert c["done"] == 2 and c["error"] == 1
    runs = runner.expand(sw, log=lambda *a: None)
    bad = tmp_path / "runs" / "s" / [r for r in runs if r.cfg.optics.K == 2][0].hash
    text = (bad / "ERROR").read_text()
    assert "ValueError: fake failure for K=2" in text and "Traceback" in text
    assert not (bad / "DONE").exists() and not (bad / "LOCK").exists()
    assert runner.run_status(bad) == "error"
    # the next invocation retries it (and keeps the old traceback)
    BEHAVIOUR.clear()
    c = run([sw], tmp_path, reg)
    assert c["done"] == 1 and c["skipped"] == 2 and (bad / "ERROR.prev").exists() and (bad / "DONE").exists()


def test_cli_exit_code_and_global_registry(tmp_path, reg):
    BEHAVIOUR["fail_K"] = 2
    y = tmp_path / "s.yaml"
    y.write_text(runner.dump_yaml({"name": "cli", "base": base_cfg(), "runs": [{"optics.K": 1}, {"optics.K": 2}]}))
    with runner.REGISTRY.patched(**FAKES):
        rc = runner.main([str(y), "--runs-dir", str(tmp_path / "runs"), "--device", "cpu",
                          "--data-dir", str(tmp_path / "data")])
    assert rc == 1
    assert "compile_matrix" not in runner.REGISTRY.overrides               # patch undone


def test_resume_from_checkpoint(tmp_path, reg):
    BEHAVIOUR["crash_at"] = 3
    sw = _sweep(name="res")
    c = run([sw], tmp_path, reg)
    rd = tmp_path / "runs" / "res" / runner.expand(sw, log=lambda *a: None)[0].hash
    assert c["error"] == 1 and (rd / "ckpt.pt").exists() and "simulated crash" in (rd / "ERROR").read_text()
    c = run([sw], tmp_path, reg)                                       # second invocation resumes
    assert c["done"] == 1 and (rd / "DONE").exists()
    assert SEEN["resumed_from"] == [0, 3]
    assert SEEN["compile_run_dirs"] == [rd, rd]                        # the run dir is passed to the compiler
    assert not (rd / "ckpt.pt").exists() and (rd / "ERROR.prev").exists()
    m = json.loads((rd / "metrics.json").read_text())
    assert m["resumed"] is True
    assert "resuming" in (rd / "log.txt").read_text()


def test_failure_after_compile_reuses_the_compile(tmp_path, reg):
    BEHAVIOUR["mc_fail"] = True
    sw = _sweep(name="post", runs=[{"noise.etch_sigma": 0.02, "mc_draws": 2}])
    rd = tmp_path / "runs" / "post" / runner.expand(sw, log=lambda *a: None)[0].hash
    assert run([sw], tmp_path, reg)["error"] == 1
    assert (rd / "compiled.pt").exists() and runner.run_status(rd) == "error"
    assert json.loads((rd / "metrics.json").read_text())["status"] == "partial"
    BEHAVIOUR.clear()
    assert run([sw], tmp_path, reg)["done"] == 1
    assert CALLS["compile"] == 1 and CALLS["mc"] == 2                  # compile reused, MC redone
    assert not (rd / "compiled.pt").exists()
    assert json.loads((rd / "metrics.json").read_text())["compile_cached"] is True


def test_shared_compile_between_evaluation_variants(tmp_path, reg):
    sw = _sweep(name="shared", runs=[{"noise.etch_sigma": 0.01, "mc_draws": 2},
                                     {"noise.etch_sigma": 0.02, "mc_draws": 2}, {}])
    runs = runner.expand(sw, log=lambda *a: None)
    assert len({r.compile_key for r in runs}) == 1 and len({r.hash for r in runs}) == 3
    c = run([sw], tmp_path, reg)
    assert c["done"] == 3 and CALLS["compile"] == 1 and CALLS["mc"] == 2
    cache = list((tmp_path / "runs" / "_cache" / "compiled").glob("*.pt"))
    assert len(cache) == 1 and cache[0].name.startswith(runs[0].compile_key)
    assert "reusing" in (tmp_path / "runs" / "shared" / runs[1].hash / "log.txt").read_text()
    # identical noise-free numbers across the shared compile
    errs = {json.loads((tmp_path / "runs" / "shared" / r.hash / "metrics.json").read_text())["matrix_err"]
            for r in runs}
    assert len(errs) == 1
    # --no-compile-cache: every run compiles
    run([sw], tmp_path / "nc", reg, compile_cache=False)
    assert CALLS["compile"] == 4


def test_identical_config_in_another_sweep_is_copied(tmp_path, reg):
    run([_sweep(name="first")], tmp_path, reg)
    second = runner.load_sweep({"name": "second", "base": base_cfg(), "runs": [{"name": "same", "notes": "G2-corner"}]})
    c = run([second], tmp_path, reg)
    assert c["done"] == 1 and CALLS["compile"] == 1
    h = runner.expand(second, log=lambda *a: None)[0].hash
    m = json.loads((tmp_path / "runs" / "second" / h / "metrics.json").read_text())
    assert m["sweep"] == "second" and m["label"] == "same" and m["copied_from"].endswith(f"first/{h}")
    assert m["noise_tag"] == "G2-corner"
    assert runner.load_yaml(tmp_path / "runs" / "second" / h / "config.yaml")["name"] == "second/same"


def test_locks(tmp_path, reg):
    lock = tmp_path / "LOCK"
    assert runner.acquire_lock(lock) and not runner.acquire_lock(lock)     # held by this (live) process
    runner.release_lock(lock)
    assert not lock.exists()
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    import socket

    lock.write_text(json.dumps({"pid": dead.pid, "host": socket.gethostname()}))
    assert not runner.lock_alive(lock) and runner.acquire_lock(lock)       # stale lock is taken over
    runner.release_lock(lock)
    # a run whose LOCK is held by a live process is not touched
    sw = _sweep(name="locked")
    rd = tmp_path / "runs" / "locked" / runner.expand(sw, log=lambda *a: None)[0].hash
    rd.mkdir(parents=True)
    assert runner.acquire_lock(rd / "LOCK")
    c = run([sw], tmp_path, reg)
    assert c["locked"] == 1 and CALLS["compile"] == 0
    runner.release_lock(rd / "LOCK")


def test_only_max_runs_and_dry_run(tmp_path, reg, capsys):
    sw = _sweep(name="sel", runs=[{"optics.K": k} for k in (1, 2, 3, 4)])
    runs = runner.expand(sw, log=lambda *a: None)
    d = runner.run_sweeps([sw], tmp_path / "runs", dry_run=True, registry=reg)
    assert d["planned"] == 4 and not (tmp_path / "runs").exists() and CALLS["compile"] == 0
    assert "estimated remaining compute" in capsys.readouterr().out
    c = run([sw], tmp_path, reg, only=[runs[2].hash[:6]])
    assert c["planned"] == 1 and c["done"] == 1 and (tmp_path / "runs" / "sel" / runs[2].hash / "DONE").exists()
    c = run([sw], tmp_path, reg, max_runs=2)
    assert c["done"] == 2 and c["skipped"] == 1 and c["pending"] == 1
    c = run([sw], tmp_path, reg, max_hours=1e-9)                        # budget exhausted: start nothing
    assert c["done"] == 0 and c["pending"] == 1


def test_baseline_cache(tmp_path, reg):
    sw = _sweep(name="bl", runs=[{"optics.K": 1}, {"optics.K": 2}])
    run([sw], tmp_path, reg)
    assert CALLS["baseline_table"] == 1                                 # same matrix spec: cached
    files = list((tmp_path / "data" / "baselines").glob("*.json"))
    assert len(files) == 1
    table = runner._restore_table(json.loads(files[0].read_text())["table"])
    assert 4 in table["rtn"] and table["rtn"][4]["fro"] == pytest.approx(0.1)


def test_tiled_and_lowrank_dispatch(tmp_path, reg):
    sw = _sweep(name="disp", runs=[{"tile": 8}, {"arch": "C", "arch_params": {"rank": 4, "residual_bits": 4}},
                                    {"arch": "B", "arch_params": {"K1": 1, "K2": 1}}])
    c = run([sw], tmp_path, reg)
    assert c["done"] == 3
    assert CALLS["compile_tiled"] == 1 and CALLS["compile_lowrank"] == 1 and CALLS["compile"] == 1


# ------------------------------------------------------------------------------------------------
# configs/*.yaml
# ------------------------------------------------------------------------------------------------

def test_configs_exist():
    names = {p.stem for p in CONFIGS}
    assert {"smoke", "capacity_synth", "capacity_smollm_q", "precision", "pitch", "geometry", "tiles", "noise_g2",
            "archs", "bench_mode"} <= names


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_every_config_parses_into_runconfigs(path):
    sw = runner.load_sweep(path)
    runs = runner.expand(sw, log=lambda *a: None)
    assert runs and all(isinstance(r.cfg, RunConfig) for r in runs)
    for r in runs:
        # the resolved dict survives the plain owc.config round trip unchanged
        assert config_hash(from_dict(to_dict(r.cfg))) == r.hash
        assert runner.estimate_seconds(r.cfg) is not None
    assert len({r.hash for r in runs}) == len(runs)


def test_config_contents():
    by = {p.stem: runner.expand(runner.load_sweep(p), log=lambda *a: None) for p in CONFIGS}
    assert len({runner.load_sweep(p).name for p in CONFIGS}) == len(CONFIGS)        # sweep names unique
    smoke = by["smoke"]
    assert {r.cfg.arch for r in smoke} >= {"A", "B", "C", "D"}
    assert any(r.cfg.noise is not None and r.cfg.mc_draws == 4 for r in smoke)
    assert any(r.cfg.export_gds for r in smoke) and any(r.cfg.tile for r in smoke)
    assert sum(runner.estimate_seconds(r.cfg) for r in smoke) < 300                # < 5 min of modelled work
    corner = [r for r in by["noise_g2"] if "G2-corner" in r.cfg.notes]
    assert len(corner) == 1 and corner[0].cfg.mc_draws >= 32
    assert all(r.cfg.mc_draws >= 32 and r.cfg.noise is not None for r in by["noise_g2"])
    assert len({r.compile_key for r in by["noise_g2"]}) == 1
    synth = by["capacity_synth"]
    f = [r.cfg.optics.free_phases_per_weight(256, 256) for r in synth]
    assert min(f) <= 0.3 and max(f) >= 16 and {r.cfg.optics.K for r in synth} == {1, 2, 4, 8}
    q = by["capacity_smollm_q"]
    assert {r.cfg.compile.objective for r in q} == {"activation", "matrix"}
    assert {r.cfg.optics.P for r in q} == {192, 288, 384, 576, 768} and {r.cfg.optics.K for r in q} == {2, 4, 8}
    assert {r.cfg.optics.levels for r in by["precision"]} == {4, 8, 16, 32}
    assert {r.cfg.optics.pitch_wl for r in by["pitch"]} == {4.0, 2.0, 1.0, 0.5}
    assert {r.cfg.tile for r in by["tiles"]} == {128, 256, 576, 1024, 2048}
    assert {r.cfg.arch for r in by["archs"]} == {"A", "B", "C", "D"}
    assert all(r.cfg.bench is not None for r in by["bench_mode"])


# ------------------------------------------------------------------------------------------------
# queue
# ------------------------------------------------------------------------------------------------

def test_queue_add_status_run(tmp_path, reg, monkeypatch):
    from owc import queue

    q, runs_dir = tmp_path / "queue", tmp_path / "runs"
    src = tmp_path / "mysweep.yaml"
    src.write_text(runner.dump_yaml({"name": "qsweep", "base": base_cfg(), "runs": [{"optics.K": 1}, {"optics.K": 2}]}))
    bad = tmp_path / "broken.yaml"
    bad.write_text("name: broken\nbase: {optics: {Pee: 3}}\n")
    with pytest.raises(KeyError):
        queue.add(bad, q, log=lambda *a: None)                         # rejected at add time
    dst = queue.add(src, q, log=lambda *a: None)
    assert dst.parent == q and dst.name.endswith("_mysweep.yaml") and queue.pending(q) == [dst]
    (q / "000_manual_broken.yaml").write_text(bad.read_text())          # dropped in by hand, sorts first
    rows = queue.status(q, runs_dir, log=lambda *a: None)
    assert rows[0]["file"] == "000_manual_broken.yaml" and "error" in rows[0]
    assert rows[1]["total"] == 2 and rows[1]["done"] == 0

    calls = []
    monkeypatch.setattr(queue, "run_sweep_file", lambda path, rd, max_hours=None, data_dir=None, device=None:
                        calls.append(path) or (0 if not runner.run_sweeps([path], rd, registry=reg, device="cpu",
                                                                         data_dir=tmp_path / "data",
                                                                         echo=False)["error"] else 1))
    reports = []
    import owc.report

    monkeypatch.setattr(owc.report, "main", lambda argv: reports.append(argv) or 0)
    res = queue.run_queue(q, runs_dir, max_hours=1.0, report=True, out_dir=tmp_path / "rep")
    assert res["finished"] == [dst.name] and res["failed"] == ["000_manual_broken.yaml"]
    assert (q / "done" / dst.name).exists() and (q / "failed" / "000_manual_broken.yaml").exists()
    assert (q / "failed" / "000_manual_broken.err").exists()
    assert queue.pending(q) == [] and len(calls) == 1 and len(reports) == 1
    assert queue.sweep_progress(q / "done" / dst.name, runs_dir)["done"] == 2
    assert (runs_dir / "queue.log").exists() and not (q / ".lock").exists()


def test_queue_respects_time_budget_and_lock(tmp_path, reg, monkeypatch):
    from owc import queue

    q, runs_dir = tmp_path / "queue", tmp_path / "runs"
    q.mkdir()
    (q / "a.yaml").write_text(runner.dump_yaml({"name": "qa", "base": base_cfg()}))
    monkeypatch.setattr(queue, "run_sweep_file", lambda *a, **k: pytest.fail("must not start"))
    res = queue.run_queue(q, runs_dir, max_hours=1e-12, report=False)
    assert res["finished"] == [] and queue.pending(q) == [q / "a.yaml"]
    assert runner.acquire_lock(q / ".lock")                             # another queue process is running
    assert queue.run_queue(q, runs_dir, report=False)["locked"] is True
    runner.release_lock(q / ".lock")


# ------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------

def test_report_without_runs(tmp_path):
    from owc import report

    out = report.build_report(tmp_path / "runs", tmp_path / "rep", date="2026-10-19")
    text = out.read_text()
    assert out.name == "2026-10-19_summary.md" and "No runs found" in text
    for g in ("G1", "G2", "G3", "G4"):
        assert f"| {g} | NOT RUN |" in text
    assert "smoke" in text.split("## Proposed next sweep")[1]
    assert (tmp_path / "rep" / "2026-10-19_summary.csv").exists()


def test_report_with_runs(tmp_path, reg):
    from owc import report

    cap = runner.load_sweep({"name": "capacity_t", "base": base_cfg(),
                             "sweep": {"optics.K": [1, 2]}, "zip": {"optics.P": [8, 16, 24, 32, 40]}})
    g1 = runner.load_sweep({"name": "capacity_q", "base": base_cfg(
        matrix={"source": "smollm2", "name": "q_proj", "layer": 15}, compile={"objective": "activation"}),
        # P=768: fppw 7.1, fake act err 0.06 < INT4 0.08 (P=576 would sit exactly on the reference)
        "sweep": {"optics.K": [4]}, "zip": {"optics.P": [96, 192, 768]}})
    noise = runner.load_sweep({"name": "noise_t", "base": base_cfg(
        matrix={"source": "smollm2", "name": "q_proj", "layer": 15}, compile={"objective": "activation"},
        optics={"K": 4, "P": 576}, mc_draws=32),
        "runs": [{"noise.etch_sigma": s} for s in (0.01, 0.02, 0.05)] + [{"noise.photons": p} for p in (100.0, 1e4)]
        + [{"name": "corner", "notes": "G2-corner", "noise": {"etch_sigma": 0.01, "photons": 1e4}}]})
    BEHAVIOUR["fail_K"] = 3
    bad = runner.load_sweep({"name": "broken", "base": base_cfg(optics={"K": 3})})
    c = run([cap, g1, noise, bad], tmp_path, reg)
    assert c["error"] == 1 and c["done"] == 10 + 3 + 6
    (tmp_path / "rep").mkdir()
    (tmp_path / "rep" / "g3_layer15.json").write_text(json.dumps({"ppl_base": 10.0, "ppl_optical": 10.2,
                                                                   "ppl_int4": 10.3}))
    out = report.build_report(tmp_path / "runs", tmp_path / "rep", date="2026-10-19")
    text = out.read_text()
    assert "section failed" not in text, text
    assert "| G1 | PASS |" in text and "| G3 | PASS |" in text and "| G2 | PASS |" in text
    assert "| G4 | NOT RUN |" in text
    assert "realistic corner" in text and "etch_sigma" in text
    assert "fake failure for K=3" in text                                # errors section
    pngs = {p.name for p in (tmp_path / "rep").glob("*.png")}
    assert any(n.startswith("2026-10-19_capacity_") for n in pngs) and "2026-10-19_noise.png" in pngs
    import pandas as pd

    df = pd.read_csv(tmp_path / "rep" / "2026-10-19_summary.csv")
    assert len(df) == 20 and set(df["status"]) == {"done", "error"}
    # knee of the synthetic capacity law err = 0.2 / sqrt(fppw) vs INT4 0.1: fppw* = 4 for every K
    knees = report.capacity_knees(report._dedupe_compile(report._done(report.collect(tmp_path / "runs"))))
    syn = [k for k in knees if k["matrix_id"].startswith("synthetic") and k["metric"] == "fro"]
    assert len(syn) == 2 and all(k["kind"] == "interp" and k["value"] == pytest.approx(4.0, rel=1e-9) for k in syn)


def test_report_proposes_a_valid_sweep(tmp_path, reg):
    from owc import report

    smoke = runner.load_sweep({"name": "smoke", "base": base_cfg()})
    synth = runner.load_sweep({"name": "capacity_synth", "base": base_cfg(), "zip": {"optics.P": [8, 16]}})
    # q_proj K=4: fppw 0.11, 0.44, 1.93 -> fake act ratio 6, 3, 1.44: G1 not met, best point at the top budget
    q = runner.load_sweep({"name": "capacity_q", "base": base_cfg(
        matrix={"source": "smollm2", "name": "q_proj", "layer": 15}, compile={"objective": "activation"},
        optics={"K": 4}), "zip": {"optics.P": [96, 192, 400]}})
    assert run([smoke, synth, q], tmp_path, reg)["done"] == 6
    text = report.build_report(tmp_path / "runs", tmp_path / "rep", date="2026-10-19").read_text()
    nxt = text.split("## Proposed next sweep")[1]
    assert "| G1 | FAIL |" in text and "capacity_extend" in nxt
    assert "6 runs, ~" in nxt and "WARNING" not in nxt                 # P {512, 640, 800} x K {4, 8}
    assert "optics.P:\n  - 512\n  - 640\n  - 800" in nxt
    assert "| capacity_q | 3 | 3 | 0 | 0 | 0 | 0 | 0 |" in text      # run status incl. "not started"


def test_g3_formats(tmp_path):
    from owc import report

    rep = tmp_path / "rep"
    rep.mkdir()
    assert report.g3_status(rep)["status"] == "NOT RUN"
    # models.swap baselines output: INT4-RTN reference only
    base = {"model": "smollm2", "ppl_base": 20.0,
            "layers": {"15": {"ppl": {"rtn4_all": 20.3}, "delta": {"rtn4_all": 0.3, "rtn3_all": 1.2},
                              "g3_threshold_delta": 0.3}}}
    (rep / "g3_baselines.json").write_text(json.dumps(base))
    g = report.g3_status(rep)
    assert g["status"] == "NOT RUN" and "reference only" in g["evidence"] and "layer 15" in g["evidence"]
    # an optical full-layer swap result: compared with the reference of the same layer
    opt = {"layers": {"15": {"delta": {"optical_all": 0.25, "optical_q": 0.05}}}}
    (rep / "g3_optical.json").write_text(json.dumps(opt))
    os.utime(rep / "g3_optical.json", (2e9, 2e9))
    assert report.g3_status(rep)["status"] == "PASS"
    opt["layers"]["15"]["delta"]["optical_all"] = 0.31             # the q-only delta must not count
    (rep / "g3_optical.json").write_text(json.dumps(opt))
    assert report.g3_status(rep)["status"] == "FAIL"
    (rep / "g3_flag.json").write_text(json.dumps({"G3": True}))
    os.utime(rep / "g3_flag.json", (3e9, 3e9))
    assert report.g3_status(rep) == {"status": "PASS", "evidence": "explicit G3 flag in g3_flag.json"}


def test_knee_interpolation():
    from owc import report

    # log-log interpolation is exact for a power law: err = 0.4 x^-0.5 crosses ref 0.1 at x = 16
    pts = [(x, 0.4 * x ** -0.5) for x in (1, 4, 9, 25, 36)]
    k = report.knee(pts, 0.1)
    assert k["kind"] == "interp" and k["value"] == pytest.approx(16.0, rel=1e-12)
    assert report.knee([(2, 0.05), (4, 0.01)], 0.1)["kind"] == "upper"
    k = report.knee([(1, 0.5), (2, 0.3)], 0.1)
    assert k["kind"] == "none" and k["best_ratio"] == pytest.approx(3.0)


def test_noise_tolerance_directions():
    import pandas as pd
    from owc import report

    rows = [{"noise_active": {"etch_sigma": s}, "mc_ratio": r, "matrix_id": "m", "run_dir": "x"}
            for s, r in ((0.01, 1.1), (0.05, 1.4), (0.1, 1.7), (0.2, 3.0))]
    rows += [{"noise_active": {"photons": p}, "mc_ratio": r, "matrix_id": "m", "run_dir": "x"}
             for p, r in ((1e4, 1.05), (1e3, 1.3), (1e2, 2.5))]
    rows += [{"noise_active": {"photons": 1e3, "read_noise": rn}, "mc_ratio": r, "matrix_id": "m", "run_dir": "x"}
             for rn, r in ((0.5, 1.35), (2.0, 1.6))]
    tol = report.noise_tolerances(pd.DataFrame(rows))
    by = {v["source"] + ("*" if "read" in k else ""): v for k, v in tol.items()}
    assert by["etch_sigma"]["tolerance"] == 0.05 and by["etch_sigma"]["first_fail"] == 0.1
    assert by["photons"]["tolerance"] == 1e3 and by["photons"]["direction"] == ">="
    assert by["read_noise*"]["tolerance"] == 0.5
