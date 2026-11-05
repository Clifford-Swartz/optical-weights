"""End-to-end integration tests: the real modules wired together (no fakes).

* a tiny sweep through ``owc.runner`` with every architecture (A, B, C, D), tiling (A and C), the pair encoding,
  a noise Monte Carlo, GDS export, a bench (G4) evaluation and a grid-refined run with an explicit transfer
  check: DESIGN section 5 artefacts, sane metrics, gates, reproducibility of the metrics from the artefacts;
* ``owc.transfer`` (rebuild from ``system.pt``) and the physics it guards (oversample-2 aliasing, refinement);
* ``owc.g3``: OpticalLinear layers from run directories and from in-memory results, exact against the systems,
  swapped into a tiny random Llama with and without noise; the report's G3 logic;
* ``owc.report`` on the sweep; the cost / memory model and every config.

Everything runs on the CPU with one intra-op thread (tiny FFTs are launch-bound; multi-threading only adds
contention on a loaded machine), complex64 and tiny problems (P <= 32), so each test takes seconds; the shared
sweep fixture takes ~30 s once.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from owc import g3, report, runner, transfer
from owc.config import CompileConfig, NoiseConfig, OpticsConfig, RunConfig, config_hash, from_dict
from owc.utils import REPO_ROOT

CONFIGS = sorted((REPO_ROOT / "configs").glob("*.yaml"))


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


# ------------------------------------------------------------------------------------------------
# one tiny sweep through the real runner
# ------------------------------------------------------------------------------------------------

BASE = {
    "matrix": {"source": "synthetic", "kind": "gaussian", "m": 16, "n": 16, "seed": 0},
    "optics": {"P": 16, "K": 2, "oversample": 2, "pad_factor": 2, "levels": 16, "pitch_wl": 4.0, "d_rel": 1.0},
    "compile": {"objective": "matrix", "steps": 30, "batch": 8, "warmup_steps": 3, "eval_every": 15,
                "eval_samples": 128, "checkpoint_every": 15, "prune": False, "seed": 0},
}
RUNS = [
    {"name": "A_noise_gds", "arch": "A", "export_gds": True, "mc_draws": 3,
     "noise": {"etch_sigma": 0.05, "shift_px": 0.25, "photons": 1000.0, "adc_bits": 8}},
    {"name": "A_refine", "arch": "A", "compile.refine_oversample": 4, "compile.refine_steps": 10,
     "check_oversample": 8},
    {"name": "A_pair", "arch": "A", "optics.encoding": "pair"},
    {"name": "B", "arch": "B", "arch_params": {"K1": 1, "K2": 1}},
    {"name": "C", "arch": "C", "arch_params": {"rank": 4, "residual_bits": 4, "inner_arch": "A"}},
    {"name": "D", "arch": "D"},
    {"name": "A_tiled", "arch": "A", "tile": 8},
    {"name": "C_tiled", "arch": "C", "tile": 8, "arch_params": {"rank": 2, "residual_bits": 4, "inner_arch": "A"}},
    {"name": "A_bench", "arch": "A", "bench": {}},
]
DESIGN_FILES = ("config.yaml", "provenance.json", "metrics.json", "history.parquet", "phases.npy", "levels.npy",
                "scale.json", "layout.json", "DONE", "log.txt", "C_opt.npy", "system.pt")


@pytest.fixture(scope="module")
def sweep(tmp_path_factory):
    root = tmp_path_factory.mktemp("integration")
    sw = runner.load_sweep({"name": "integ", "base": BASE, "runs": RUNS})
    counts = runner.run_sweeps([sw], root / "runs", device="cpu", data_dir=root / "data", echo=False)
    plan = runner.expand(sw, log=lambda *a: None)
    dirs = {r.label: root / "runs" / "integ" / r.hash for r in plan}
    return {"root": root, "counts": counts, "dirs": dirs, "plan": {r.label: r for r in plan}}


def _metrics(d: Path) -> dict:
    return json.loads((d / "metrics.json").read_text())


def test_every_run_done_with_design_artefacts(sweep):
    c = sweep["counts"]
    assert c["error"] == 0 and c["done"] == len(RUNS), c
    for label, d in sweep["dirs"].items():
        for f in DESIGN_FILES:
            assert (d / f).exists(), (label, f)
        for f in ("ckpt.pt", "compiled.pt", "LOCK", "ERROR", "refine"):
            assert not (d / f).exists(), (label, f)              # lifecycle files removed on DONE
        assert list((d / "plots").glob("*.png")), label
        assert list((d / "plates").glob("*.png")), label
        # config.yaml is the resolved config of this directory (DESIGN section 5: dir name = config hash)
        cfg = from_dict(runner.load_yaml(d / "config.yaml"))
        assert config_hash(runner.normalize_config(cfg)) == d.name
        m = _metrics(d)
        assert m["status"] == "done" and m["hash"] == d.name
        # relative errors of a tiny 30-step compile: well below 1 (the optics learned something), finite. Arch C
        # reports its hybrid act_err only with activations (owc.archs.lowrank); the others on Gaussian probes
        assert 0.0 < m["matrix_err"] < 1.0, (label, m["matrix_err"])
        if label in ("C", "C_tiled") and m["act_err"] is None:
            assert m["arch"] == "C"
        else:
            assert 0.0 < m["act_err"] < 1.05, (label, m["act_err"])
        assert m["int4_rtn_fro"] > 0 and m["bits"] is not None and math.isfinite(m["bits"])
        # passivity: 0 < eta_signal <= eta <= eta_plane <= 1 (DESIGN section 1, efficiencies)
        assert 0.0 < m["eta_signal"] <= m["eta"] * (1 + 1e-9) <= m["eta_plane"] * (1 + 1e-6) <= 1.0 + 1e-6, label
        assert set(m["gates"]) == {"G1", "G2", "G4"}
        assert m["gates"]["G1"]["eligible"] is False                    # synthetic matrix: never G1 evidence
        hist = __import__("pandas").read_parquet(d / "history.parquet")
        assert "step" in hist.columns and len(hist) >= 2
    tiled = [sweep["dirs"]["A_tiled"], sweep["dirs"]["C_tiled"]]
    for d in tiled:
        z = np.load(d / "C_tiles.npz")
        assert {f"t{i}" for i in range(4)} | {f"s{i}" for i in range(4)} <= set(z.files)


def test_free_phases_per_weight_counts_plates(sweep):
    P2, m, n = 16 ** 2, 16, 16
    exp = {"A_noise_gds": 2 * P2, "B": 2 * P2, "D": 2 * P2, "C": 2 * P2, "A_tiled": 4 * 2 * P2,
           "C_tiled": 4 * 2 * P2}
    for label, phase_pixels in exp.items():
        m_ = _metrics(sweep["dirs"][label])
        assert m_["phase_pixels"] == phase_pixels, label
        assert m_["free_phases_per_weight"] == pytest.approx(phase_pixels / (m * n))


def test_system_pt_rebuild_reproduces_c_opt_and_metrics(sweep):
    from owc.compile import _S_EVAL, evaluate, stream_seed

    for label, d in sweep["dirs"].items():
        h = transfer.load_run(d, device="cpu")
        C = h.system.effective_matrix(complex=True).to(torch.complex128)
        C0 = torch.from_numpy(np.load(d / "C_opt.npy")).to(torch.complex128)
        # the rebuilt device is the compiled one: identical arithmetic, so equal to float32 rounding of C_opt.npy
        assert float((C - C0).abs().max()) <= 1e-6 * float(C0.abs().max()), label
        if label in ("C", "C_tiled"):          # hybrid metrics refit only the optical gain (owc.archs.lowrank)
            continue
        m = h.metrics
        ev = evaluate(h.system, h.bundle.W, None, gain=h.cfg.compile.gain, n_probe=h.cfg.compile.eval_samples,
                      probe_seed=stream_seed(h.cfg.compile.seed, _S_EVAL), cont=False)
        # same plates, same probes, same least-squares gain: the metrics.json numbers are reproduced
        assert ev["matrix_err"] == pytest.approx(m["matrix_err"], rel=1e-5), label
        assert ev["act_err"] == pytest.approx(m["act_err"], rel=1e-5), label


def test_refinement_and_transfer_check_fields(sweep):
    m = _metrics(sweep["dirs"]["A_refine"])
    assert m["oversample_final"] == 4 and m["check_oversample"] == 8
    assert m["matrix_err_stage1"] is not None and m["matrix_err_transfer"] is not None
    assert m["matrix_err_fine"] is not None and m["err_fine"] == m["matrix_err_fine"]
    g1 = m["gates"]["G1"]
    assert g1["converged_grid"] is True and g1["err_fine"] == m["err_fine"] and "fine_pass" in g1
    h = __import__("pandas").read_parquet(sweep["dirs"]["A_refine"] / "history.parquet")
    assert set(h["stage"]) == {"main", "refine"} and set(h["oversample"]) == {2, 4}
    assert int(h["step"].max()) == 30 + 10
    # automatic check on an unrefined oversample-2 run: the plates on the oversample-4 grid
    m2 = _metrics(sweep["dirs"]["A_noise_gds"])
    assert m2["oversample_final"] == 2 and m2["check_oversample"] == 4 and m2["matrix_err_fine"] is not None
    assert m2["gates"]["G1"]["converged_grid"] is True


def test_grid_dependent_arch_d_is_never_regridded(sweep):
    """Arch D's lenses are DFTs of the grid (f = n dx^2 / lambda): another oversample is another device."""
    from owc.compile import compile_matrix

    m = _metrics(sweep["dirs"]["D"])
    assert m["oversample_final"] == 2 and m.get("matrix_err_fine") is None and "check_oversample" not in m
    assert m["gates"]["G1"]["converged_grid"] is False
    h = transfer.load_run(sweep["dirs"]["D"], device="cpu")
    with pytest.raises(ValueError, match="depend on the field grid"):
        transfer.regrid(h.system, h.cfg, h.M, h.N, 4)
    cfg = dataclasses.replace(h.cfg, compile=dataclasses.replace(h.cfg.compile, refine_oversample=4, refine_steps=5))
    assert transfer.final_oversample(cfg) == 2 and transfer.resolve_check_oversample(cfg) == 0
    logs = []
    r = compile_matrix(h.bundle.W, h.cfg.optics, dataclasses.replace(cfg.compile, steps=4), arch="D", device="cpu",
                       log=logs.append)
    assert "refine" not in r.metrics and any("refinement skipped" in str(s) for s in logs)


def test_noise_monte_carlo_and_g2_flags(sweep):
    d = sweep["dirs"]["A_noise_gds"]
    m = _metrics(d)
    mc = __import__("pandas").read_parquet(d / "mc.parquet")
    assert len(mc) == 3 and {"matrix_err", "static_fro", "seed"} <= set(mc.columns)
    # etch 0.05 rad + 0.25 px shifts + 1000 photons + 8-bit ADC on a 30-step design: every device is worse
    # than the noise-free plates (static_fro is the exact Frobenius error of the drawn device)
    assert (mc["static_fro"] > m["matrix_err"]).all()
    assert m["mc_median_fro"] == pytest.approx(float(np.median(mc["matrix_err"])), rel=1e-12)
    g2 = m["gates"]["G2"]
    assert g2["eligible"] is False and g2["factor"] == 1.5 and g2["median"] == m["mc_median_fro"]


def test_gds_export_round_trip(sweep):
    from owc.export_gds import read_plate_gds

    d = sweep["dirs"]["A_noise_gds"]
    levels = np.load(d / "levels.npy")
    idx = json.loads((d / "gds" / "index.json").read_text())
    assert len(idx["plates"]) == levels.shape[0] == 2
    for k, p in enumerate(idx["plates"]):
        back = read_plate_gds(d / p["file"])
        lv = back["levels"] if isinstance(back, dict) else back
        assert np.array_equal(np.asarray(lv), levels[k]), k


def test_bench_g4_evaluated(sweep):
    m = _metrics(sweep["dirs"]["A_bench"])
    assert m["bench_err"] is not None and m["bench_err"] > 0
    g4 = m["gates"]["G4"]
    assert g4["eligible"] is True and isinstance(g4["pass"], bool) and g4["glass_err"] == m["err"]


def test_report_from_the_sweep(sweep, tmp_path):
    out = report.build_report(sweep["root"] / "runs", tmp_path, date="2099-01-01")
    md = Path(out).read_text()
    assert "## Gates" in md and "integ" in md and "| G1 | NOT RUN |" in md
    assert (tmp_path / "2099-01-01_summary.csv").exists()


# ------------------------------------------------------------------------------------------------
# G3: optical layers from run directories, exact against the compiled systems
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("label", ["A_noise_gds", "A_pair", "B", "C", "D", "A_tiled", "C_tiled", "A_refine"])
def test_optical_linear_from_run_dir_equals_system(sweep, label):
    d = sweep["dirs"][label]
    part = g3.part_from_run("q_proj", d)
    lin = g3.optical_linear(part)
    h = transfer.load_run(d, device="cpu")
    scale = json.loads((d / "scale.json").read_text())["scale"]
    s = torch.as_tensor(scale, dtype=torch.float64)
    x = torch.randn(64, 16, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        y_sys = h.system(h.system.lift(x)).to(torch.float64) * s
        y_lin = lin(x).to(torch.float64)
    # OpticalLinear computes sum_t s_t Re(C_t lift(x_t)) (+ x R^T) in float32 from the saved complex64 C_t; the
    # system computes the same through the optics: equal up to float32 rounding of two different summations
    tol = 1e-4 * float(y_sys.abs().max())
    assert float((y_lin - y_sys).abs().max()) <= tol, label
    if label.startswith("C"):
        assert part.residual is not None and float(part.residual.abs().max()) > 0


def test_find_layer_runs_prefers_converged_error(tmp_path):
    def fake(sweep_name, h, name, err, err_fine=None, layer=15, block=False):
        d = tmp_path / sweep_name / h
        d.mkdir(parents=True)
        (d / "DONE").write_text("{}")
        mid = f"smollm2/L{layer}/{name}" + ("/block0_0_8_8" if block else "")
        (d / "metrics.json").write_text(json.dumps({"matrix_source": "smollm2", "matrix_layer": layer,
                                                    "matrix_name": name, "matrix_id": mid, "err": err,
                                                    "err_fine": err_fine}))
        return d

    a = fake("s1", "aaa", "q_proj", 0.03, err_fine=0.08)           # optimistic grid, worse on the fine grid
    b = fake("s1", "bbb", "q_proj", 0.05, err_fine=0.05)
    fake("s1", "ccc", "q_proj", 0.01, block=True)                  # a block: never a full-layer candidate
    fake("s2", "ddd", "k_proj", 0.2)
    fake("s2", "eee", "k_proj", 0.1, layer=0)                      # other layer
    got = g3.find_layer_runs(tmp_path, "smollm2", 15)
    assert got["q_proj"] == b and got["k_proj"].name == "ddd" and a not in got.values()
    assert g3.find_layer_runs(tmp_path, "smollm2", 15, sweeps=["s2"]) == {"k_proj": tmp_path / "s2" / "ddd"}


# ------------------------------------------------------------------------------------------------
# G3: swap into a tiny random Llama
# ------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=101, hidden_size=48, intermediate_size=80, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    model = LlamaForCausalLM(cfg).eval()
    model.requires_grad_(False)
    ids = torch.randint(0, 101, (6 * 32,), generator=torch.Generator().manual_seed(1))
    return model, ids


def _tiny_parts(model, ids, layer=1):
    """In-memory compiles of the seven linears of ``layer`` (tiny optics), one tiled and one arch C."""
    from models import extract as ex
    from owc.archs.lowrank import compile_lowrank
    from owc.compile import compile_matrix
    from owc.tiling import compile_tiled

    acts = ex.capture_from_ids(model, ids, [(layer, k) for k in ex.ACT_KEYS], n=96, seq_len=32, seed=0,
                               batch_size=6)
    optics = OpticsConfig(P=20, K=2, oversample=2, pad_factor=2, levels=16, pitch_wl=4.0, d_rel=1.0)
    cc = CompileConfig(objective="activation", steps=6, batch=8, warmup_steps=1, eval_every=0, eval_samples=48,
                       prune=False, seed=0)
    parts = {}
    for nm in g3.PROJECTIONS:
        W = ex.get_linear_weight(model, layer, nm).detach().float()
        X = acts[(layer, ex.INPUT_KEY[nm])]
        kw = dict(X_train=X[:64], X_eval=X[64:], device="cpu", log=None)
        if nm == "gate_proj":
            res = compile_tiled(W, (40, 48), optics, cc, **kw)       # two row tiles of 40 x 48
        elif nm == "down_proj":
            res = compile_lowrank(W, optics, cc, rank=8, residual_bits=4, **kw)
        else:
            res = compile_matrix(W, optics, cc, **kw)
        parts[nm] = g3.part_from_result(nm, res, X_cal=X[:64])
    return parts


def test_g3_exact_optics_reproduce_the_model(tiny):
    """With perfect optics (C = target lift, gain 1) the swapped layer is the original one."""
    from models import extract as ex
    from owc.compile import CompileResult

    model, ids = tiny
    parts = {}
    for i, nm in enumerate(g3.PROJECTIONS):
        W = ex.get_linear_weight(model, 1, nm).detach().float()
        enc = "pair" if i % 2 else "signed"
        C = (W if enc == "signed" else torch.cat([W, -W], 1)).to(torch.complex64)
        res = CompileResult(system=None, W=W, W_target=C.real, scale=1.0, metrics={}, history=[], pruned=False,
                            W_opt=C.real, C_opt=C)
        parts[nm] = g3.part_from_result(nm, res, encoding=enc)
    r = g3.evaluate_g3(parts, 1, model=model, ids=ids, model_name="tiny", seq_len=32, threshold=0.1, log=None)
    e = r["layers"]["1"]
    assert e["complete"] is True and r["ppl_base"] > 1
    # float32 GEMMs in a different order: |dPPL| / PPL ~ 1e-6, far below any threshold
    assert abs(e["delta"]["optical_all"]) <= 1e-4 * r["ppl_base"] and e["pass"] is True


def test_g3_swap_tiny_llama_with_and_without_noise(tiny, tmp_path):
    model, ids = tiny
    parts = _tiny_parts(model, ids)
    assert parts["down_proj"].residual is not None and len(parts["gate_proj"].tiles) == 2
    out = tmp_path / "g3_tiny.json"
    noise = NoiseConfig(etch_sigma=0.05, shift_px=0.1, enc_bits=8, photons=1000.0, read_noise=0.5, adc_bits=8,
                        ref_phase_jitter=0.02)
    r = g3.evaluate_g3(parts, 1, model=model, ids=ids, model_name="tiny", seq_len=32, threshold=0.05, noise=noise,
                       draws=2, out=out, log=None)
    e = r["layers"]["1"]
    assert e["complete"] is True and len(e["noise_draws"]) == 2
    for key in ("optical_all", "optical_all_noisy"):
        assert math.isfinite(e["delta"][key]) and math.isfinite(e["ppl"][key])
    assert e["g3_delta"] == e["delta"]["optical_all_noisy"] and e["pass"] == (e["g3_delta"] <= 0.05)
    # two device draws differ (independent static draws and detector noise)
    assert e["noise_draws"][0]["ppl"] != e["noise_draws"][1]["ppl"]
    # every tile got calibrated detector noise (photon scale) and a recalibrated gain
    for nm, info in e["noise_draws"][0]["tiles"].items():
        assert all(t["photon_scale"] is not None and t["photon_scale"] > 0 for t in info["tiles"]), nm
    saved = json.loads(out.read_text())
    assert saved["layers"]["1"]["g3_delta"] == e["g3_delta"] and saved["smoke"] is False
    # deterministic: the same seed reproduces the noisy evaluation
    r2 = g3.evaluate_g3(parts, 1, model=model, ids=ids, model_name="tiny", seq_len=32, threshold=0.05, noise=noise,
                        draws=1, log=None)
    assert r2["layers"]["1"]["noise_draws"][0]["ppl"] == e["noise_draws"][0]["ppl"]


def test_report_g3_logic(tmp_path):
    rep = tmp_path / "rep"
    rep.mkdir()
    (rep / "g3_baselines.json").write_text(json.dumps(
        {"layers": {"15": {"delta": {"rtn4_all": 0.1}, "g3_threshold_delta": 0.1}}}))
    smoke = {"kind": "g3_optical", "smoke": True, "layers": {"15": {"delta": {"optical_all": 0.01},
                                                                    "g3_delta": 0.01, "complete": True}}}
    (rep / "g3_smoke.json").write_text(json.dumps(smoke))
    assert report.g3_status(rep)["status"] == "NOT RUN"            # plumbing runs are never evidence
    partial = {"kind": "g3_optical", "layers": {"15": {"delta": {"optical_partial": 0.01}, "complete": False}}}
    (rep / "g3_partial.json").write_text(json.dumps(partial))
    assert report.g3_status(rep)["status"] == "NOT RUN"            # not every linear optical
    full = {"kind": "g3_optical", "layers": {"15": {"delta": {"optical_all": 0.05, "optical_all_noisy": 0.15},
                                                     "g3_delta": 0.15, "complete": True}}}
    (rep / "g3_full.json").write_text(json.dumps(full))
    st = report.g3_status(rep)
    assert st["status"] == "FAIL" and "0.15" in st["evidence"]      # the noisy delta is the gate value
    full["layers"]["15"]["g3_delta"] = 0.08
    (rep / "g3_full.json").write_text(json.dumps(full))
    assert report.g3_status(rep)["status"] == "PASS"


# ------------------------------------------------------------------------------------------------
# physics guarded by the grid refinement and the transfer check
# ------------------------------------------------------------------------------------------------

def test_oversample2_aliasing_and_refinement(tmp_path):
    """Plates trained on the oversample-2 grid lose accuracy on a converged grid; refinement recovers it.

    Measured with this exact setup (CPU, seeded): os2 0.0444 -> os8 0.0775 (1.74x); after 75 refinement steps on
    oversample 4: 0.0338 there and 0.0364 on oversample 8 (1.08x); the unrefined plates on oversample 4 (stage 2's
    step-0 transfer evaluation) 0.0686. Asserted with margins: > 1.3x, < 1.15x, and both orderings.
    """
    from owc.compile import compile_matrix
    from owc.metrics import matrix_rel_error

    W = torch.randn(16, 16, generator=torch.Generator().manual_seed(0)) / 4.0
    o = OpticsConfig(P=32, K=3, oversample=2, pad_factor=2, levels=16, pitch_wl=4.0, d_rel=1.0)
    cc = CompileConfig(objective="matrix", steps=300, batch=16, lr=0.05, warmup_steps=10, eval_every=0,
                       eval_samples=256, prune=False, seed=0)
    r1 = compile_matrix(W, o, cc, device="cpu", run_dir=tmp_path, log=None)
    cfg = RunConfig(optics=o, compile=cc)

    def err(system, k, c):
        C = transfer.regrid(system, c, 16, 16, k).effective_matrix(complex=True)
        return matrix_rel_error(C.real.double(), W.double())[0]

    e2, e8 = r1.metrics["matrix_err"], err(r1.system, 8, cfg)
    assert e8 > 1.3 * e2
    cc2 = dataclasses.replace(cc, refine_oversample=4, refine_steps=75, refine_batch=16)
    logs = []
    r2 = compile_matrix(W, o, cc2, device="cpu", run_dir=tmp_path, log=logs.append)
    assert any("holds the finished compile" in str(s) for s in logs)       # stage 1 reused from its checkpoint
    e4r = r2.metrics["matrix_err"]
    e8r = err(r2.system, 8, RunConfig(optics=dataclasses.replace(o, oversample=4), compile=cc2))
    assert r2.metrics["oversample_final"] == 4 and r2.metrics["stage1"]["matrix_err"] == pytest.approx(e2)
    assert r2.metrics["refine"]["transfer_matrix_err"] > e2                # the unrefined plates, finer grid
    assert e8r < 1.15 * e4r and e8r < e8
    # a repeated call returns the finished stages from their checkpoints, bitwise
    r3 = compile_matrix(W, o, cc2, device="cpu", run_dir=tmp_path, log=None)
    assert torch.equal(r3.C_opt, r2.C_opt) and r3.metrics["matrix_err"] == e4r


def test_tiled_arch_c_compiles_lowrank_per_tile():
    from owc.archs.lowrank import LowRankResidualSystem
    from owc.tiling import compile_tiled

    W = torch.randn(16, 16, generator=torch.Generator().manual_seed(2)) / 4.0
    o = OpticsConfig(P=16, K=2, oversample=2, pad_factor=2, levels=16, pitch_wl=4.0, d_rel=1.0)
    cc = CompileConfig(objective="matrix", steps=10, batch=8, warmup_steps=1, eval_every=0, eval_samples=64,
                       prune=False, seed=0)
    res = compile_tiled(W, 8, o, cc, arch="C", arch_params={"rank": 2, "residual_bits": 4, "inner_arch": "A"},
                        device="cpu", log=None)
    assert len(res.tiles) == 4
    for t in res.tiles:
        assert isinstance(t.result.system, LowRankResidualSystem)
        assert float(t.result.system.residual.abs().max()) > 0 and "lowrank_energy" in t.result.metrics
    # the assembled matrix is sum_t s_t C_t placed at the tiles (owc.tiling), here re-derived from the tiles
    C = torch.zeros(16, 16, dtype=torch.complex128)
    for t in res.tiles:
        C[t.r0:t.r0 + t.m, t.c0:t.c0 + t.n] += float(t.result.scale) * t.result.C_opt.to(torch.complex128)
    assert torch.allclose(res.C_opt.to(torch.complex128), C, rtol=1e-5, atol=1e-7)


# ------------------------------------------------------------------------------------------------
# cost / memory model and the configs
# ------------------------------------------------------------------------------------------------

def test_noise_g2_corner_is_the_g2_corner_preset():
    """configs/noise_g2.yaml's G2 evidence run and owc.noise.PRESETS["g2_corner"] must stay identical."""
    from owc.noise import PRESETS

    runs = runner.expand(runner.load_sweep(REPO_ROOT / "configs" / "noise_g2.yaml"), log=lambda *a: None)
    corner = [r for r in runs if "G2-corner" in r.cfg.notes]
    assert len(corner) == 1 and corner[0].cfg.noise == PRESETS["g2_corner"] and corner[0].cfg.mc_draws >= 32


def test_g1_design_point_is_shared_across_sweeps():
    """The G1 design point resolves to one config hash in every sweep that uses it (compiled once)."""
    by = {p.stem: runner.expand(runner.load_sweep(p), log=lambda *a: None) for p in CONFIGS}

    def g1(r):
        c = r.cfg
        return (c.matrix.source == "smollm2" and c.matrix.name == "q_proj" and not c.matrix.block
                and c.arch == "A" and c.optics.K == 4 and c.optics.P == 576 and c.optics.pitch_wl == 4.0
                and c.optics.levels == 16 and c.compile.objective == "activation" and c.noise is None
                and c.bench is None and not c.tile and c.optics.encoding == "signed")
    hashes = {name: {r.hash for r in runs if g1(r)} for name, runs in by.items()}
    used = {name: hs for name, hs in hashes.items() if hs}
    assert {"capacity_smollm_q", "precision", "pitch", "archs", "g3_layer"} <= set(used)
    assert len(set().union(*used.values())) == 1, used
    ck = {r.compile_key for r in by["noise_g2"]}
    g1_key = next(r.compile_key for r in by["capacity_smollm_q"] if g1(r))
    assert ck == {g1_key}                                   # every noise run reuses the G1 compile

def test_cost_model_reproduces_measured_steps():
    # measured forward+backward+Adam steps, arch A (integration step, idle RX 7900 XTX): (P, os, K, B, seconds)
    for P, os_, K, B, sec in ((576, 2, 4, 32, 0.277), (576, 4, 4, 16, 1.977), (768, 2, 8, 32, 1.429),
                              (1024, 2, 4, 32, 1.544), (192, 2, 4, 32, 0.028)):
        n = P * os_ * 2
        model = 2.0 * (K + 1) * B * runner.prop_seconds(n)
        assert model == pytest.approx(sec, rel=0.08), (P, os_, K, B)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_configs_fit_the_card_and_skip_grad_checkpointing(path):
    runs = runner.expand(runner.load_sweep(path), log=lambda *a: None)
    for r in runs:
        # grad_checkpoint saves no memory in owc (each plate keeps only its crop) and costs +39 % time
        assert not r.cfg.compile.grad_checkpoint, (path.name, r.label)
        assert runner.estimate_memory_gb(r.cfg) < 16.0, (path.name, r.label)  # 24 GB card, headroom for others
        assert runner.estimate_seconds(r.cfg) is not None or r.cfg.matrix.source in ("mimo", "file")
