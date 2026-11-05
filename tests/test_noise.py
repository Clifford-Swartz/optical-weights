"""Noise models, device draws and Monte Carlo (owc/noise.py; plan section 7, DESIGN.md section 4).

Systems are tiny complex128 OpticalSystems (P = 10-12, K = 2, os = 2, n = 40-48), so every Monte Carlo draw
costs milliseconds. "Noise-free" comparisons use ``W = s * Re(C_0)`` (the system's own matrix), which makes the
noise-free error zero and isolates the perturbation. Multi-stack behaviour is checked with a local two-stack
stand-in that follows the OpticalSystem protocol (archs are built by another module).
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import torch
from scipy import integrate, special
from torch import nn

from owc import noise as nz
from owc.config import NoiseConfig, OpticsConfig
from owc.detect import Detector
from owc.encode import Encoder
from owc.metrics import matrix_rel_error
from owc.noise import (DetectorNoise, RoundedEdges, apply_dac, dac_levels, derive_seed, monte_carlo,
                       quantize_midrise, sample_draw, severity_sweep)
from owc.system import DeviceDraw, OpticalSystem, PlateStack

F64, C128 = torch.float64, torch.complex128
STATIC_KEYS = ("phase_noise", "level_offsets", "shifts", "rotations", "gap_scale", "enc_gain")


def _cfg(**kw) -> OpticsConfig:
    base = dict(P=12, K=2, oversample=2, pad_factor=2, levels=8, dtype="complex128", d_rel=0.5, pitch_wl=4.0)
    base.update(kw)
    return OpticsConfig(**base)


def _system(device="cpu", N=6, M=6, seed=0, **kw) -> OpticalSystem:
    return OpticalSystem(_cfg(**kw), N, M, device=device, generator=torch.Generator().manual_seed(seed))


def _self_target(sysm: OpticalSystem, s: float = 2.5) -> torch.Tensor:
    """W = s Re(C_0) (signed encoding): the system reproduces W exactly with gain 1/s."""
    return s * sysm.effective_matrix().to(F64).cpu()


def _x(B: int, N: int, seed: int = 1) -> torch.Tensor:
    """Anisotropic Gaussian 'activations' (channel scales 0.3-3)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, N, generator=g, dtype=F64) * torch.logspace(-0.5, 0.5, N, dtype=F64)


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


class TwoStackSystem(nn.Module):
    """Stand-in multi-stack architecture: encoder -> stack a (K=1) -> stack b (K=2) -> detector.

    Follows the OpticalSystem protocol: stack i uses ``draw.for_stack(i)``; ``enc_gain`` and ``ref_offset`` come
    from the top-level draw.
    """

    def __init__(self, cfg: OpticsConfig, N: int, M: int, device=None):
        super().__init__()
        self.cfg, self.N, self.M = cfg, N, M
        self.encoder = Encoder(cfg, N, device)
        d = 0.5 * cfg.d_unit
        self.a = PlateStack(cfg, K=1, gaps=[d, 0.5 * d], device=device, generator=_gen(11))
        self.b = PlateStack(cfg, K=2, gaps=[0.5 * d, d, d], device=device, generator=_gen(12))
        self.detector = Detector(cfg, M, device)
        self.N_lift = self.encoder.N_lift

    def plate_stacks(self):
        return [self.a, self.b]

    def lift(self, x):
        return self.encoder.lift(x)

    def target_lift(self, W):
        return self.encoder.target_lift(W)

    def forward(self, z, draw=None, return_complex=False):
        u = self.encoder(z, None if draw is None else draw.enc_gain)
        u = self.a(u, None if draw is None else draw.for_stack(0))
        u = self.b(u, None if draw is None else draw.for_stack(1))
        return self.detector(u, ref_offset=0.0 if draw is None else draw.ref_offset, return_complex=return_complex)

    @torch.no_grad()
    def effective_matrix(self, draw=None, complex=False, chunk=64):
        eye = torch.eye(self.N_lift, dtype=self.a.rdtype, device=self.a.phases.device)
        C = self.forward(eye, draw, return_complex=True).transpose(0, 1)
        return C if complex else C.real


class TwoStackNoProtocol(TwoStackSystem):
    """Same system without ``plate_stacks()``: stacks must be discovered as submodules."""

    plate_stacks = None


# ================================================================================================
# seeds and static draws
# ================================================================================================

def test_derive_seed_and_base_seed():
    assert derive_seed(1, "static", 3) == derive_seed(1, "static", 3)
    seeds = {derive_seed(7, "static", d) for d in range(1000)} | {derive_seed(7, "dynamic", d) for d in range(1000)}
    assert len(seeds) == 2000 and all(0 <= s < 2 ** 63 for s in seeds)
    assert derive_seed(1, 2) != derive_seed(2, 1)
    g1, g2 = _gen(5), _gen(5)
    nz.base_seed(g1)
    torch.randint(0, 2 ** 62, (1,), generator=g2)
    assert torch.equal(g1.get_state(), g2.get_state())          # exactly one value consumed


def test_ideal_draw_reproduces_noise_free_system():
    sysm = _system()
    d = sample_draw(NoiseConfig(), sysm, _gen())
    assert all(getattr(d, k) is None for k in STATIC_KEYS + ("wavelength", "plate_fn", "stack_draws"))
    assert d.edge_sigma_px == 0.0 and d.ref_offset == 0.0
    assert torch.equal(sysm.effective_matrix(d, complex=True), sysm.effective_matrix(None, complex=True))


@pytest.mark.parametrize("edge_model", ["cell", "blur"])
def test_sample_draw_fields(device, edge_model):
    for dtype in ("complex64", "complex128"):
        sysm = _system(device, dtype=dtype)
        noise = nz.preset("glass_static", edge_model=edge_model)
        d = sample_draw(noise, sysm, _gen(3))
        K, P, L = 2, 12, 8
        assert d.stack_draws is None                              # one stack -> flat draw
        assert d.phase_noise.shape == (K, P, P)
        assert d.phase_noise.device == sysm.stack.phases.device and d.phase_noise.dtype == sysm.stack.phases.dtype
        for name, shape in (("level_offsets", (L,)), ("shifts", (K, 2)), ("rotations", (K,)), ("gap_scale", (K + 1,))):
            t = getattr(d, name)
            assert t.shape == shape and t.device.type == "cpu" and t.dtype == F64, name
        assert d.enc_gain.shape == (sysm.N_lift,) and d.enc_gain.dtype == C128
        assert abs(d.wavelength - sysm.cfg.wavelength) <= noise.wavelength_drift
        assert isinstance(d.ref_offset, float)
        if edge_model == "cell":
            assert isinstance(d.plate_fn, RoundedEdges) and d.edge_sigma_px == 0.0
            assert d.plate_fn.sigma_px == noise.edge_rounding and d.plate_fn.oversample == sysm.cfg.oversample
        else:
            assert d.plate_fn is None and d.edge_sigma_px == noise.edge_rounding
        summ = nz.draw_summary(d, sysm.cfg.wavelength)
        assert set(summ) == {"etch_rms_rad", "level_offset_rms_rad", "shift_rms_px", "rotation_rms_mrad",
                             "gap_dev_rms", "wavelength_offset_nm", "edge_sigma_px", "enc_amp_rms",
                             "enc_phase_rms_rad", "ref_offset_rad"}
        C = sysm.effective_matrix(d, complex=True)                # the draw is accepted by the system
        assert torch.isfinite(C.real).all() and torch.isfinite(C.imag).all()


def test_sample_draw_distributions():
    """Distribution checks over many draws: Gaussian stds, uniform bounds and variances, units."""
    sysm = OpticalSystem(_cfg(P=32, K=4, levels=16), 64, 4)
    noise = NoiseConfig(etch_sigma=0.07, level_offset=0.2, shift_px=0.6, rotation_mrad=1.5, gap_rel=0.01,
                        wavelength_drift=0.3e-9, enc_amp_sigma=0.02, enc_phase_sigma=0.05, ref_phase_sigma=0.1)
    draws = [sample_draw(noise, sysm, _gen(s)) for s in range(400)]
    cat = lambda name: torch.cat([getattr(d, name).reshape(-1).cpu() for d in draws]).to(
        C128 if name == "enc_gain" else F64)
    pn = draws[0].phase_noise.reshape(-1).to(F64)                 # 4096 samples: SE(std)/std = 1.1 %
    assert abs(pn.std().item() / 0.07 - 1) < 0.05 and abs(pn.mean().item()) < 5 * 0.07 / 64
    # uniform U(-a, a): |u| <= a; E[u^2] = a^2/3 with relative SE 0.894/sqrt(n) -> 4 SE bound
    for name, a, u in (("shifts", 0.6, cat("shifts")), ("rotations", 1.5e-3, cat("rotations")),
                       ("level_offsets", 0.2, cat("level_offsets")), ("gap_scale", 0.01, cat("gap_scale") - 1.0)):
        bound = 4 * 0.894 / math.sqrt(u.numel())
        assert u.abs().max() <= a * (1 + 1e-12) and abs(u.square().mean().item() / (a * a / 3) - 1) < bound, name
    dwl = torch.tensor([d.wavelength - sysm.cfg.wavelength for d in draws], dtype=F64)
    assert dwl.abs().max() <= 0.3e-9 and abs(dwl.square().mean().item() / (0.3e-9 ** 2 / 3) - 1) < 0.2  # n=400: SE 4.5 %
    g = cat("enc_gain")                                           # 25600 samples: SE(std) 0.44 %
    assert abs((g.abs() - 1).std().item() / 0.02 - 1) < 0.03 and abs(torch.angle(g).std().item() / 0.05 - 1) < 0.03
    ref = torch.tensor([d.ref_offset for d in draws], dtype=F64)  # n=400: SE(std) 3.5 % -> 15 % bound
    assert abs(ref.std().item() / 0.1 - 1) < 0.15
    # independent per plate (1024 pairs: SE of the correlation 0.031 -> 0.15 bound) and per draw
    assert torch.corrcoef(torch.stack([draws[0].phase_noise[0].reshape(-1), draws[0].phase_noise[1].reshape(-1)]))[0, 1].abs() < 0.15
    assert not torch.equal(draws[0].phase_noise, draws[1].phase_noise)


def test_common_random_numbers_and_scale():
    """Variates are per-source streams: scale multiplies deviations exactly, other sources do not interfere."""
    sysm = _system()
    noise = nz.preset("glass_static")
    d1 = sample_draw(noise, sysm, _gen(9), scale=1.0)
    d2 = sample_draw(noise, sysm, _gen(9), scale=2.0)
    for name in ("phase_noise", "level_offsets", "shifts", "rotations"):
        assert torch.allclose(getattr(d2, name), 2 * getattr(d1, name), rtol=1e-15, atol=0), name
    assert torch.allclose(d2.gap_scale - 1, 2 * (d1.gap_scale - 1), rtol=1e-12, atol=1e-16)
    assert math.isclose(d2.wavelength - sysm.cfg.wavelength, 2 * (d1.wavelength - sysm.cfg.wavelength), rel_tol=1e-6)
    assert math.isclose(d2.ref_offset, 2 * d1.ref_offset, rel_tol=1e-15)
    assert torch.allclose(d2.enc_gain.abs() - 1, 2 * (d1.enc_gain.abs() - 1), rtol=1e-12, atol=1e-15)
    assert torch.allclose(torch.angle(d2.enc_gain), 2 * torch.angle(d1.enc_gain), rtol=1e-12, atol=1e-15)
    assert d2.plate_fn.sigma_px == 2 * d1.plate_fn.sigma_px
    only_etch = sample_draw(NoiseConfig(etch_sigma=noise.etch_sigma), sysm, _gen(9))
    assert torch.equal(only_etch.phase_noise, d1.phase_noise)
    assert sample_draw(noise, sysm, _gen(9), scale=0.0).phase_noise is None
    with pytest.raises(ValueError):
        sample_draw(noise, sysm, _gen(9), scale=-1.0)
    with pytest.raises(ValueError):
        sample_draw(NoiseConfig(etch_sigma=-0.1), sysm, _gen(9))


def test_level_offsets_continuous_plates_warn():
    sysm = _system(levels=0)
    with pytest.warns(UserWarning, match="continuous"):
        d = sample_draw(NoiseConfig(level_offset=0.1), sysm, _gen())
    assert d.level_offsets is None


@pytest.mark.parametrize("cls", [TwoStackSystem, TwoStackNoProtocol])
def test_multistack_protocol(cls):
    cfg = _cfg(P=10)
    sysm = cls(cfg, 4, 4)
    stacks = nz.plate_stacks(sysm)
    assert stacks == [sysm.a, sysm.b]
    d = sample_draw(nz.preset("glass_static"), sysm, _gen(4))
    assert len(d.stack_draws) == 2 and d.phase_noise is None and d.shifts is None   # plate fields per stack
    da, db = d.stack_draws
    assert da.phase_noise.shape == (1, 10, 10) and db.phase_noise.shape == (2, 10, 10)
    assert da.shifts.shape == (1, 2) and db.gap_scale.shape == (3,)
    assert da.level_offsets is db.level_offsets                   # one fab process for the whole device
    assert da.wavelength == db.wavelength == d.wavelength          # one laser
    assert not torch.equal(da.phase_noise[0], db.phase_noise[0])  # independent plates
    assert d.enc_gain.shape == (sysm.N_lift,) and d.ref_offset != 0.0
    assert isinstance(da.plate_fn, RoundedEdges) and d.plate_fn is None
    # the protocol works end to end: fast path == field simulation for this architecture
    W = _x(4, 4, seed=3).T.contiguous()
    res = monte_carlo(sysm, W, _x(64, 4), nz.preset("glass_nominal"), 2, _gen(), n_probe=64, validate=4)
    assert all(r["fastpath_rel_dev"] < 1e-12 for r in res["per_draw"])  # complex128 rounding only


# ================================================================================================
# input DAC
# ================================================================================================

def test_dac_signed_levels():
    assert dac_levels(3, True) == 3 and dac_levels(8, True) == 127 and dac_levels(4, False) == 15
    z = torch.tensor([[0.9, -0.3, 0.1, -0.6], [0.0, 2.0, -1.2, 0.5]], dtype=F64)
    q = apply_dac(z, 3, signed=True)                              # Q = 3: codes -3..3, step a/3
    expect = torch.tensor([[0.9, -0.3, 0.0, -0.6], [0.0, 2.0, -4 / 3, 2 / 3]], dtype=F64)
    assert torch.allclose(q, expect, rtol=0, atol=1e-15)
    x = torch.randn(512, 64, generator=_gen(), dtype=F64)
    for bits in (2, 4, 8):
        Q = 2 ** (bits - 1) - 1
        q = apply_dac(x, bits)                                    # inferred: signed
        a = x.abs().amax(-1, keepdim=True)
        codes = q / a * Q
        assert torch.allclose(codes, codes.round(), atol=1e-9) and codes.abs().max() <= Q + 1e-9
        assert ((q - x).abs() <= a / (2 * Q) + 1e-15).all()       # round to nearest
        assert torch.allclose(q.abs().amax(-1), x.abs().amax(-1), rtol=1e-15, atol=0)   # absmax is a code
    # uniform quantisation noise: MSE = (a/Q)^2 / 12 per entry (Sheppard) except the error-free absmax entry
    q = apply_dac(x, 8)
    pred = ((x.abs().amax(-1) / 127).square().mean() / 12 * (63 / 64)).sqrt()
    assert abs((q - x).square().mean().sqrt().item() / pred.item() - 1) < 0.03   # 32k samples: SE ~0.6 %


def test_dac_nonnegative_levels():
    z = torch.tensor([[0.7, 0.2, 0.0, 0.33]], dtype=F64)
    q = apply_dac(z, 3)                                           # inferred non-negative: Q = 7, step 0.1
    assert torch.allclose(q, torch.tensor([[0.7, 0.2, 0.0, 0.3]], dtype=F64), rtol=0, atol=1e-15)
    x = torch.rand(256, 32, generator=_gen(), dtype=F64)
    for bits in (1, 4, 6):
        Q = 2 ** bits - 1
        q = apply_dac(x, bits, signed=False)
        codes = q / x.amax(-1, keepdim=True) * Q
        assert torch.allclose(codes, codes.round(), atol=1e-9) and codes.min() >= 0 and codes.max() <= Q + 1e-9
        assert len(torch.unique(codes.round())) <= Q + 1
    assert (apply_dac(torch.tensor([[-0.5, 1.0]], dtype=F64), 4, signed=False) >= 0).all()   # unipolar clips
    with pytest.raises(ValueError):
        apply_dac(x, 1, signed=True)                              # 1 bit has no positive signed level


def test_dac_identity_zero_and_gradient():
    x = torch.randn(4, 8, generator=_gen(), dtype=F64)
    assert apply_dac(x, 0) is x and apply_dac(x, -3) is x
    z = torch.zeros(2, 8, dtype=F64)
    assert torch.equal(apply_dac(z, 6), z)
    xr = x.clone().requires_grad_(True)
    (apply_dac(xr, 4) * torch.arange(8.0, dtype=F64)).sum().backward()
    assert torch.equal(xr.grad, torch.arange(8.0, dtype=F64).expand(4, 8))   # straight-through
    with pytest.raises(TypeError):
        apply_dac(x.to(C128), 4)


# ================================================================================================
# homodyne detector noise
# ================================================================================================

def _c(B: int, M: int, seed: int = 0, device="cpu") -> torch.Tensor:
    g = _gen(seed)
    return torch.complex(torch.randn(B, M, generator=g, dtype=F64), torch.randn(B, M, generator=g, dtype=F64)).to(device) * 0.03


def test_shot_noise_std(device):
    c = _c(4096, 32, device=device)                               # 131k samples: SE(std)/std = 0.2 %
    det = DetectorNoise(NoiseConfig(photons=1000.0), c)
    assert math.isclose(det.g, 1000.0 / c.abs().square().mean().item(), rel_tol=1e-12)
    r = det(c, _gen(1)) - c.real
    std = 0.5 / math.sqrt(det.g)
    assert abs(r.std().item() / std - 1) < 0.02 and abs(r.mean().item()) < 5 * std / math.sqrt(r.numel())
    det = DetectorNoise(NoiseConfig(photons=1000.0, read_noise=1.0), c)
    r = det(c, _gen(1)) - c.real
    assert abs(r.std().item() / (math.sqrt(0.25 + 1.0) / math.sqrt(det.g)) - 1) < 0.02
    assert r.device == c.device and r.dtype == F64


def test_relative_noise_inverse_sqrt_photons():
    c = _c(4096, 16)
    frac = c.real.square().mean().item() / c.abs().square().mean().item()   # in-phase share of the power
    rel = {}
    for ph in (1e2, 1e3, 1e4):
        y = DetectorNoise(NoiseConfig(photons=ph), c)(c, _gen(2))
        rel[ph] = (torch.linalg.norm(y - c.real) / torch.linalg.norm(c.real)).item()
        # SNR per output = Re(alpha)^2 / (1/4): relative noise 0.5 / sqrt(photons * frac); 65k samples, SE 0.3 %
        assert abs(rel[ph] / (0.5 / math.sqrt(ph * frac)) - 1) < 0.02, ph
    assert abs(rel[1e2] / rel[1e3] / math.sqrt(10) - 1) < 0.03 and abs(rel[1e3] / rel[1e4] / math.sqrt(10) - 1) < 0.03


def test_photons_zero_and_inactive_detector_are_exact():
    c = _c(64, 8)
    det = DetectorNoise(NoiseConfig(photons=0.0, read_noise=2.0), c)     # read noise needs photons
    assert not det.active and det.g == 1.0 and det.sigma == 0.0
    assert torch.equal(det(c, _gen()), c.real)
    y = DetectorNoise(NoiseConfig(), c)(c.real)                    # real input = in-phase readout
    assert torch.equal(y, c.real)


def test_reference_jitter():
    sig = 0.2
    one = torch.ones(20000, 8, dtype=C128)
    det = DetectorNoise(NoiseConfig(ref_phase_jitter=sig), one)
    y = det(one, _gen(3))                                          # y = cos(theta), theta per inference
    assert torch.equal(y, y[:, :1].expand_as(y))                   # one LO: shared by the M outputs
    # E[cos theta] = exp(-sig^2/2); SE = std(cos)/sqrt(20000) ~ 1.4e-4 -> 1e-3 bound
    assert abs(y[:, 0].mean().item() - math.exp(-sig ** 2 / 2)) < 1e-3
    # sign convention y = Re(c e^{-i theta}): rebuild theta from the documented stream (one value from the
    # caller's generator -> derive_seed(b, "jitter"))
    theta = sig * torch.randn(20000, 1, generator=nz.make_generator(derive_seed(nz.base_seed(_gen(3)), "jitter")),
                              dtype=F64)
    assert torch.allclose(y, torch.cos(theta).expand_as(y), rtol=0, atol=1e-15)
    yi = det(1j * one, _gen(3))                                    # Re(i e^{-i theta}) = +sin(theta)
    assert torch.allclose(yi, torch.sin(theta).expand_as(yi), rtol=0, atol=1e-15)
    assert abs(yi[:, 0].std().item() / sig - 1) < 0.03            # sin(theta) ~ theta; SE(std) 0.5 %


def test_midrise_quantiser_properties():
    y = torch.linspace(-3, 3, 10001, dtype=F64)
    q = quantize_midrise(y, 2.0, 3)                                # 8 codes on [-2, 2], step 0.5
    vals = torch.unique(q)
    assert torch.allclose(vals, torch.arange(-1.75, 1.76, 0.5, dtype=F64))
    inside = y.abs() <= 2.0
    assert ((q - y)[inside].abs() <= 0.25 + 1e-12).all()
    assert q.max() == 1.75 and q.min() == -1.75 and not (q == 0).any()
    yr = y.clone().requires_grad_(True)
    quantize_midrise(yr, 2.0, 3).sum().backward()
    assert torch.equal(yr.grad, inside.to(F64))                    # STE inside, clipped outside


def test_adc_bits():
    c = _c(8192, 16, seed=4)
    rel = lambda y: (torch.linalg.norm(y - c.real) / torch.linalg.norm(c.real)).item()
    # 16 bit, full scale 6 RMS: Delta/sqrt(12) = 12/65536/3.46 = 5.3e-5 RMS; P(|y| > 6 sigma) ~ 2e-9
    y16 = DetectorNoise(NoiseConfig(adc_bits=16, adc_clip=6.0), c)(c, _gen())
    assert rel(y16) < 1e-4
    # 8 bit: uniform quantisation noise Delta/sqrt(12) (Delta = 12 RMS / 256); 131k samples, SE 0.2 %
    det = DetectorNoise(NoiseConfig(adc_bits=8, adc_clip=6.0), c)
    assert abs((det(c, _gen()) - c.real).std().item() / (det.delta / math.sqrt(12) / det.sqrt_g) - 1) < 0.03
    assert len(torch.unique(det(c, _gen()))) <= 256
    # 4 bit, default clip 4 RMS: Delta = 0.5 RMS -> 0.144 relative (clipping adds ~2.5e-3 in quadrature)
    y4 = DetectorNoise(NoiseConfig(adc_bits=4), c)(c, _gen())
    assert 0.12 < rel(y4) < 0.17
    with pytest.raises(ValueError):
        DetectorNoise(NoiseConfig(adc_bits=8), torch.zeros(4, 3, dtype=C128))
    with pytest.raises(ValueError):
        DetectorNoise(NoiseConfig(photons=10.0), torch.zeros(4, 3, dtype=C128))


# ================================================================================================
# Monte Carlo
# ================================================================================================

def _mc_values(res) -> list:
    return [{k: v for k, v in r.items() if k != "seconds"} for r in res["per_draw"]]


@pytest.mark.parametrize("gain", ["global", "per_channel"])
def test_mc_ideal_equals_noise_free(device, gain):
    sysm = _system(device)
    W = torch.randn(6, 6, generator=_gen(8), dtype=F64)            # generic target: non-zero errors
    X = _x(128, 6)
    for noise in (NoiseConfig(), NoiseConfig(recalibrate="none"), NoiseConfig(recalibrate="per_channel")):
        res = monte_carlo(sysm, W, X, noise, 3, _gen(), gain=gain, n_probe=128)
        nf = res["noise_free"]
        exact = noise.recalibrate != "per_channel" or gain == "per_channel"
        for r in res["per_draw"]:
            for k in ("act_err", "matrix_err", "static_fro"):
                if exact:   # same computation as the reference: equal to rounding (spec: 1e-6)
                    assert abs(r[k] - nf[k]) <= 1e-12 * max(1.0, nf[k]), (noise.recalibrate, k)
                else:       # ideal device, per-channel refit of a global design: never worse on the matrix
                    assert r["static_fro"] <= nf["static_fro"] + 1e-12
        assert res["act"]["n"] == res["matrix"]["n"] == res["static_fro"]["n"] == 3
        assert nf["act_err"] > 0.1 and 0 < nf["eta"] <= 1 and 0 <= nf["eta_signal"] <= nf["eta"]


def test_mc_reproducible_and_resumable():
    sysm = _system()
    W, X = _self_target(sysm), _x(96, 6)
    noise = nz.preset("glass_nominal")
    a = monte_carlo(sysm, W, X, noise, 4, _gen(21), n_probe=96)
    b = monte_carlo(sysm, W, X, noise, 4, _gen(21), n_probe=96)
    assert _mc_values(a) == _mc_values(b)
    c = monte_carlo(sysm, W, X, noise, 2, _gen(21), n_probe=96, first_draw=2)
    assert _mc_values(c) == _mc_values(a)[2:]                       # draw d depends on (seed, d) only
    d = monte_carlo(sysm, W, X, noise, 4, _gen(22), n_probe=96)
    assert all(x["act_err"] != y["act_err"] for x, y in zip(_mc_values(a), _mc_values(d)))
    rec = a["per_draw"][0]                                          # a draw can be rebuilt from its seed
    redo = sample_draw(noise, sysm, nz.make_generator(rec["seed"]))
    assert nz.draw_summary(redo, sysm.cfg.wavelength) == {k: rec[k] for k in nz.draw_summary(redo, sysm.cfg.wavelength)}


def test_fast_path_matches_field_simulation(device):
    """c = DAC(lift(x)) C_d^T equals system.forward(DAC(lift(x)), draw), and so do the noisy readouts."""
    for encoding, N in (("signed", 6), ("pair", 4)):
        sysm = _system(device, N=N, M=5, encoding=encoding)
        noise = dataclasses.replace(nz.preset("glass_static", edge_rounding=0.15), enc_bits=6, photons=300.0,
                                    read_noise=0.4, adc_bits=8, ref_phase_jitter=0.05)
        draw = sample_draw(noise, sysm, _gen(5))
        assert draw.enc_gain is not None and draw.ref_offset != 0.0 and isinstance(draw.plate_fn, RoundedEdges)
        C = sysm.effective_matrix(draw, complex=True).to(C128)
        z = apply_dac(sysm.lift(_x(40, N).to(device)), noise.enc_bits)
        c_fast = torch.complex(z @ C.real.T, z @ C.imag.T)
        c_field = sysm(z, draw, return_complex=True).to(C128)
        # complex128 throughout: both are the same linear operator, discrepancies are rounding (~1e-16)
        assert ((c_field - c_fast).abs().max() / c_fast.abs().max()).item() < 1e-10
        det = DetectorNoise(noise, c_fast)
        y_fast, y_field = det(c_fast, _gen(6)), det(c_field, _gen(6))
        assert torch.allclose(y_fast, y_field, rtol=0, atol=1e-10 * y_fast.abs().max().item())
        W = torch.randn(5, N, generator=_gen(), dtype=F64)
        res = monte_carlo(sysm, W, _x(64, N), noise, 2, _gen(), n_probe=64, validate=8)
        assert all(r["fastpath_rel_dev"] < 1e-10 for r in res["per_draw"])
        assert res["settings"]["dac_signed"] is (encoding == "signed")


STATIC_SWEEPS = {
    "etch_sigma": (0.05, 0.1, 0.2),
    "level_offset": (0.05, 0.1, 0.2),
    "shift_px": (0.1, 0.2, 0.4),
    "rotation_mrad": (5.0, 10.0, 20.0),        # P = 12: 20 mrad moves the plate corners by ~0.35 sample
    "gap_rel": (0.02, 0.05, 0.1),
    "wavelength_drift": (2e-9, 5e-9, 10e-9),
    "edge_rounding": (0.05, 0.1, 0.2),
    "enc_amp_sigma": (0.01, 0.03, 0.1),
    "enc_phase_sigma": (0.02, 0.05, 0.1),
    "ref_phase_sigma": (0.02, 0.05, 0.1),
}


def test_static_sources_increase_error_monotonically():
    """Each static source alone: the mean error over 6 device draws rises with the severity (common random
    numbers across severities make the comparison draw-by-draw), from exactly 0 at zero severity."""
    sysm = _system()
    W, X = _self_target(sysm), _x(96, 6)
    for field, values in STATIC_SWEEPS.items():
        means = {"static_fro": [0.0], "matrix": [0.0], "act": [0.0]}
        for cfg in severity_sweep(field, values):
            res = monte_carlo(sysm, W, X, cfg, 6, _gen(31), n_probe=96)
            for k in means:
                means[k].append(res[k]["mean"])
        for k, m in means.items():
            assert all(b > a for a, b in zip(m, m[1:])), (field, k, m)
        assert means["static_fro"][1] > 1e-4, field                   # every source is visible


def test_recalibration_ordering():
    """Nested least squares: per_channel <= scale <= none (per draw on the matrix, median on held-out data)."""
    sysm = _system()
    W, X = _self_target(sysm), _x(512, 6)
    noise = NoiseConfig(etch_sigma=0.25, gap_rel=0.05, enc_amp_sigma=0.05, wavelength_drift=5e-9)
    res = {m: monte_carlo(sysm, W, X, dataclasses.replace(noise, recalibrate=m), 8, _gen(41), n_probe=512)
           for m in ("none", "scale", "per_channel")}
    for i in range(8):
        f = [res[m]["per_draw"][i]["static_fro"] for m in ("per_channel", "scale", "none")]
        assert f[0] <= f[1] + 1e-12 and f[1] <= f[2] + 1e-12, f
    for metric in ("act", "matrix", "static_fro"):
        med = [res[m][metric]["median"] for m in ("per_channel", "scale", "none")]
        assert med[0] < med[1] < med[2], (metric, med)
    # Pythagoras of the LS refit, exact on the matrix: none^2 = scale^2 + (1 - alpha)^2 ||s0 Re C_d||^2 / ||W||^2,
    # alpha = refit gain / design gain; C_d rebuilt from the recorded seed of draw 0
    s0 = res["none"]["noise_free"]["scale_fro"]
    r_none, r_scale = res["none"]["per_draw"][0], res["scale"]["per_draw"][0]
    assert r_none["seed"] == r_scale["seed"] and r_none["scale_fro"] == s0
    alpha = r_scale["scale_fro"] / s0
    C = sysm.effective_matrix(sample_draw(noise, sysm, nz.make_generator(r_scale["seed"]))).to(F64)
    rhs = r_scale["static_fro"] ** 2 + (1 - alpha) ** 2 * (torch.linalg.norm(s0 * C) / torch.linalg.norm(W)).item() ** 2
    assert math.isclose(r_none["static_fro"] ** 2, rhs, rel_tol=1e-10)


def test_mc_detector_noise_scaling():
    sysm = _system()
    W, X = _self_target(sysm), _x(512, 6)
    res = {ph: monte_carlo(sysm, W, X, NoiseConfig(photons=ph), 6, _gen(51), n_probe=512) for ph in (1e2, 1e4)}
    for r in res.values():                                         # dynamic only: the device is ideal
        assert all(d["static_fro"] == r["noise_free"]["static_fro"] for d in r["per_draw"])
        assert len({d["act_err"] for d in r["per_draw"]}) == 6        # fresh shot noise every draw
    ratio = res[1e2]["act"]["mean"] / res[1e4]["act"]["mean"]
    # error = shot noise / signal ~ 1/sqrt(photons) -> 10x; 1536 held-out samples per draw, 6 draws: SE ~1 %
    assert abs(ratio / 10 - 1) < 0.1
    nf = res[1e2]["noise_free"]
    pred = 0.5 / math.sqrt(1e2 * nf["eta_signal"] / nf["eta"])      # in-phase share of the coupled power
    assert abs(res[1e2]["act"]["mean"] / pred - 1) < 0.15           # held-out photons differ from the calib mean


def test_mc_adc_and_dac_bits():
    sysm = _system()
    W, X = _self_target(sysm), _x(256, 6)
    err = lambda **kw: monte_carlo(sysm, W, X, NoiseConfig(**kw), 2, _gen(61), n_probe=256)["act"]["mean"]
    assert err(adc_bits=16, adc_clip=6.0) < 1e-4                   # Delta/sqrt(12) = 5.3e-5 RMS; 6-RMS clip ~never
    assert err(adc_bits=16) < 1e-2                                  # default 4-RMS clip: ~2.5e-3 for Gaussian outputs
    assert err(adc_bits=4) > 0.08                                   # Delta = 0.5 RMS -> ~0.14
    e = [err(enc_bits=b) for b in (8, 6, 4)]
    assert 0 < e[0] < e[1] < e[2]


def test_mc_without_activations():
    sysm = _system()
    res = monte_carlo(sysm, _self_target(sysm), None, nz.preset("glass_nominal"), 2, _gen(), n_probe=128)
    assert res["act"]["n"] == 0 and math.isnan(res["act"]["median"])
    assert res["noise_free"]["act_err"] is None and all(r["act_err"] is None for r in res["per_draw"])
    assert res["matrix"]["n"] == 2 and res["settings"]["n_calib_act"] == 0
    assert all(math.isfinite(r["matrix_err"]) and r["photon_scale"] > 0 for r in res["per_draw"])


def test_mc_gpu_matches_cpu():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    noise = nz.preset("glass_static")
    W, X = torch.randn(6, 6, generator=_gen(), dtype=F64), _x(64, 6)
    r_cpu = monte_carlo(_system("cpu"), W, X, noise, 2, _gen(71), n_probe=64)
    r_gpu = monte_carlo(_system("cuda"), W, X, noise, 2, _gen(71), n_probe=64)
    for a, b in zip(r_cpu["per_draw"], r_gpu["per_draw"]):          # draws are generated on the CPU
        for k in ("act_err", "matrix_err", "static_fro"):           # complex128 FFTs differ in the last bits
            assert abs(a[k] - b[k]) < 1e-9, k


# ================================================================================================
# pixel-edge rounding
# ================================================================================================

def test_rounded_edges_constant_and_step():
    for s in (0.05, 0.1, 0.3):
        re_ = RoundedEdges(s, 2)
        assert torch.allclose(re_.transmission(torch.full((6, 6), 1.3, dtype=F64)),
                              torch.full((12, 12), complex(math.cos(1.3), math.sin(1.3)), dtype=C128), atol=1e-14)
        # 1-D step 0 | D at column P/2: cell averages of exp(i D Phi((x - P/2)/s)), adaptive quadrature
        P, D = 8, 2.5
        pix = torch.zeros(P, P, dtype=F64)
        pix[:, P // 2:] = D
        t = re_.transmission(pix)[P]                                # a row away from the plate border
        f = lambda x: np.exp(1j * D * special.ndtr((x - P / 2) / s))
        for j in range(2, 2 * P - 2):                               # border cells see the reflect padding
            a, b = j / 2, (j + 1) / 2
            ex = 2 * complex(integrate.quad(lambda x: f(x).real, a, b, epsabs=1e-14, limit=200)[0],
                             integrate.quad(lambda x: f(x).imag, a, b, epsabs=1e-14, limit=200)[0])
            assert abs(t[j].item() - ex) < 1e-5, (s, j)              # default rule: measured <= 2.3e-6


def test_rounded_edges_gradcheck():
    re_ = RoundedEdges(0.15, 2, quad=4)
    x = (torch.rand(5, 5, generator=_gen(), dtype=F64) * 6).requires_grad_(True)
    assert torch.autograd.gradcheck(re_.transmission, (x,), eps=1e-6, atol=1e-8)


def test_rounded_edges_rejects_blurred_map():
    sysm = _system()
    with pytest.raises(ValueError, match="unblurred"):
        sysm.effective_matrix(DeviceDraw(plate_fn=RoundedEdges(0.1, 2), edge_sigma_px=0.3))


def test_edge_rounding_sample_grid():
    """Edge rounding on a random 8-level K = 2 system (same plates at os = 2 and os = 8).

    * Same grid, blur resolved (os = 8, sigma = 1.6-2.4 samples): the cell model equals the DESIGN sample blur
      (measured 0.2-0.7 %).
    * os = 2: the sample blur does not see a 0.1-pixel rounding at all, while the cell model reproduces the
      os = 8 value. The remaining 5 % comes from the os = 2 discretisation of the sharp pixels themselves: the
      noise-free matrices of the two grids differ by ~11 % (measured), independently of any rounding.
    """
    P, K = 12, 2
    phases = torch.rand(K, P, P, generator=_gen(3), dtype=F64) * 2 * math.pi
    err = {}
    for os_ in (2, 8):
        s = OpticalSystem(_cfg(P=P, oversample=os_), 6, 6, init="zeros")
        with torch.no_grad():
            s.stack.phases.copy_(phases)
        C0 = s.effective_matrix(complex=True)
        for r in (0.1, 0.2, 0.3):
            for model in ("cell", "blur"):
                d = sample_draw(NoiseConfig(edge_rounding=r, edge_model=model), s, _gen())
                err[os_, r, model] = matrix_rel_error(s.effective_matrix(d).real, C0.real)[0]
    for r in (0.2, 0.3):
        assert abs(err[8, r, "cell"] / err[8, r, "blur"] - 1) < 0.02, r
    assert err[2, 0.1, "blur"] < 1e-3 and err[2, 0.1, "cell"] > 0.25
    for r in (0.1, 0.2, 0.3):
        assert abs(err[2, r, "cell"] / err[8, r, "cell"] - 1) < 0.08, r    # measured 4.8 %, 6.9 %, 5.6 %


def test_rounded_edges_gpu():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    pix = torch.rand(24, 24, generator=_gen(), dtype=F64) * 6
    re_ = RoundedEdges(0.07, 2)
    assert torch.allclose(re_.transmission(pix.cuda()).cpu(), re_.transmission(pix), atol=1e-12)
    grads = []
    for _ in range(2):
        p = pix.cuda().float().requires_grad_(True)
        t = re_.transmission(p)
        (t * torch.arange(t.numel(), device="cuda").view_as(t)).real.sum().backward()
        grads.append(p.grad)
    assert torch.equal(grads[0], grads[1])                          # deterministic backward (slices only)


# ================================================================================================
# sweeps and presets
# ================================================================================================

def test_severity_sweep_and_presets():
    base = NoiseConfig(photons=1000.0)
    cfgs = severity_sweep("etch_sigma", [0.01, 0.1], base=base)
    assert [c.etch_sigma for c in cfgs] == [0.01, 0.1] and all(c.photons == 1000.0 for c in cfgs)
    assert base.etch_sigma == 0.0                                    # copies, base untouched
    assert [c.adc_bits for c in severity_sweep("adc_bits", [8.0, 4])] == [8, 4]
    with pytest.raises(KeyError):
        severity_sweep("etch", [0.1])
    with pytest.raises(ValueError):
        severity_sweep("adc_bits", [4.5])
    with pytest.raises(ValueError):
        severity_sweep("recalibrate", ["sometimes"])
    names = {f.name for f in dataclasses.fields(NoiseConfig)}
    assert set(nz.PLAN_SWEEPS) <= names and set(nz.STATIC_FIELDS + nz.DYNAMIC_FIELDS) <= names
    gn = nz.PRESETS["glass_nominal"]
    assert (gn.etch_sigma, gn.level_offset, gn.shift_px, gn.rotation_mrad, gn.gap_rel, gn.wavelength_drift,
            gn.edge_rounding, gn.enc_bits, gn.enc_amp_sigma, gn.enc_phase_sigma, gn.photons, gn.read_noise,
            gn.adc_bits, gn.ref_phase_sigma) == (0.05, 0.05, 0.2, 0.5, 0.005, 0.2e-9, 0.1, 6, 0.01, 0.02, 1000.0,
                                                 0.3, 8, 0.05)
    assert nz.PRESETS["ideal"] == NoiseConfig()
    assert not nz.static_active(nz.PRESETS["glass_dynamic"]) and nz.dynamic_active(nz.PRESETS["glass_dynamic"])
    assert nz.static_active(nz.PRESETS["glass_static"]) and not nz.dynamic_active(nz.PRESETS["glass_static"])
    p = nz.preset("glass_nominal", photons=10.0)
    assert p.photons == 10.0 and nz.PRESETS["glass_nominal"].photons == 1000.0
    for name in nz.PRESETS:
        nz.preset(name)                                              # every preset validates
    with pytest.raises(KeyError):
        nz.preset("glass_perfect")
