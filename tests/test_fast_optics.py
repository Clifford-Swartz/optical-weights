"""Tests for owc.fast_optics: FastStreamedModule, FastBatchGlass, and fast_narrow_edges parity."""
from __future__ import annotations

from dataclasses import replace
import math

import pytest
import torch

from owc.batch_glass import BatchGlass
from owc.config import NoiseConfig, OpticsConfig
from owc.edge_fast import narrow_edges
from owc.fast_optics import (
    FastBatchGlass,
    FastStreamedModule,
    fast_narrow_edges,
    fast_transfer_function,
)
from owc.propagate import transfer_function
from owc.shared_module import SharedPlateModule
from owc.streamed_module import StreamedModule
from owc.system import DeviceDraw

HAS_GPU = torch.cuda.is_available()
DEV = "cuda" if HAS_GPU else "cpu"


@pytest.mark.parametrize("n,band_limit,dtype", [
    (256, True, torch.complex64),
    (257, False, torch.complex64),
    (512, True, torch.complex64),
    (128, True, torch.complex128),
])
def test_fast_transfer_function_matches_reference(n, band_limit, dtype):
    dx = 4.0 * 9.4e-7
    wl = 9.4e-7
    d = 16384.0 * wl
    H_ref = transfer_function(n, dx, d, wl, band_limit=band_limit, device=DEV, dtype=dtype)
    H_fast = fast_transfer_function(n, dx, d, wl, band_limit=band_limit, device=DEV, dtype=dtype)
    tol = 1e-14 if dtype == torch.complex128 else 5e-7
    assert (H_fast - H_ref).abs().max().item() <= tol


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.float64, 1e-13)])
def test_fast_narrow_edges_forward_and_grad_parity(dtype, tol):
    g = torch.Generator(device=DEV).manual_seed(7)
    p0 = (torch.rand(6, 32, 32, device=DEV, dtype=dtype, generator=g) * (2.0 * math.pi)).requires_grad_(True)
    p1 = p0.detach().clone().requires_grad_(True)

    y_ref = narrow_edges(p0, sigma=0.025, oversample=4, quad=8)
    y_fast = fast_narrow_edges(p1, sigma=0.025, oversample=4, quad=8)
    rel_fwd = ((y_fast - y_ref).norm() / y_ref.norm()).item()
    assert rel_fwd < tol

    w = torch.randn_like(y_ref)
    loss_ref = (y_ref.real * w.real + y_ref.imag * w.imag).sum()
    loss_fast = (y_fast.real * w.real + y_fast.imag * w.imag).sum()
    loss_ref.backward()
    loss_fast.backward()
    assert p0.grad is not None and p1.grad is not None
    rel_grad = ((p1.grad - p0.grad).norm() / p0.grad.norm()).item()
    assert rel_grad < tol

    # Bitwise determinism across repeated backward executions
    p2 = p0.detach().clone().requires_grad_(True)
    y_fast2 = fast_narrow_edges(p2, sigma=0.025, oversample=4, quad=8)
    (y_fast2.real * w.real + y_fast2.imag * w.imag).sum().backward()
    assert p2.grad is not None and torch.equal(p1.grad, p2.grad)


@pytest.mark.parametrize("oversample", [2, 4])
@pytest.mark.parametrize("with_perturb", [False, True])
def test_fast_batch_glass_forward_and_grad_parity(oversample, with_perturb):
    """Checks both os=2 (active-row separable path) and os=4 (active-row + 50% u_lim column-pruned path)
    against stock BatchGlass for forward complex amplitudes and backward phase gradients."""
    cfg = OpticsConfig(
        wavelength=9.4e-7, pitch_wl=16.0, P=64, K=4, oversample=oversample,
        pad_factor=2, d_rel=1.0, band_limit=True, levels=16, encoding="signed",
        in_fill=0.5, out_fill=0.5, dtype="complex64",
    )
    noise = NoiseConfig(
        etch_sigma=0.025, level_offset=0.025, shift_px=0.0625,
        rotation_mrad=0.5, gap_rel=1.5e-4, wavelength_drift=1e-10, edge_rounding=0.025,
    )
    T, B = 4, 6
    ref_model = BatchGlass(cfg, count=T, N=64, M=64, device=DEV, seed=42)
    fast_model = FastBatchGlass(cfg, count=T, N=64, M=64, device=DEV, seed=42)
    assert torch.equal(ref_model.phases.data, fast_model.phases.data)

    for m in (ref_model, fast_model):
        m.beta = 0.75

    g_in = torch.Generator(device=DEV).manual_seed(99)
    x = torch.randn(T, B, 64, device=DEV, generator=g_in)
    target = torch.randn(T, B, 64, device=DEV, generator=g_in)

    perturb = None
    if with_perturb:
        g_draw = torch.Generator(device=DEV).manual_seed(123)
        perturb = ref_model.training_draw(noise, g_draw)
        # Direct H() parity check on perturbed gaps + drifted wavelength
        d_test = perturb["gap_scale"][:, 1] * cfg.gaps()[1]
        H_ref = ref_model.H(d_test, perturb["wavelength"])
        H_fast = fast_model.H(d_test, perturb["wavelength"])
        assert (H_fast - H_ref).abs().max().item() < 1e-6

    y_ref = ref_model(x, perturb)
    y_fast = fast_model(x, perturb)
    rel_y = ((y_fast - y_ref).norm() / y_ref.norm()).item()
    assert rel_y < 3e-6, f"forward rel diff {rel_y}"

    loss_ref = (y_ref.real - target).square().mean() + 0.1 * y_ref.imag.square().mean()
    loss_fast = (y_fast.real - target).square().mean() + 0.1 * y_fast.imag.square().mean()
    loss_ref.backward()
    loss_fast.backward()
    assert ref_model.phases.grad is not None and fast_model.phases.grad is not None
    rel_g = ((fast_model.phases.grad - ref_model.phases.grad).norm() / ref_model.phases.grad.norm()).item()
    assert rel_g < 5e-6, f"backward grad rel diff {rel_g}"


def test_fast_streamed_module_matches_streamed_module_4x4_and_hex():
    """Verifies FastStreamedModule (Gap-0 shift invariance + Gap-K 112x112 folded IFFT2 + on-VRAM interior
    propagation) against stock StreamedModule on a perturbed 4x4 SharedPlateModule, plus hex fallback."""
    cfg = OpticsConfig(
        wavelength=9.4e-7, pitch_wl=16.0, P=64, K=4, oversample=2,
        pad_factor=2, d_rel=1.0, band_limit=True, levels=16, encoding="signed",
        in_fill=0.5, out_fill=0.5, dtype="complex64",
    )
    g = torch.Generator().manual_seed(31)
    phases = [torch.rand(cfg.K, cfg.P, cfg.P, generator=g) * (2.0 * math.pi) for _ in range(16)]
    sheet_draw = DeviceDraw(
        shifts=torch.tensor([[0.03, -0.02], [-0.01, 0.025], [0.02, 0.01], [-0.03, -0.015]]),
        rotations=torch.tensor([0.2e-3, -0.15e-3, 0.1e-3, -0.25e-3]),
        gap_scale=torch.tensor([1.0001, 0.9999, 1.00005, 0.99995, 1.00008]),
    )
    mod = SharedPlateModule(cfg, phases, sheet_draw=sheet_draw, gap_pixels=64, N=64, M=64, device=DEV)

    ref_stream = StreamedModule(mod, group=16)
    fast_stream = FastStreamedModule(mod, group=16)
    assert fast_stream._gap0_fast
    assert fast_stream._gapK_folded
    assert fast_stream._fold_shape[1] == 112 and fast_stream._fold_shape[3] == 112

    for src in (0, 5, 15):
        c_ref = ref_stream.matrix_source(src)
        c_fast = fast_stream.matrix_source(src)
        rel = ((c_fast - c_ref).norm() / c_ref.norm()).item()
        assert rel < 2e-6, (src, rel)

    # Irregular / hex detector layout fallback test
    cfg_hex = replace(cfg, P=32, out_arrangement="hex")
    phases_hex = [torch.rand(cfg_hex.K, cfg_hex.P, cfg_hex.P, generator=g) * (2.0 * math.pi) for _ in range(4)]
    mod_hex = SharedPlateModule(cfg_hex, phases_hex, gap_pixels=16, N=16, M=16, device=DEV)
    c_hex_ref = StreamedModule(mod_hex, group=8).matrix_source(1)
    c_hex_fast = FastStreamedModule(mod_hex, group=8).matrix_source(1)
    assert ((c_hex_fast - c_hex_ref).norm() / c_hex_ref.norm()).item() < 2e-6
