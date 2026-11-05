"""Gradients w.r.t. the plate phases (plan section 10: finite-difference checks; section 5.2: STE)."""
from __future__ import annotations

import pytest
import torch
from torch.func import functional_call

from owc.system import DeviceDraw, OpticalSystem, quantize_phase, wrap_quantized, level_indices, TWO_PI

C128 = torch.complex128


def _tiny(make_cfg, device, **kw):
    base = dict(P=6, K=2, oversample=1, pad_factor=2, levels=0, dtype="complex128", d_rel=[0.4, 0.6, 0.5])
    base.update(kw)
    cfg = make_cfg(**base)
    return OpticalSystem(cfg, N=4, M=3, device=device, generator=torch.Generator().manual_seed(11))


def _loss_fn(sysm, z, target, draw=None):
    """Scalar loss using both quadratures: ||Re(c) - target||^2 + 0.3 ||Im(c)||^2."""

    def f(phases):
        c = functional_call(sysm, {"stack.phases": phases}, (z,), {"draw": draw, "return_complex": True})
        return (c.real - target).pow(2).sum() + 0.3 * c.imag.pow(2).sum()

    return f


def test_gradcheck_continuous_phases(make_cfg, device):
    sysm = _tiny(make_cfg, device)
    z = torch.randn(5, sysm.N_lift, dtype=torch.float64, device=device)
    target = torch.randn(5, sysm.M, dtype=torch.float64, device=device) * 0.05
    phases = sysm.stack.phases.detach().clone().requires_grad_(True)
    # Central differences with eps=1e-6 in float64: truncation O(eps^2 f''') ~ 1e-12 and rounding
    # O(1e-16 / eps) ~ 1e-10, so atol 1e-7 / rtol 1e-5 leave ample margin while catching any real error.
    assert torch.autograd.gradcheck(_loss_fn(sysm, z, target), (phases,), eps=1e-6, atol=1e-7, rtol=1e-5)


def test_gradcheck_through_device_draw(make_cfg, device):
    """Shifts/rotations (grid_sample), edge blur, phase noise, wavelength and gap errors stay differentiable."""
    sysm = _tiny(make_cfg, device, oversample=2)
    K, P = sysm.stack.K, sysm.cfg.P
    g = torch.Generator().manual_seed(5)
    draw = DeviceDraw(phase_noise=0.05 * torch.randn(K, P, P, generator=g, dtype=torch.float64),
                      shifts=torch.tensor([[0.3, -0.45], [-0.2, 0.15]], dtype=torch.float64),
                      rotations=torch.tensor([0.03, -0.02], dtype=torch.float64),
                      edge_sigma_px=0.35, wavelength=sysm.cfg.wavelength * 1.002,
                      gap_scale=torch.tensor([1.01, 0.99, 1.0], dtype=torch.float64),
                      enc_gain=torch.polar(torch.ones(sysm.N_lift, dtype=torch.float64),
                                           0.1 * torch.randn(sysm.N_lift, generator=g, dtype=torch.float64)),
                      ref_offset=0.1)
    z = torch.randn(3, sysm.N_lift, dtype=torch.float64, device=device)
    target = torch.randn(3, sysm.M, dtype=torch.float64, device=device) * 0.05
    phases = sysm.stack.phases.detach().clone().requires_grad_(True)
    # Bilinear resampling is piecewise linear in the sample positions but exactly linear in the
    # transmission values, which is all the phases touch, so the finite differences are smooth.
    assert torch.autograd.gradcheck(_loss_fn(sysm, z, target, draw), (phases,), eps=1e-6, atol=1e-7, rtol=1e-5)


def test_gradcheck_inputs_and_gains(make_cfg, device):
    """Gradients w.r.t. the inputs z and the encoder gains run through every adjoint path (encoder gather,
    first-plate segment, fused last gap + readout)."""
    sysm = _tiny(make_cfg, device, oversample=2, encoding="pair", pair_layout="interleaved", P=8)
    z = torch.rand(3, sysm.N_lift, dtype=torch.float64, device=device).requires_grad_(True)
    gain = torch.polar(torch.ones(sysm.N_lift, dtype=torch.float64),
                       0.2 * torch.arange(sysm.N_lift, dtype=torch.float64)).to(device).requires_grad_(True)

    def f(zz, gg):
        c = sysm(zz, DeviceDraw(enc_gain=gg, ref_offset=0.3), return_complex=True)
        return c.real.pow(2).sum() + 0.5 * (c.imag * c.real).sum()

    # gradients w.r.t. z accumulate with atomics on the GPU (encoder gather): allow last-bit differences
    assert torch.autograd.gradcheck(f, (z, gain), eps=1e-6, atol=1e-7, rtol=1e-5,
                                    nondet_tol=0.0 if device.type == "cpu" else 1e-12)


def test_gradgradcheck_phases(make_cfg):
    """Double backward works (the custom propagation Functions call themselves in backward)."""
    sysm = _tiny(make_cfg, "cpu", P=4, K=2, d_rel=[0.4, 0.6, 0.5])
    z = torch.randn(2, sysm.N_lift, dtype=torch.float64)
    target = torch.randn(2, sysm.M, dtype=torch.float64) * 0.05
    phases = sysm.stack.phases.detach().clone().requires_grad_(True)
    assert torch.autograd.gradgradcheck(_loss_fn(sysm, z, target), (phases,), eps=1e-6, atol=1e-6, rtol=1e-4)


def test_ste_gradient_equals_continuous_gradient_at_quantised_phases(make_cfg, device):
    L = 8
    quant = _tiny(make_cfg, device, levels=L)
    cont = _tiny(make_cfg, device, levels=0)
    quant.set_quant_beta(1.0)
    z = torch.randn(5, quant.N_lift, dtype=torch.float64, device=device)
    target = torch.randn(5, quant.M, dtype=torch.float64, device=device) * 0.05
    phi = (quant.stack.phases.detach() * 3.0 - 7.0).clone()        # include negative and > 2 pi phases
    phi_q = level_indices(phi, L).double() * (TWO_PI / L)           # wrapped quantised phases
    p1 = phi.clone().requires_grad_(True)
    loss_q = _loss_fn(quant, z, target)(p1)
    (g1,) = torch.autograd.grad(loss_q, p1)
    p2 = phi_q.clone().requires_grad_(True)
    loss_c = _loss_fn(cont, z, target)(p2)
    (g2,) = torch.autograd.grad(loss_c, p2)
    assert g1.abs().max() > 0                                        # gradients flow through the STE
    # Same forward values (exactly the same transmissions) and gradient 1 through the quantiser.
    assert abs(float((loss_q - loss_c).detach())) <= 1e-14 * abs(float(loss_c.detach()))
    assert torch.allclose(g1, g2, rtol=1e-12, atol=1e-15)


def test_quantizer_values_and_straight_through(device):
    L = 16
    delta = TWO_PI / L
    phi = (torch.linspace(-9.0, 15.0, 401, dtype=torch.float64, device=device)).requires_grad_(True)
    q = quantize_phase(phi, L, 1.0)
    assert torch.equal(q.detach(), delta * torch.round(phi.detach() / delta))     # exact, no 1-ulp drift
    q.sum().backward()
    assert torch.equal(phi.grad, torch.ones_like(phi))
    phi.grad = None
    half = quantize_phase(phi, L, 0.5)
    assert torch.allclose(half.detach(), 0.5 * (phi.detach() + q.detach()), atol=1e-14)
    half.sum().backward()
    assert torch.equal(phi.grad, torch.ones_like(phi))
    assert quantize_phase(phi, 0, 1.0) is phi and quantize_phase(phi, L, 0.0) is phi
    w = wrap_quantized(phi, L, 1.0).detach()
    assert torch.equal(w, level_indices(phi, L).double() * delta)
    assert w.min() >= 0 and w.max() < TWO_PI
    lv = level_indices(phi, L)
    assert lv.dtype == torch.uint8 and int(lv.max()) < L
    with pytest.raises(ValueError):
        level_indices(phi, 0)
