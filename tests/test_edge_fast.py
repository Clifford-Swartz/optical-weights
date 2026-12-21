import pytest
import torch
from owc.noise import RoundedEdges
from owc.edge_fast import narrow_edges


@pytest.mark.parametrize('os',[2,4])
def test_narrow_edge_training_quadrature_matches_reference_and_gradient(os):
    phi=torch.rand(6,6,generator=torch.Generator().manual_seed(8),dtype=torch.float64)*6.28
    a=phi.clone().requires_grad_();b=phi.clone().requires_grad_()
    fast=narrow_edges(a,.025,os);reference=RoundedEdges(.025,os).transmission(b)
    torch.testing.assert_close(fast,reference,atol=2e-4,rtol=2e-4)
    probe=torch.randn(fast.shape,generator=torch.Generator().manual_seed(9),dtype=torch.complex128)
    (fast*probe.conj()).real.sum().backward();(reference*probe.conj()).real.sum().backward()
    torch.testing.assert_close(a.grad,b.grad,atol=6e-4,rtol=6e-4)


def test_batching_preserves_individual_transmission_and_constant_depth():
    pix=torch.rand(3,5,5,generator=torch.Generator().manual_seed(2))*6
    batch=narrow_edges(pix,.025,2)
    torch.testing.assert_close(batch,torch.stack([narrow_edges(p,.025,2) for p in pix]))
    constant=torch.ones(5,5)*1.3
    torch.testing.assert_close(narrow_edges(constant,.025,2),torch.exp(1j*constant).repeat_interleave(2,0).repeat_interleave(2,1))


def test_refuses_unresolved_transition_overlap():
    with pytest.raises(ValueError):narrow_edges(torch.ones(5,5),.1,4)
