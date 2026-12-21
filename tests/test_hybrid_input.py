from types import SimpleNamespace
import numpy as np
import torch
from owc.hybrid_input import build_hybrid_input
from owc.noise import apply_dac


def part(w):
    return SimpleNamespace(N=w.shape[1],M=w.shape[0],encoding='signed',residual=None,
                           tiles=[dict(r0=0,c0=0,m=w.shape[0],n=w.shape[1],C=w.to(torch.complex64),scale=1.)])


def test_bypass_is_removed_before_absmax_quantization():
    w=torch.tensor([[1.,2.,3.],[2.,-1.,4.]])
    x=torch.tensor([[1000.,1.,.5],[900.,.4,.9],[-800.,-.8,.2],[1100.,.7,-.6]])
    p=part(w)
    mod,info=build_hybrid_input(p,w,x,bits=4,bypass_fraction=1/3)
    assert info['indices']==[0]
    z=x.clone();z[:,0]=0
    q=apply_dac(z,4,True)
    # Gain is a scalar trained on calibration only; exact expression uses its stored value.
    expected=q@w.T*mod.optical.s0+x[:,:1]@w[:,:1].T
    torch.testing.assert_close(mod(x),expected)
    assert torch.any(q[:,1:]!=0)


def test_unquantized_hybrid_of_exact_matrix_is_exact():
    g=torch.Generator().manual_seed(2)
    w=torch.randn(3,6,generator=g);cal=torch.randn(40,6,generator=g);held=torch.randn(8,6,generator=g)
    mod,info=build_hybrid_input(part(w),w,cal,bits=0,bypass_fraction=.2)
    torch.testing.assert_close(mod(held),held@w.T)
    assert info['bypassed_channels']==2
    assert mod.weight_columns.numel()==6
