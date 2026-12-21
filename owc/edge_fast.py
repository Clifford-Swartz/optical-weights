"""Narrow Gaussian depth-edge integration for construction-aware training.

For 6 sigma smaller than a field cell, integrate only the transition strips and
their corner intersections. The omitted Gaussian tail is below 1e-9 in weight.
This is a training quadrature accelerator; final wave evaluation uses the
existing reference RoundedEdges implementation. The 2 pi depth step is retained.
"""
import numpy as np
import torch
from .noise import _reflect_pad


def narrow_edges(pix,sigma,oversample,quad=8):
    if sigma<=0 or 6*sigma>1/oversample:raise ValueError('narrow-edge condition violated')
    p=pix.shape[-1];os=oversample
    nodes,weights=np.polynomial.legendre.leggauss(quad)
    nodes=torch.as_tensor(3*(nodes+1),device=pix.device,dtype=pix.dtype)
    weights=torch.as_tensor(3*weights,device=pix.device,dtype=pix.dtype)
    u=torch.special.ndtr(-nodes)[:,None,None]
    w=weights[:,None,None]
    base=torch.exp(1j*pix)
    pad=_reflect_pad(_reflect_pad(pix,1,pix.ndim-2),1,pix.ndim-1)
    neighbor=lambda dy,dx:pad[...,1+dy:1+dy+p,1+dx:1+dx+p]
    out=base[..., :,None,:,None].expand(*pix.shape[:-2],p,os,p,os).clone()
    edges={}
    for dy,dx,cell in [(0,-1,0),(0,1,os-1),(-1,0,0),(1,0,os-1)]:
        other=neighbor(dy,dx)
        values=torch.exp(1j*(pix.unsqueeze(-3)+(other-pix).unsqueeze(-3)*u))
        integral=((values-base.unsqueeze(-3))*w).sum(-3)
        edges[(dy,dx)]=values
        if dy==0:out[..., :, :, :,cell]+=sigma*os*integral.unsqueeze(-2)
        else:out[..., :,cell,:,:]+=sigma*os*integral.unsqueeze(-1)
    for dy,cy in [(-1,0),(1,os-1)]:
        for dx,cx in [(-1,0),(1,os-1)]:
            a=pix;b=neighbor(0,dx);c=neighbor(dy,0);d=neighbor(dy,dx)
            expand=lambda x:x.unsqueeze(-3).unsqueeze(-3)
            uu=u.unsqueeze(1);vv=u.unsqueeze(0)
            phase=expand(a)+expand(b-a)*uu+expand(c-a)*vv+expand(d-b-c+a)*uu*vv
            values=torch.exp(1j*phase)-edges[(0,dx)].unsqueeze(-3)-edges[(dy,0)].unsqueeze(-4)+expand(base)
            integral=(values*w.unsqueeze(1)*w.unsqueeze(0)).sum((-4,-3))
            out[..., :,cy,:,cx]+=(sigma*os)**2*integral
    return out.reshape(*pix.shape[:-2],p*os,p*os)


class FastEdges:
    def __init__(self,sigma,oversample,quad=8):self.sigma=sigma;self.os=oversample;self.quad=quad
    def __call__(self,k,phi):return narrow_edges(phi[::self.os,::self.os],self.sigma,self.os,self.quad)
