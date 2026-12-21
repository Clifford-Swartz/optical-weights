"""The same scalar propagation, with bounded-workspace one-dimensional FFTs.

Two-dimensional unitary Fourier transforms separate into unitary transforms
along each axis. This execution path keeps one full field and transforms small
row strips; it avoids hipFFT's full two-dimensional temporary work buffers.
It is inference-only and does not change H, padding, apertures or sampling.
"""
import torch
import torch.nn.functional as F


def axis_transform(field,axis,inverse=False,rows=128):
    transform=torch.fft.ifft if inverse else torch.fft.fft
    view=field if axis==-1 else field.transpose(-1,-2)
    for start in range(0,view.shape[-2],rows):
        strip=view[...,start:start+rows,:].contiguous()
        changed=transform(strip,dim=-1,norm='ortho')
        view[...,start:start+rows,:].copy_(changed)


@torch.no_grad()
def propagate_segment_separable(u,H,n,in_box=None,out_box=None):
    if in_box is None:full=u.clone()
    else:
        r0,r1,c0,c1=in_box
        full=F.pad(u,(c0,n-c1,r0,n-r1))
    axis_transform(full,-1);axis_transform(full,-2)
    full.mul_(H)
    axis_transform(full,-2,True);axis_transform(full,-1,True)
    if out_box is None:return full
    r0,r1,c0,c1=out_box
    return full[...,r0:r1,c0:c1].contiguous()
