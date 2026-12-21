"""Reference-equivalent FFT propagation with H retained in pinned host memory."""
import torch
import torch.nn.functional as F
from owc.separable_fft import axis_transform


class HostKernel:
    def __init__(self,value):self.value=value
    def to(self,*args,**kwargs):return self.value


@torch.no_grad()
def propagate_segment_host_kernel(u,H,n,in_box=None,out_box=None):
    if in_box is None:full=u.clone()
    else:
        r0,r1,c0,c1=in_box
        full=F.pad(u,(c0,n-c1,r0,n-r1))
    axis_transform(full,-1);axis_transform(full,-2)
    for start in range(0,n,128):
        strip=H[start:start+128].to(full.device,non_blocking=H.is_pinned())
        full[...,start:start+128,:].mul_(strip)
        del strip
    axis_transform(full,-2,True);axis_transform(full,-1,True)
    if out_box is None:return full
    r0,r1,c0,c1=out_box
    return full[...,r0:r1,c0:c1].contiguous()
