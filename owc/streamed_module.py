"""Memory-bounded execution of the SAME shared-module wave operator.

Probe fields are independent. Reorder them plane-first in small groups, storing
boxed fields, plate transmissions and propagation kernels in host memory. Only
one propagation kernel and one plate occupy the GPU at a time. The unchanged
band-limited angular-spectrum primitive still performs every propagation. CPU
float64 kernel construction avoids GPU temporary peaks; results are checked
against the original GPU-kernel/reference execution before production use.
"""
import torch
from owc.propagate import transfer_function,propagate_segment


class StreamedModule:
    def __init__(self,module,group=16):
        if group<1:raise ValueError('positive host probe group required')
        self.module=module;self.group=group;self.device=module.device;self.pinned=self.device.type=='cuda'
        prepared=module.prepare();self.gaps=list(prepared.gaps);self.wavelength=prepared.wavelength
        self.plates=[]
        for plate in prepared.plates:
            value=plate.t.detach().to('cpu').contiguous()
            self.plates.append((value,plate.box))
        del prepared
        self.kernels=[]
        for distance in self.gaps:
            value=transfer_function(module.global_cfg.n,module.global_cfg.dx,distance,self.wavelength,module.global_cfg.band_limit,
                                    device='cpu',dtype=module.local.stack.cdtype)
            if self.pinned:value=value.pin_memory()
            self.kernels.append(value)
        module.stack.prop.clear_cache();module.local.stack.prop.clear_cache()
        if self.pinned:torch.cuda.empty_cache()
        # A fixed rounded capacity lets the pinned allocator reuse exactly two
        # buffers across different plate crops and across consecutive modules.
        height=max(box[1]-box[0] for _,box in self.plates);width=max(box[3]-box[2] for _,box in self.plates)
        capacity=((height+63)//64*64)*((width+63)//64*64)*self.group
        self.host_buffers=[torch.empty(capacity,dtype=module.local.stack.cdtype,device='cpu',pin_memory=self.pinned) for _ in range(2)]

    @torch.no_grad()
    def matrix_source(self,source,progress=None):
        m=self.module
        if source<0 or source>=m.count:raise ValueError('source outside module')
        result=torch.empty(m.count*m.M,m.N,dtype=m.local.stack.cdtype,device='cpu')
        r,c=m.positions[source];size=m.P*m.os;n=m.global_cfg.n
        for begin in range(0,m.N,self.group):
            end=min(m.N,begin+self.group);current=None;box=m.box
            for plane in range(len(self.gaps)):
                H=self.kernels[plane].to(self.device,non_blocking=self.pinned)
                last=plane==len(self.plates)
                if not last:
                    t,output_box=self.plates[plane];t=t.to(self.device,non_blocking=self.pinned)
                    h,w=output_box[1]-output_box[0],output_box[3]-output_box[2]
                    following=self.host_buffers[plane%2][:(end-begin)*h*w].view(end-begin,h,w)
                else:t=None;output_box=None;following=None
                for j,mode in enumerate(range(begin,end)):
                    if plane==0:
                        x=torch.zeros(1,m.N,device=self.device);x[0,mode]=1
                        local,_=m.local.encoder.forward_box(x)
                        u=torch.zeros(1,size,size,dtype=local.dtype,device=self.device);u[:,r:r+m.Ps,c:c+m.Ps]=local
                    else:u=current[j:j+1].to(self.device,non_blocking=self.pinned)
                    output=propagate_segment(u,H,n,box,output_box)
                    if not last:
                        output=output*t;following[j].copy_(output[0],non_blocking=False)
                    else:result[:,mode].copy_(m.read(output)[0].to('cpu'))
                    del u,output
                del current,H,t
                current=following;box=output_box
            if progress:progress(end,m.N)
        return result
