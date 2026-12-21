"""Projection assembly with a calibrated readout on EVERY optical tile.

The accumulation is digital float32. No post-sum detector or fitted global gain
is permitted. A shared encoder can be represented by repeated static gains in
each tile's input slice. This module does not assume a physical optical router.
"""
import math
import torch
from torch import nn


class TileProjection(nn.Module):
    def __init__(self,blocks,boxes,n_in,n_out):
        super().__init__();self.blocks=nn.ModuleList(blocks);self.boxes=list(boxes)
        self.n_in=int(n_in);self.n_out=int(n_out)
        if len(blocks)!=len(boxes) or not blocks:raise ValueError('one block per box required')
        coverage=torch.zeros(n_out,n_in,dtype=torch.int16)
        for block,(row,col,m,n) in zip(blocks,boxes):
            if row<0 or col<0 or row+m>n_out or col+n>n_in or tuple(block.C.shape)!=(m,n):raise ValueError('invalid optical tile')
            coverage[row:row+m,col:col+n]+=1
        if not torch.all(coverage==1):raise ValueError('tiles must cover the matrix exactly once')

    def forward(self,x):
        if x.shape[-1]!=self.n_in:raise ValueError('wrong input width')
        y=torch.zeros((*x.shape[:-1],self.n_out),device=x.device,dtype=torch.float32)
        for block,(row,col,m,n) in zip(self.blocks,self.boxes):
            y[...,row:row+m]+=block(x[...,col:col+n]).float()
        return y.to(x.dtype)


def resources(n=576,tile=64,plates=4,pitch=15.04e-6,wavelength=940e-9):
    if n<=0 or tile<=0 or n%tile:raise ValueError('positive divisible matrix and tile widths required')
    groups=n//tile;tiles=groups**2
    return dict(matrix_width=n,tile_width=tile,input_groups=groups,output_groups=groups,
                tile_evaluations=tiles,plate_regions=plates*tiles,
                total_phase_features=plates*n*n,plate_region_width_mm=tile*pitch*1e3,
                summed_gaps_mm=(plates+1)*tile*pitch**2/wavelength*1e3,
                scalar_detector_results=tiles*tile,digital_additions=n*(groups-1),
                encoder_values_without_broadcast=tiles*tile,
                unique_encoder_values_with_full_same_input_broadcast=n,
                one_readout_bank_cycles=tiles,matched_group_broadcast_cycles=groups)
