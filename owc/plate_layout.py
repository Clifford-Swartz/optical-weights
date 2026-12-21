"""Rigid shared-plate errors expressed in the local coordinates of each tile."""
import numpy as np


def packed_centres(count=864,columns=30,spacing_pixels=128):
    if count<1 or columns<1 or spacing_pixels<=0:raise ValueError('positive layout dimensions required')
    rows=(count+columns-1)//columns
    i=np.arange(count);y=(i//columns-(rows-1)/2)*spacing_pixels;x=(i%columns-(columns-1)/2)*spacing_pixels
    return np.stack([y,x],axis=-1)


def modular_centres(count=864,side=4,spacing_pixels=128):
    """Coordinates relative to repeated square module centers, in tile-id order."""
    if count<1 or side<1 or spacing_pixels<=0:raise ValueError('positive module dimensions required')
    local=packed_centres(side*side,side,spacing_pixels)
    return local[np.arange(count)%(side*side)]


def local_sheet_shifts(centres_yx,global_shifts_yx,angles):
    """s_local = s_global + (R(theta)-I) centre, with physical CCW angles.

    The local inverse sampler R(-theta)(x-s_local) then exactly equals the
    inverse transform of the global sheet, expressed relative to the tile.
    No crosstalk, baffles or propagation between neighboring tiles is modeled.
    """
    centres=np.asarray(centres_yx,dtype=float);shifts=np.asarray(global_shifts_yx,dtype=float);theta=np.asarray(angles,dtype=float)
    if centres.ndim!=2 or centres.shape[1]!=2 or shifts.shape!=(len(theta),2):raise ValueError('incompatible layout transforms')
    cs=np.cos(theta)[None,:];sn=np.sin(theta)[None,:];y=centres[:,0,None];x=centres[:,1,None]
    dy=sn*x+(cs-1)*y;dx=(cs-1)*x-sn*y
    return shifts[None,:,:]+np.stack([dy,dx],axis=-1)
