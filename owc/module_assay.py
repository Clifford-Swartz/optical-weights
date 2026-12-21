"""Frozen per-route calibration and serial readout scores for shared modules."""
from dataclasses import asdict
import numpy as np
import torch
from .candidate import BlockSettings,FrozenOpticalBlock,factory_calibration
from .levers import relative_error


def factory_records(C,side,W,cal,encoder,settings):
    records=[]
    for i in range(side*side):
        r,c=i//side*64,i%side*64;cm=C[i*64:(i+1)*64,i*64:(i+1)*64]
        wt=W[r:r+64,c:c+64];x=cal[:,c:c+64]
        records.append(factory_calibration(cm,encoder,x,x@wt.T,settings))
    return records


def patch_scores(C,side,W,W4,x,encoder,records,settings,assembly=0,repeats=4):
    """All metrics reuse the same per-tile noisy outputs for a given repetition."""
    D=side*64;inputs=torch.as_tensor(x[:,:D],dtype=torch.float32);x64=inputs.double().numpy()
    regions=[('full',list(range(side)),list(range(side)))]
    if side==4:
        regions += [('matched_core',[0,1],[0,1]),('top_right',[0,1],[2,3]),('bottom_left',[2,3],[0,1]),('bottom_right',[2,3],[2,3])]
    else:regions += [('matched_core',[0,1],[0,1])]
    info={}
    for name,rows,cols in regions:
        ri=np.concatenate([np.arange(r*64,(r+1)*64) for r in rows]);ci=np.concatenate([np.arange(c*64,(c+1)*64) for c in cols])
        target=x64[:,ci]@W[np.ix_(ri,ci)].T
        reference=x64[:,ci]@W4[np.ix_(ri,ci)].T
        info[name]=dict(rows=rows,cols=cols,target=target,int4_error=relative_error(reference,target),ratios=[])
    for repeat in range(repeats):
        ys=[]
        for i,record in enumerate(records):
            r,c=i//side,i%side;global_id=r*9+c
            block=FrozenOpticalBlock(C[i*64:(i+1)*64,i*64:(i+1)*64],encoder,record,settings,
                                     seed=234000+assembly*10000+repeat*1000000+global_id)
            with torch.no_grad():ys.append(block(inputs[:,c*64:(c+1)*64]).numpy())
        for name,v in info.items():
            prediction=np.concatenate([sum(ys[r*side+c] for c in v['cols']) for r in v['rows']],axis=1)
            v['ratios'].append(relative_error(prediction,v['target'])/v['int4_error'])
    result={}
    for name,v in info.items():
        median=float(np.median(v['ratios']))
        result[name]=dict(int4_error=v['int4_error'],dynamic_repeat_ratios=v['ratios'],median_ratio=median,passes=median<=1)
    return result


def clean_prediction(C,side,x,encoder,records):
    """Encoded, calibrated real output, before stochastic readout and ADC."""
    from .candidate import encode
    D=side*64;prediction=np.zeros((len(x),D),dtype=np.float64)
    for i,record in enumerate(records):
        r,c=i//side,i%side;z=encode(torch.as_tensor(x[:,c*64:(c+1)*64],dtype=torch.float64),record['settings']['input_bits']).numpy()*encoder
        mode=z@C[i*64:(i+1)*64,i*64:(i+1)*64].T
        prediction[:,r*64:(r+1)*64]+=mode.real*record['gain']
    return prediction
