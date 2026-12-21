from copy import deepcopy
import numpy as np
import torch
from owc.candidate import BlockSettings,FrozenOpticalBlock
from owc.projection import TileProjection
from owc.module_assay import factory_records,patch_scores,clean_prediction
from owc.levers import relative_error


def test_assay_matches_serial_runtime_and_preserves_frozen_calibration():
    rng=np.random.default_rng(4);W=rng.normal(size=(128,128));W4=W+rng.normal(size=W.shape)*.03
    cal=rng.normal(size=(96,128));x=rng.normal(size=(32,128)).astype(np.float32)
    C=np.zeros((256,256),dtype=np.complex64)
    for i in range(4):
        r,c=i//2*64,i%2*64;C[i*64:(i+1)*64,i*64:(i+1)*64]=W[r:r+64,c:c+64]/100
    s=BlockSettings(input_bits=8,adc_bits=10,adc_clip_rms=16,photons=1000)
    records=factory_records(C,2,W,cal,np.ones(64),s);before=deepcopy(records)
    measured=patch_scores(C,2,W,W4,x,np.ones(64),records,s,repeats=1)
    blocks=[];boxes=[]
    for i,f in enumerate(records):
        r,c=i//2,i%2;blocks.append(FrozenOpticalBlock(C[i*64:(i+1)*64,i*64:(i+1)*64],np.ones(64),f,s,seed=234000+r*9+c));boxes.append((r*64,c*64,64,64))
    with torch.no_grad():y=TileProjection(blocks,boxes,128,128)(torch.from_numpy(x)).numpy()
    target=x.astype(float)@W.T;e4=relative_error(x.astype(float)@W4.T,target)
    assert abs(measured['full']['median_ratio']-relative_error(y,target)/e4)<1e-12
    assert records==before and measured['matched_core']==measured['full']
    assert clean_prediction(C,2,x,np.ones(64),records).shape==(32,128)


def test_only_active_route_and_own_receiver_contribute_to_serial_score():
    rng=np.random.default_rng(8);W=rng.normal(size=(128,128));cal=rng.normal(size=(80,128));x=rng.normal(size=(20,128))
    C=np.eye(256,dtype=np.complex64)*.05;s=BlockSettings(input_bits=0,adc_bits=0,photons=0,reference_jitter_rad=0)
    records=factory_records(C,2,W,cal,np.ones(64),s);a=patch_scores(C,2,W,W+.1,x,np.ones(64),records,s,repeats=1)
    C[:64,64:128]=.0001+0.0002j
    b=patch_scores(C,2,W,W+.1,x,np.ones(64),records,s,repeats=1)
    assert a==b
