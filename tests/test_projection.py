import numpy as np
import pytest
import torch
from owc.candidate import BlockSettings,FrozenOpticalBlock,factory_calibration
from owc.projection import TileProjection,resources


def test_exact_tile_readouts_assemble_a_full_projection_without_global_refitting():
    rng=np.random.default_rng(5);w=rng.normal(size=(6,6)).astype(np.float32);cal=rng.normal(size=(100,6))
    s=BlockSettings(input_bits=0,adc_bits=0,photons=0,reference_jitter_rad=0,read_noise=0)
    blocks=[];boxes=[]
    for r in range(0,6,2):
        for c in range(0,6,2):
            wt=w[r:r+2,c:c+2];C=wt/4;factory=factory_calibration(C,np.ones(2),cal[:,c:c+2],cal[:,c:c+2]@wt.T,s)
            blocks.append(FrozenOpticalBlock(C,np.ones(2),factory,s));boxes.append((r,c,2,2))
    projection=TileProjection(blocks,boxes,6,6);x=torch.from_numpy(rng.normal(size=(3,17,6)).astype(np.float32))
    torch.testing.assert_close(projection(x),x@torch.from_numpy(w).T,atol=2e-6,rtol=2e-6)


def test_independent_readout_noise_is_summed_before_output_is_scored():
    s=BlockSettings(input_bits=0,adc_bits=0,photons=1000,reference_jitter_rad=0,read_noise=.25)
    C=np.ones((1,1))*.5;cal=factory_calibration(C,[1.],np.ones((32,1)),np.ones((32,1)),s)
    blocks=[FrozenOpticalBlock(C,[1.],cal,s,seed=seed) for seed in [2,3]]
    # One output row receiving two input tiles. Variances add independently.
    p=TileProjection(blocks,[(0,0,1,1),(0,1,1,1)],2,1)
    with torch.no_grad():y=p(torch.zeros(80000,2))
    expected=2*(.25+.25**2)/cal['photon_alpha']**2*cal['gain']**2
    assert float(y.var())==pytest.approx(expected,rel=.025)


def test_projection_rejects_missing_or_overlapping_weight_regions():
    s=BlockSettings(input_bits=0,adc_bits=0,photons=0,reference_jitter_rad=0)
    b=FrozenOpticalBlock([[1.]],[1.],{'gain':1},s)
    with pytest.raises(ValueError):TileProjection([b],[(0,0,1,1)],2,1)
    with pytest.raises(ValueError):TileProjection([b,b],[(0,0,1,1),(0,0,1,1)],1,1)


def test_full_projection_resource_counts_include_all_readouts_and_additions():
    small=resources();large=resources(tile=576)
    assert small['tile_evaluations']==81 and small['scalar_detector_results']==5184
    assert small['digital_additions']==4608 and small['plate_regions']==324
    assert large['tile_evaluations']==1 and large['scalar_detector_results']==576
    assert large['digital_additions']==0 and large['plate_regions']==4
    assert small['total_phase_features']==large['total_phase_features']
    assert large['summed_gaps_mm']==pytest.approx(9*small['summed_gaps_mm'])
