from dataclasses import replace
import numpy as np
import pytest
import torch
from owc.config import OpticsConfig
from owc.system import OpticalSystem
from owc.tile_array import JointTileArray


def test_single_region_joint_path_matches_original_complex_transfer():
    cfg=OpticsConfig(P=8,K=2,oversample=2,pad_factor=2,levels=16,pitch_wl=16)
    reference=OpticalSystem(cfg,N=4,M=4,device='cpu');phase=reference.stack.phases.detach().numpy()[None]
    joint=JointTileArray(cfg,phase,N=4,M=4)
    torch.testing.assert_close(joint.matrix(chunk=2),reference.effective_matrix(complex=True,chunk=2),atol=2e-7,rtol=2e-6)


def test_empty_neighbor_regions_do_not_add_a_digital_coupling_term():
    cfg=OpticsConfig(P=8,K=2,oversample=2,pad_factor=2,levels=16,pitch_wl=16)
    phases=np.zeros((4,2,8,8),dtype=np.float32);array=JointTileArray(cfg,phases,gap_pixels=8,N=4,M=4)
    full=array.matrix(chunk=4);single=array.matrix(present=[0],input_tiles=[0],chunk=4)
    # Opening neighboring apertures genuinely changes the propagated transfer.
    assert float((full[:4,:4]-single[:4,:4]).abs().max())>1e-5
    assert torch.linalg.svdvals(full)[0]<=1.0001
    assert not torch.count_nonzero(single[:,4:])
    with pytest.raises(ValueError):JointTileArray(cfg,phases[:3],N=4,M=4)
