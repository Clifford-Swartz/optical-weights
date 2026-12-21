from dataclasses import replace
import numpy as np
import torch
from owc.config import OpticsConfig,NoiseConfig
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator
from owc.shared_module import SharedPlateModule
from owc.streamed_module import StreamedModule


def test_host_staging_matches_joint_reference_with_fabrication_and_sheet_pose():
    cfg=OpticsConfig(P=8,K=2,oversample=2,pad_factor=2,pitch_wl=8,levels=8,encoding='signed')
    ref=OpticalSystem(cfg,N=4,M=4,device='cpu');noise=NoiseConfig(etch_sigma=.02,level_offset=.01,shift_px=.1,rotation_mrad=.5,gap_rel=.001,edge_rounding=.02)
    sheet=sample_draw(noise,ref,make_generator(4));draws=[sample_draw(noise,ref,make_generator(20+i)) for i in range(4)]
    phases=np.random.default_rng(7).uniform(-np.pi,np.pi,(4,2,8,8))
    module=SharedPlateModule(cfg,phases,draws,sheet,gap_pixels=4,N=4,M=4,device='cpu')
    expected=module.matrix(chunk=1).numpy();stream=StreamedModule(module,group=3)
    actual=np.concatenate([stream.matrix_source(i).numpy() for i in range(4)],axis=1)
    assert np.max(abs(actual-expected))<1e-7
