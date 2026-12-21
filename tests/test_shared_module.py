from dataclasses import replace
import math
import numpy as np
import pytest
import torch
from owc.config import OpticsConfig,NoiseConfig
from owc.system import OpticalSystem,DeviceDraw
from owc.noise import sample_draw,make_generator
from owc.tile_array import JointTileArray
from owc.shared_module import SharedPlateModule,internal_plate_drift,reference_path_phase


def test_one_region_matches_original_with_shared_pose_and_fabrication():
    cfg=OpticsConfig(P=8,K=2,oversample=2,pad_factor=2,levels=16,pitch_wl=16)
    ref=OpticalSystem(cfg,N=4,M=4,device='cpu');phase=ref.stack.phases.detach().numpy()[None]
    noise=NoiseConfig(etch_sigma=.02,level_offset=.02,shift_px=.04,rotation_mrad=.3,gap_rel=.001,wavelength_drift=5e-11,edge_rounding=.025)
    sheet=sample_draw(noise,ref,make_generator(4));fab=sample_draw(noise,ref,make_generator(5))
    combined=replace(fab,shifts=sheet.shifts,rotations=sheet.rotations,gap_scale=sheet.gap_scale,level_offsets=sheet.level_offsets,wavelength=sheet.wavelength)
    module=SharedPlateModule(cfg,phase,[fab],sheet,N=4,M=4)
    torch.testing.assert_close(module.matrix(chunk=2),ref.effective_matrix(combined,complex=True,chunk=2),atol=2e-7,rtol=3e-6)


def test_joint_readout_and_unmoved_plate_match_frozen_array_solver():
    cfg=OpticsConfig(P=8,K=2,oversample=2,pad_factor=2,levels=16,pitch_wl=16)
    phases=np.random.default_rng(2).uniform(0,2*np.pi,(4,2,8,8)).astype(np.float32)
    old=JointTileArray(cfg,phases,gap_pixels=8,N=4,M=4)
    new=SharedPlateModule(cfg,phases,gap_pixels=8,N=4,M=4)
    actual=new.matrix(chunk=4);expected=old.matrix(chunk=4)
    torch.testing.assert_close(actual,expected,atol=2e-7,rtol=3e-6)
    assert torch.linalg.svdvals(actual)[0]<=1.0001


def test_whole_sheet_rotation_moves_apertures_and_preserves_gap_pattern():
    cfg=OpticsConfig(P=8,K=1,oversample=2,pad_factor=2,levels=16,pitch_wl=16)
    phases=np.zeros((4,1,8,8),dtype=np.float32);phases[0]+=.4
    module=SharedPlateModule(cfg,phases,gap_pixels=8,N=4,M=4)
    base=module.prepare().plates[0];moved=module.prepare(geometry=DeviceDraw(rotations=torch.tensor([math.pi/2],dtype=torch.float64))).plates[0]
    full0=module.stack._embed(base.t,base.box);full1=module.stack._embed(moved.t,moved.box)
    torch.testing.assert_close(full1,torch.rot90(full0,-1,(-2,-1)),atol=2e-6,rtol=2e-6)
    assert moved.r0<base.r0 and moved.r1>base.r1


def test_internal_z_motion_preserves_total_path_and_reference_sign():
    gaps=[.01,.02,.03];base=DeviceDraw(gap_scale=torch.tensor([1.001,.999,1.002]))
    drift=internal_plate_drift(base,[[.01,.02],[.03,.04]],[.001,-.001],[1e-6,-2e-6],gaps)
    assert sum(g*float(s) for g,s in zip(gaps,drift.gap_scale))==pytest.approx(sum(g*float(s) for g,s in zip(gaps,base.gap_scale)),abs=1e-15)
    assert reference_path_phase(940e-9/4,940e-9)==pytest.approx(-1j,abs=1e-15)
    with pytest.raises(ValueError):internal_plate_drift(base,[[0,0]]*2,[0,0],[1.,0.],gaps)
