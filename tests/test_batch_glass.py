from dataclasses import replace
import pytest
import torch
from owc.config import OpticsConfig,NoiseConfig
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator
from owc.batch_glass import BatchGlass


@pytest.mark.parametrize('oversample',[2,4])
def test_batched_training_matches_reference_wave_solver_and_phase_gradient(oversample):
    cfg=OpticsConfig(P=8,K=2,oversample=oversample,pitch_wl=16,levels=16)
    batch=BatchGlass(cfg,2,N=4,M=4,device='cpu',seed=5)
    noise=NoiseConfig(etch_sigma=.02,level_offset=.02,shift_px=.08,rotation_mrad=1,gap_rel=.001,wavelength_drift=1e-10,edge_rounding=.025)
    references=[];draws=[]
    for i in range(2):
        ref=OpticalSystem(cfg,N=4,M=4,device='cpu')
        with torch.no_grad():ref.stack.phases.copy_(batch.phases[i])
        references.append(ref);draws.append(sample_draw(noise,ref,make_generator(40+i)))
    # Use the same shared wavelength and level-offset process across both tiles.
    draws=[replace(d,wavelength=draws[0].wavelength,level_offsets=draws[0].level_offsets) for d in draws]
    perturb=dict(phase_noise=torch.stack([d.phase_noise for d in draws]),
                 level_offsets=draws[0].level_offsets.float(),shifts=torch.stack([d.shifts for d in draws]).float(),
                 rotations=torch.stack([d.rotations for d in draws]).float(),gap_scale=torch.stack([d.gap_scale for d in draws]).float(),
                 wavelength=draws[0].wavelength,edge_sigma=.025)
    x=torch.randn(2,3,4,generator=torch.Generator().manual_seed(7))
    actual=batch(x,perturb);expected=torch.stack([ref(x[i],draws[i],return_complex=True) for i,ref in enumerate(references)])
    torch.testing.assert_close(actual,expected,atol=3e-5,rtol=3e-4)
    actual.real.square().sum().backward();expected.real.square().sum().backward()
    for i,ref in enumerate(references):torch.testing.assert_close(batch.phases.grad[i],ref.stack.phases.grad,atol=3e-5,rtol=2e-3)
