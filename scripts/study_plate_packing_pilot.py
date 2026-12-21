"""Shared-sheet alignment pilot on 21 frozen masks, with isolated local paths.

This is not joint propagation through a packed plate. It isolates the local
coordinate displacement induced by rotating a large sheet about its center.
Neighbor crosstalk, baffles and real steering geometry remain unmodeled.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from owc.plate_layout import packed_centres,modular_centres,local_sheet_shifts
from owc.candidate import BlockSettings,FrozenOpticalBlock,factory_calibration
from owc.config import OpticsConfig,NoiseConfig
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator
from owc.layer_tiles import INPUT_KEYS
from owc.baselines import quantize_rtn
from owc.levers import relative_error
from compile_decoder_tiles import load_inputs

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    torch.set_num_threads(2);weights,acts=load_inputs();pilot=json.loads((OUT/'layer_compiler_pilot.json').read_text())
    run=ROOT/'runs/_decoder_tiles'/pilot['experiment_key'];dest=ROOT/'runs/_plate_packing'/pilot['experiment_key'];dest.mkdir(parents=True,exist_ok=True)
    c1=json.loads((ROOT/'configs/candidate_c1.json').read_text());cfg=OpticsConfig(**c1['optics']);noise=NoiseConfig(**c1['nominal_construction_noise'])
    system=OpticalSystem(cfg,N=64,M=64,device='cuda');common=sample_draw(noise,system,make_generator(116000))
    rng=np.random.default_rng(114000);enc=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    io=replace(BlockSettings(),adc_bits=10,adc_clip_rms=16);clean=BlockSettings(input_bits=0,adc_bits=0,photons=0,reference_jitter_rad=0,read_noise=0)
    sources=[Path(__file__),ROOT/'owc/plate_layout.py',ROOT/'scripts/compile_decoder_tiles.py',ROOT/'owc/system.py',ROOT/'owc/noise.py',
             ROOT/'owc/config.py',ROOT/'owc/candidate.py',ROOT/'owc/baselines.py',ROOT/'owc/levers.py',OUT/'layer_compiler_pilot.json']
    result=dict(evidence='training_tune_only_shared_sheet_coordinate_pilot',compiled_masks=21,
                layout=dict(columns=30,rows=29,tile_centre_spacing_phase_pixels=128,active_region_width_mm=cfg.P*cfg.pitch*1000,
                            sheet_width_mm=30*128*cfg.pitch*1000,sheet_height_mm=29*128*cfg.pitch*1000),
                scope='Independent local propagation with shared rigid transforms; no inter-tile optical crosstalk or whole-layer claim',
                factory_calibration=[2304,4352],tune=[2048,2304],rows=[],hardware_measurements=0)
    cases=[(30,b) for b in [0.,.005,.01,.025,.05,.25]]+[(side,.25) for side in [2,4,8]]
    result['case_summaries']=[]
    for side,bound in cases:
        centres=packed_centres() if side==30 else modular_centres(side=side)
        angles=common.rotations.cpu().numpy()*(bound/.25)
        shifts=local_sheet_shifts(centres,common.shifts.cpu().numpy(),angles)
        for t in pilot['tiles']:
            i,n,r,c=t['id'],t['name'],t['row'],t['col'];phase=run/f'phase_tile{i}.npy';sources.append(phase)
            path=dest/f'C_side{side}_bound{bound}_tile{i}.npy'
            if path.exists():C=np.load(path)
            else:
                with torch.no_grad():system.stack.phases.copy_(torch.from_numpy(np.load(phase)).to('cuda'))
                draw=sample_draw(noise,system,make_generator(116000+i))
                draw=replace(draw,level_offsets=common.level_offsets,wavelength=common.wavelength,gap_scale=common.gap_scale,
                             rotations=torch.as_tensor(angles,dtype=draw.rotations.dtype,device=draw.rotations.device),
                             shifts=torch.as_tensor(shifts[i],dtype=draw.shifts.dtype,device=draw.shifts.device))
                with torch.no_grad():C=system.effective_matrix(draw,complex=True,chunk=8).cpu().numpy()
                np.save(path,C)
            sources.append(path);W=weights[n];wt=W[r:r+64,c:c+64].double().numpy();key=INPUT_KEYS[n];X=acts[key]
            cal=X[2304:4352,c:c+64].double().numpy();x=X[2048:2304,c:c+64];target=x.double().numpy()@wt.T
            w4=quantize_rtn(W,4,group_size=128)[r:r+64,c:c+64].double().numpy();e4=relative_error(x.double().numpy()@w4.T,target)
            row=dict(module_side_tiles=side,rotation_bound_mrad=bound,tile_id=i,name=n,tile_centre_yx_mm=(centres[i]*cfg.pitch*1000).tolist(),
                     largest_local_shift_axis_um=float(np.max(np.abs(shifts[i]))*cfg.pitch*1e6))
            for label,settings,encoder in [('construction',clean,np.ones(64)),('receiver10',io,enc)]:
                factory=factory_calibration(C,encoder,cal,cal@wt.T,settings)
                block=FrozenOpticalBlock(C,encoder,factory,settings,seed=175000+i)
                with torch.no_grad():row[label+'_ratio']=relative_error(block(x).double().numpy(),target)/e4
            result['rows'].append(row)
        points=[r for r in result['rows'] if r['rotation_bound_mrad']==bound and r['module_side_tiles']==side]
        summary=dict(module_side_tiles=side,rotation_bound_mrad=bound,median_receiver_ratio=float(np.median([r['receiver10_ratio'] for r in points])),
                     maximum_receiver_ratio=max(r['receiver10_ratio'] for r in points),local_passes=sum(r['receiver10_ratio']<=1 for r in points),
                     largest_layout_shift_axis_um=float(np.max(np.abs(shifts))*cfg.pitch*1e6))
        result['case_summaries'].append(summary);print('PACKING',json.dumps(summary),flush=True)
    sources += [ROOT/f'data/matrices/smollm2/L15_{n}.pt' for n in weights]
    sources += [ROOT/f'data/acts/smollm2/L15_{k}_train.pt' for k in acts]
    result['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in set(sources)}
    (OUT/'layer_packing_pilot.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
