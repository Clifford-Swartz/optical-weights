"""Verify the frozen C1 package, independent positions and exported wave closure."""
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from models.extract import sample_positions
from owc.config import OpticsConfig,NoiseConfig
from owc.system import OpticalSystem,level_indices
from owc.noise import sample_draw,make_generator
from owc.candidate import BlockSettings,factory_calibration

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers';BUNDLE=ROOT/'artifacts/candidate-c1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2);config_path=ROOT/'configs/candidate_c1.json';config=json.loads(config_path.read_text())
    assert config==json.loads((BUNDLE/'candidate.json').read_text()),'candidate bundle differs from config'
    for name,digest in config['source_sha256'].items():assert sha(ROOT/name)==digest,'frozen source changed: '+name
    audit=json.loads((OUT/'candidate_c1_audit.json').read_text());model=json.loads((OUT/'candidate_c1_model.json').read_text())
    assert audit['config_sha256']==model['config_sha256']==sha(config_path)
    for name,digest in audit['source_sha256'].items():assert sha(ROOT/name)==digest
    fresh=torch.load(ROOT/'data/candidates/c1_fresh_validation.pt',map_location='cpu',weights_only=False)
    assert fresh['meta']['candidate_sha256']==sha(config_path)
    meta=torch.load(ROOT/'data/acts/smollm2/L15_attn_in_eval.pt',map_location='cpu',weights_only=False)['meta']
    old=sample_positions(meta['n_positions'],2048,meta['sample_seed'])
    positions=fresh['positions'].tolist()
    assert len(positions)==len(set(positions))==4096 and not set(positions)&set(old.tolist())
    rows=audit['rows'];assert len(rows)==12
    assert {(r['compile_seed'],r['condition']) for r in rows}=={(s,c) for s in [0,1,2] for c in ['nominal','photon_stress','reference_jitter_stress','construction_stress']}
    for r in rows:
        ratios=np.array(r['device_ratios']);assert len(ratios)==r['n']==32
        assert np.isclose(np.quantile(ratios,.95),r['p95_ratio'],atol=1e-12,rtol=0)
    nominal=[r for r in rows if r['condition']=='nominal']
    assert audit['passes_prespecified_gate']==all(r['median_ratio']<=1 and r['p95_ratio']<=1 for r in nominal)
    # Compare the executable exported phase levels against the source checkpoint.
    primary=config['replicas'][0];state=torch.load(ROOT/primary['checkpoint'],map_location='cpu',weights_only=False)['system']
    levels=np.load(ROOT/primary['phase_mask'])
    assert levels.shape==(4,64,64) and levels.dtype==np.uint8 and levels.max()<16
    assert np.array_equal(levels,level_indices(state['stack.phases'],16).numpy())
    system=OpticalSystem(OpticsConfig(**config['optics']),N=64,M=64,device='cuda')
    system.load_state_dict(state,strict=True);system.set_quant_beta(1.)
    draw=sample_draw(NoiseConfig(**config['nominal_construction_noise']),system,make_generator(config['audit']['device_seed_start']))
    with torch.no_grad():reference=system.effective_matrix(draw,complex=True,chunk=8).cpu().numpy()
    device=np.load(BUNDLE/'assembled_device.npz');actual=device['C']
    discrepancy=float(np.linalg.norm(actual-reference)/np.linalg.norm(reference))
    assert discrepancy<1e-5,'exported masks do not reproduce source optics'
    w=np.load(BUNDLE/'target_matrix.npy');cal=np.load(BUNDLE/'calibration_X.npy')
    factory=json.loads((BUNDLE/'factory_calibration.json').read_text())
    expected=factory_calibration(actual,device['encoder_gain'],cal,cal.astype(float)@w.astype(float).T,BlockSettings(**config['readout']))
    for name in ['gain','adc_limit','photon_alpha','eta_mode']:
        assert np.isclose(expected[name],factory[name],atol=1e-12,rtol=0),'factory-calibration mismatch'
    assert len(model['rows'])==3 and all(r['predicted_tokens']==303831 for r in model['rows'])
    result=dict(candidate='C1',passes_prespecified_gate=audit['passes_prespecified_gate'],
                frozen_sources_verified=len(config['source_sha256']),fresh_positions_disjoint=True,
                fresh_positions=4096,fresh_assemblies_per_compile=32,compile_replicas=3,
                phase_masks_match_checkpoint=True,exported_transfer_relative_error=discrepancy,
                factory_calibration_round_trip=True,model_predicted_tokens=303831,
                model_scope='One 64x64 tile, 1.235% of one q_proj matrix; remainder digital.',
                hardware_measurements=0,created_utc=datetime.now(timezone.utc).isoformat(),
                source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),config_path,OUT/'candidate_c1_audit.json',OUT/'candidate_c1_model.json']})
    (OUT/'candidate_c1_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
