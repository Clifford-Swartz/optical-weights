"""Phone-report section for the frozen C1 artifact and its independent audit."""
import base64
import html
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def candidate_section(root,out,plots,image,table):
    path=root/'configs/candidate_c1.json'
    audit_path=out/'candidate_c1_audit.json'
    if not path.exists() or not audit_path.exists():return ''
    config=json.loads(path.read_text());audit=json.loads(audit_path.read_text())
    if 'passes_prespecified_gate' not in audit:return ''
    model_path=out/'candidate_c1_model.json'
    model=json.loads(model_path.read_text()) if model_path.exists() else None
    masks=np.load(root/config['replicas'][0]['phase_mask'])
    F,axes=plt.subplots(1,4,figsize=(9.4,2.8),layout='constrained')
    for i,ax in enumerate(axes):
        ax.imshow(masks[i],vmin=-.5,vmax=15.5,cmap=plt.get_cmap('twilight_shifted',16),interpolation='nearest')
        ax.set_title(f'Plate {i+1}',fontsize=11);ax.set_xticks([]);ax.set_yticks([])
    F.suptitle('C1 / frozen 64×64 phase masks / 16 phase levels',fontsize=13)
    F.savefig(plots/'candidate-c1-masks.png');F.savefig(plots/'candidate-c1-masks.svg');plt.close(F)
    F,ax=plt.subplots(figsize=(6.4,4.7),layout='constrained')
    labels=['nominal','photon_stress','reference_jitter_stress','construction_stress']
    names=['C1 nominal','100 photons','0.10 rad jitter','Full construction errors']
    x=np.arange(4)
    for i,seed in enumerate([0,1,2]):
        selected=[next(r for r in audit['rows'] if r['compile_seed']==seed and r['condition']==label) for label in labels]
        ax.bar(x+(i-1)*.24,[r['p95_ratio'] for r in selected],width=.23,
               color=['#007e73','#365fc4','#bc5c00'][i],label='C1' if seed==0 else f'Replica {seed}')
    ax.axhline(1,color='#233332',ls='--',lw=1);ax.set_ylabel('Descriptive assembly p95 / INT4 error')
    ax.set_xticks(x,names,rotation=15,ha='right',fontsize=9);ax.set_title('Frozen candidate / fresh inputs and devices');ax.legend(fontsize=8)
    F.savefig(plots/'candidate-c1-audit.png');F.savefig(plots/'candidate-c1-audit.svg');plt.close(F)
    nominal=[r for r in audit['rows'] if r['condition']=='nominal']
    specs=[('Optical input / output','64 / 64 coherent signed-field modes; 8×8 layout'),
           ('Weight plates','4 passive phase plates; 64×64 features each; 16 phase levels'),
           ('Wavelength / phase-feature pitch','940 nm / 15.04 µm'),
           ('Active plate width / summed gaps','0.963 mm / 77.0 mm (five 15.40 mm gaps)'),
           ('Encoder / ADC','8 bits / 8 bits; ADC half-range fixed at 8× calibration RMS'),
           ('Operating point','1,000 mean detected signal photons / output on factory-calibration vectors'),
           ('Calibration','256 train vectors; one gain and ADC range per assembly, frozen during audit'),
           ('Construction hypothesis','±0.47 µm shift / axis; ±1.20 µm gaps; etch phase σ 0.025 rad; expected edge σ 0.376 µm'),
           ('Field / readout hypothesis','1% amplitude σ; 0.02 rad input phase and reference jitter σ; read noise σ 0.25 sqrt-photon')]
    rows=[(r['compile_seed'],r['condition'].replace('_',' '),f"{r['median_ratio']:.3f}",f"{r['p95_ratio']:.3f}",f"{100*r['fraction_matching_int4']:.1f}%") for r in audit['rows']]
    status='PASS' if audit['passes_prespecified_gate'] else 'FAIL'
    section=f'''<section id="candidate-c1"><h2>Candidate C1 — frozen and executable.</h2>
<p>One specified 64-channel optical block, compiled masks exported as integer phase levels, factory calibration, and an executable signed-field / homodyne readout pipeline. Primary compile seed 0 was fixed before fresh data; seeds 1 and 2 are replication checks.</p>
{table(['Candidate item','Specification'],specs)}
<div class="plots">{image('candidate-c1-masks','Actual exported C1 phase masks, not a conceptual texture. Sixteen phase states; material-dependent etch depths are not specified.')}</div>
<h3>Independent audit: {status}.</h3><p>{audit['fresh_vectors']:,} newly captured validation positions, disjoint from the 2,048 positions used in earlier studies. Three fixed compilations × 32 fresh simulated assemblies. Each assembly is tested with four dynamic-noise repeats; its score is the median of those repeats. Factory gains, photon normalization and ADC limits are frozen before audit inputs are scored.</p>
<div class="plots">{image('candidate-c1-audit','R ≤ 1 matches the same 64×64 block quantized to INT4. Device p95 and pass fractions are descriptive samples, not production-yield guarantees.')}</div>
{table(['Compile seed','Condition','Median R','Descriptive p95 R','Assemblies matching INT4'],rows)}
<p class="section-note">The nominal acceptance rule was fixed in candidate_c1.json before fresh capture: median and descriptive p95 R ≤ 1 for every compile seed. The three deliberately adverse conditions are controls, not alternative candidate settings. The audit does not tune or recompile the masks.</p>'''
    if model and len(model['rows'])==3:
        section+=f'''<h3>Language-model integration.</h3><p>C1 replaces one 64×64 tile in SmolLM2 layer 15 q_proj. That is 1.235% of this one projection’s weights; its remaining matrix entries and the rest of the model run digitally. The complement zeros the optical tile before summing its output, so no weight contribution is counted twice. This verifies integration and reports quality impact; it does not establish a fully optical projection or decoder layer.</p>
{table(['Model path','Perplexity','ΔPPL','Predicted test tokens'],[(r['name'],f"{r['ppl']:.6f}",f"{r['delta_ppl']:.6f}",f"{r['predicted_tokens']:,}") for r in model['rows']])}'''
    downloads=[]
    archive=root/'artifacts/candidate-c1.zip'
    if archive.exists():downloads.append('<a href="data:application/zip;base64,'+base64.b64encode(archive.read_bytes()).decode()+'" download="candidate-c1.zip">Download runnable C1 package</a>')
    for name in ['candidate.json','target_matrix.npy','phase_levels_seed0.npy','factory_calibration.json','assembled_device.npz']:
        artifact=root/'artifacts/candidate-c1'/name
        if artifact.exists():
            kind='application/json' if name.endswith('.json') else 'application/octet-stream'
            downloads.append('<a href="data:'+kind+';base64,'+base64.b64encode(artifact.read_bytes()).decode()+'" download="c1-'+name+'">'+html.escape(name)+'</a>')
    section+='<h3>Run or inspect C1.</h3><pre>./scripts/wsl env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python scripts/candidate_c1.py --stage all\n./scripts/wsl python scripts/check_candidate_c1.py</pre><div class="downloads">'+''.join(downloads)+'</div><p class="section-note">C1 assumes a coherent signed-field encoder, variable physical input normalization and a strong-LO homodyne receiver. Switching, bandwidth, saturation, wall energy and plate thickness are not characterized here. No hardware clock rate is assigned.</p></section>'
    return section
