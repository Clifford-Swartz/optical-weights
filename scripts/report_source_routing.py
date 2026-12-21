"""R1 source/routing sensitivity evidence for the existing phone report."""
import html
import json
import math
import numpy as np
import matplotlib.pyplot as plt


def source_routing_section(root,out,plots,image,table):
    path=out/'source_routing_r1_summary.json'
    if not path.exists():return ''
    data=json.loads(path.read_text());protocol=json.loads((root/'configs/source_routing_r1.json').read_text())
    b=data['baseline'];complete=data['complete'];count=data.get('total_assessments_including_joint',data['assessment_count'])
    result='<section id="source-routing"><h2>Source and routing: pay for the photons.</h2>'
    result+=f'<div class="note"><strong>{"Sensitivity campaign complete" if complete else "Preliminary sensitivity results"}.</strong> {count:,} module/condition assessments; eight frozen 4×4 M1 constructions, four dynamic readout repetitions each. This is a software tolerance study. No particular source or router has been qualified.</div>'
    result+='<p>One 64-mode carrier bank is shared by sixteen routes, with one selected 64-mode receiver. The primary source encodes x/absmax(x) into a bounded signed field. Electronics restore absmax after homodyne readout and ADC. The same carrier setting serves all routes; it is set once from pooled training data and never increased to replace photons lost in routing.</p>'
    result+=f'<p>The ideal steady fixed-carrier source gives matched-core R = {b["core_min"]:.3f}–{b["core_max"]:.3f}; worst complete-patch R = {b["full_max"]:.3f}. The reference limit is R ≤ 1 for both metrics in every sampled assembly. One thousand detected photons is a pooled factory-training mean, not a per-route guarantee: held-out route means span {b["minimum_route_detected_photons"]:.0f}–{b["maximum_route_detected_photons"]:.0f} photons.</p>'
    result+='<h3>Input coding is a component specification.</h3>'
    result+=table(['Drive quantization','Worst core R','Worst full-patch R','All eight sampled assemblies'],[
        (f'{r["bits"]}-bit '+('field amplitude' if r['quantization']=='field' else 'power + sign'),f'{r["core_max"]:.3f}',f'{r["full_max"]:.3f}','PASS' if r['all_sampled_pass'] else 'FAIL') for r in data['coding']])
    result+='<p class="section-note">Signed field codes are approximately uniform in electric-field amplitude. Power codes use a square-root field map and are a different test, even at the same command precision. Bias, residual transfer distortion and sign phase are separate errors. These tests retain the original 8-bit training calibration.</p>'
    scaled=data.get('scaled_control')
    if scaled:
        peak=max(r['scaled_training_carrier_peak_power_over_mean'] for r in data['factory'])
        result+=f'<p>A comparison source scales optical field with each vector using one global training RMS absmax. At the same pooled mean unmodulated training-carrier budget its worst core R is {scaled["core_max"]:.3f}, with {scaled["mean_detected_photons"]:.0f} mean held-out photons per mode. Its training peak carrier demand is {peak:.1f}× its mean. This is one global-scaling control; it does not rule out route-dependent scaling, different source allocation or a different activation distribution.</p>'
    result+='<h3>One impairment at a time.</h3><p>Known steady routing insertion loss is compensated electronically using its training calibration. Carrier power and physical ADC range remain fixed. All other axes represent residual errors after the nominal factory calibration; gains, photon normalization and ADC settings stay frozen.</p>'
    labels={'loss_db':'Known insertion loss (dB)','phase_rad':'Residual route/reference phase (rad)','additional_jitter_rad':'Additional phase jitter σ (rad)',
        'amplitude_sigma':'Channel amplitude redistribution σ','channel_phase_sigma':'Channel phase σ (rad)','gamma':'Residual amplitude exponent γ (ideal 1)',
        'bias_rad':'Interferometric bias (rad)','chirp_rad':'Code-phase coefficient (rad)','sign_phase_rad':'Negative-code phase error (rad)','leakage_power':'Total unintended-route power fraction'}
    entries=[]
    def fmt(v):return 'not bracketed' if v is None else f'{v:g}'
    for axis,label in labels.items():
        br=data['brackets'][axis];neg=br['negative'];pos=br['positive'];origin=1 if axis=='gamma' else 0
        if any(r['value']<origin for r in data['axes'][axis]):
            passed=f'{fmt(neg["last_contiguous_tested_pass"])} to {fmt(pos["last_contiguous_tested_pass"])}'
            failed=f'{fmt(neg["first_tested_failure"])} / {fmt(pos["first_tested_failure"])}'
        else:passed=fmt(pos['last_contiguous_tested_pass']);failed=fmt(pos['first_tested_failure'])
        entries.append((label,passed,failed))
    result+=table(['Axis','Contiguous tested passing endpoint(s)','First sampled failure(s)'],entries)
    result+='<p class="section-note">Endpoints are discrete tested values, not interpolated tolerances. Positive-only axes do not establish a negative-side bound. Descriptive maxima across eight constructions are not production-yield or rare-event guarantees. Independent passing endpoints cannot be combined into a joint specification.</p>'
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.8),layout='constrained')
    for ax,axis,title in zip(axes,['loss_db','phase_rad'],['Fixed carrier, calibrated insertion loss','Post-calibration phase offset']):
        rows=data['axes'][axis];ax.plot([r['value'] for r in rows],[r['core_max'] for r in rows],'-o',label='Worst core R',color='#007e73',ms=4)
        ax.plot([r['value'] for r in rows],[r['full_max'] for r in rows],'-s',label='Worst full-patch R',color='#bc5c00',ms=3)
        ax.axhline(1,color='#233332',ls='--');ax.set_xlabel(labels[axis]);ax.set_ylabel('Error / matched INT4 error');ax.set_title(title);ax.legend(fontsize=8)
    fig.savefig(plots/'r1-loss-phase.png');fig.savefig(plots/'r1-loss-phase.svg');plt.close(fig)
    result+='<div class="plots">'+image('r1-loss-phase','Each point includes all eight assemblies and four dynamic readout repeats. Routing loss lowers signal photons; digital gain restores amplitude and amplifies the remaining noise.')+'</div>'
    grid=[r for r in data.get('joint_grid',[]) if r['kind']=='grid']
    if grid:
        xs=sorted({r['specification']['loss_db'] for r in grid});ys=sorted({r['specification']['phase_rad'] for r in grid})
        z=np.array([[max(next(r for r in grid if r['specification']['loss_db']==x and r['specification']['phase_rad']==y)[k] for k in ['core_max','full_max']) for x in xs] for y in ys])
        fig,ax=plt.subplots(figsize=(6.3,4.4),layout='constrained');im=ax.imshow(z,origin='lower',aspect='auto',cmap='RdYlGn_r',vmin=.7,vmax=max(1.2,float(z.max())))
        ax.set_xticks(range(len(xs)),[str(x) for x in xs]);ax.set_yticks(range(len(ys)),[str(y) for y in ys]);ax.set_xlabel('Insertion loss (dB)');ax.set_ylabel('Residual route/reference phase (rad)');ax.set_title('Joint source errors: worst sampled accuracy ratio')
        for iy in range(len(ys)):
            for ix in range(len(xs)):ax.text(ix,iy,f'{z[iy,ix]:.4f}\n'+('PASS' if z[iy,ix]<=1 else 'FAIL'),ha='center',va='center',fontsize=9,color='#14201c')
        ax.grid(False);fig.colorbar(im,ax=ax,label='max(core R, full-patch R)');fig.savefig(plots/'r1-joint-map.png');fig.savefig(plots/'r1-joint-map.svg');plt.close(fig)
        result+='<h3>Joint operating points.</h3><div class="plots">'+image('r1-joint-map','Discrete joint tests: 0.25% residual channel-amplitude redistribution, 0.005 rad channel phase σ, 0.002 rad bias, 0.025 rad code phase, 0.01 rad additional reference jitter and 0.1% total unintended-route power. All eight assemblies must pass both metrics; cells do not interpolate between tested points.')+'</div>'
    result+=table(['Combined profile','Exposure start / encoder τ','Worst core R','Worst full-patch R','Sampled result'],[
        (r['profile'],'steady' if r['transition']=='steady' else f'{r["start_tau_encoder"]:g}',f'{r["core_max"]:.3f}',f'{r["full_max"]:.3f}','PASS' if r['all_sampled_pass'] else 'FAIL') for r in data['joint']])
    result+='<p class="section-note">Modest: 1 dB loss, 0.025 rad route phase, 0.01 rad added jitter, 0.1% leakage, 0.25% channel amplitude σ, 0.005 rad channel phase σ, 0.002 rad bias and 0.025 rad code phase. Stressed: 3 dB, 0.05 rad, 0.03 rad, 1%, 0.5%, 0.01 rad, 0.005 rad and 0.05 rad respectively. Transition rows change vector and route together with equal encoder/router τ.</p>'
    result+='<h3>A useful result arrives after settling and exposure.</h3><p>Encoder field and route coefficients follow separate first-order responses. The receiver integrates the complete changing field for one encoder τ. Previous-vector light, old-route light and their cross term are included. Signal-photon accounting integrates intensity separately; it does not square the averaged field.</p>'
    settling=list(data['settling'])
    for r in data.get('joint_grid',[]):
        if r['kind']=='long_wait':settling.append(dict(condition=r['specification']['transition'],router_tau_over_encoder=4,start_tau_encoder=r['specification']['start_tau_encoder'],**r))
    times=[]
    for ratio in [.25,1,4]:
        for condition in ['hold','vector','route','both']:
            rows=sorted([r for r in settling if r['router_tau_over_encoder']==ratio and r['condition']==condition],key=lambda r:r['start_tau_encoder'])
            passing=[r['start_tau_encoder'] for j,r in enumerate(rows) if all(v['all_sampled_pass'] for v in rows[j:])]
            first=min(passing) if passing else None
            times.append((f'{ratio:g}',condition,'beyond tested range' if first is None else f'{first:g}',
                          '—' if first is None else f'{first+1:g}'))
    result+=table(['Router τ / encoder τ','Transition','Earliest tested passing start / encoder τ','Complete exposure / encoder τ'],times)
    fig,axes=plt.subplots(1,3,figsize=(12,3.9),layout='constrained',sharey=True)
    for ax,ratio in zip(axes,[.25,1,4]):
        for condition,color in [('vector','#365fc4'),('route','#bc5c00'),('both','#007e73')]:
            rows=sorted([r for r in settling if r['router_tau_over_encoder']==ratio and r['condition']==condition],key=lambda r:r['start_tau_encoder'])
            ax.plot([r['start_tau_encoder'] for r in rows],[max(r['core_max'],r['full_max']) for r in rows],'-o',ms=3,label=condition,color=color)
        ax.axhline(1,color='#233332',ls='--');ax.set_title(f'Router τ = {ratio:g} encoder τ');ax.set_xlabel('Exposure start / encoder τ');ax.set_yscale('log');ax.legend(fontsize=8)
    axes[0].set_ylabel('Worst sampled max(core R, full R)');fig.savefig(plots/'r1-settling.png');fig.savefig(plots/'r1-settling.svg');plt.close(fig)
    result+='<div class="plots">'+image('r1-settling','A complete result requires the stated waiting time plus the one-τ exposure. Earliest passing means an actually tested start with no later sampled failures. First-order responses are hypotheses; no ns or MHz conversion is justified yet.')+'</div>'
    resolution_path=out/'source_routing_r1_resolution.json'
    if resolution_path.exists():
        resolution=json.loads(resolution_path.read_text())
        result+='<h3>Near-threshold decisions need numerical controls.</h3>'
        result+=f'<p>Assembly 0 and the weakest grid-8 core assembly (5) were checked at twelve samples per phase feature. All {len(resolution["rows"])} selected grid-pair decisions agree. The largest paired change was {resolution["maximum_core_R_change"]:.3f} in core R and {resolution["maximum_full_R_change"]:.3f} in full-patch R. Both grids use the finer training gain/ADC calibration and the original carrier power; a second fine-grid readout freezes the original gain/ADC calibration too.</p>'
        chosen=[r for r in resolution['rows'] if r['assembly']==5 and r['condition'] in ['baseline','field6','modest_steady','modest_both_start4','stressed_steady','stressed_both_start4']]
        result+=table(['Assembly 5 control','Grid 8 core R, finer calibration','Grid 12 core R, finer calibration','Grid 12 core R, original calibration'],[
            (r['condition'].replace('_',' '),f'{r["low_core_R"]:.4f}',f'{r["high_core_R"]:.4f}',f'{r["high_with_original_core_R"]:.4f}') for r in chosen])
        result+='<p class="section-note">Six-bit coding has little margin even without the combined source/router impairments. The stressed steady profile is a borderline screen failure, not a precise component tolerance. Only selected controls were refined; this is not a bound on numerical error in every grid cell. The eight-bit modest profile retains more margin and is the operating hypothesis for the next complete-layer study.</p>'
    energies=[r['source_energy_joule_per_read_floor']*1e9 for r in data['factory']]
    result+=f'<p>The fixed carrier requires {min(energies):.3f}–{max(energies):.3f} nJ per read exposure at the declared encoder-input plane. A complete 256×256 patch uses sixteen serial reads. Keeping the carrier on throughout a wait of w encoder τ multiplies its optical energy per read by w + 1. These are carrier-only source energy floors; LO light, laser wall loss, drivers, routing control and electronics remain outside this ledger.</p>'
    if 'validation' in data:
        v=data['validation'];result+=f'<p class="section-note">Validation: {v["assessment_replays"]:,} original assessments and {v.get("joint_assessment_replays",0):,} joint controls replay exactly. Six independent 24-node quadrature probes embed the entire input bank and bypass the route-matrix reduction; largest complex-field difference is {v["maximum_complex_field_difference"]:.2g}. Photon counts in the loss sweep follow T with relative discrepancy {v["maximum_loss_photon_scaling_relative_error"]:.2g}.</p>'
    result+='<p class="section-note">The scalar glass, mode definitions and eight constructions are inherited from M1. Extra spatial modes, steering aberrations, polarization, dropouts, fast within-exposure phase noise and phase-loop dynamics are absent. Hardware timing/power and a full packed decoder remain unqualified. The validation vectors are reused from M1, so these are exploratory operating points, not a fresh acceptance set.</p>'
    result+='<p class="section-note">Model motivation: '+', '.join('<a href="'+html.escape(s['url'])+'" target="_blank" rel="noopener">'+html.escape(s['title'])+'</a>' for s in protocol['sources'])+'. All numerical source/router coefficients are declared test hypotheses, not measured component specifications.</p></section>'
    return result
