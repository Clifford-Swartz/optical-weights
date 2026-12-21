"""S3 and B1 sections for the existing self-contained phone report."""
import html
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


def read(path):
    if not path.exists():return None
    return json.loads(path.read_text())


def stack_section(root,out,plots,image,table):
    folder=out/'stack_s3';progress=read(folder/'progress.json')
    if progress is None:return ''
    result='<section id="stack-s3"><h2>Three genuine optical layers.</h2><p>S3 targets decoder layers14,15,16 of SmolLM2-135M. Layer15 retains its existing phase masks. Layers14 and16 have newly compiled masks for their own pretrained weights. All21 projections share one64-mode input bank, one64-mode receiver, one carrier setting and a common10-bit ADC range. Factory calibration uses training inputs only.</p>'
    compiled=read(folder/'compiled.json') or {};fields=sum((folder/f'b{mid:03d}_os{grid}.json').exists() for mid in range(162) for grid in [4,8])
    summary=read(folder/'summary.json')
    if summary:
        label='PASS' if summary['qualified_primary_simulation'] else 'DOES NOT QUALIFY'
        result+=f'<div class="note"><strong>Three-layer primary simulation: {label}.</strong> Requires all21 projection medians to match INT4 and all three model repetitions to match the corresponding INT4 replacement for every one of seven layer subsets. Numerical controls are reported separately.</div>'
    else:
        result+=f'<div class="note"><strong>Study in progress: {html.escape(progress["stage"])}.</strong> New masks: {compiled.get("completed_tiles",0)}/1,728. Module/grid fields: {fields}/324, including108 reused P2 records after checks. Pending results have no acceptance claim.</div>'
    result+='<p>There are162 modules and648 shared phase plates for10,616,832 fixed weights. The alternative with a separate bank per layer has192 input modes and192 receiver modes; it retains its own calibration and54-module selectors. That diagnostic never replaces the one-bank primary.</p>'
    matrix=read(folder/'matrix_os8.json')
    if matrix and matrix['complete']:
        primary=next(c for c in matrix['conditions'] if c['mode']=='primary');names=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']
        z=np.array([[next(r['median_R'] for r in primary['rows'] if r['layer']==layer and r['name']==name) for name in names] for layer in [14,15,16]])
        fig,ax=plt.subplots(figsize=(9.2,3.1),layout='constrained');im=ax.imshow(z,aspect='auto',cmap='RdYlGn_r',norm=TwoSlopeNorm(vmin=min(.5,float(z.min())-.01),vcenter=1,vmax=max(1.2,float(z.max())+.01)))
        ax.set_xticks(range(7),[n.replace('_proj','') for n in names]);ax.set_yticks(range(3),['Layer14','Layer15','Layer16']);ax.grid(False)
        for i in range(3):
            for j in range(7):ax.text(j,i,f'{z[i,j]:.3f}',ha='center',va='center')
        ax.set_title('One shared bank: projection error / matching INT4');fig.colorbar(im,ax=ax,label='R; pass≤1');fig.savefig(plots/'s3-matrix.png');fig.savefig(plots/'s3-matrix.svg');plt.close(fig)
        result+='<div class="plots" style="grid-template-columns:minmax(0,1fr)">'+image('s3-matrix','Four dynamic readout repetitions per cell; median R shown. Global factory settings remain fixed.')+'</div>'
    model=read(folder/'model_os8.json')
    if model and model['complete']:
        points=[]
        for gate in model['subset_gates']:
            baseline=next(r['ppl'] for r in model['rows'] if r['kind']=='INT4' and r['subset']==gate['subset']);values=[r['ppl'] for r in model['rows'] if r['kind']=='primary' and r['subset']==gate['subset']]
            points.append((gate['subset'],baseline,values,gate['passes']))
        result+='<h3>Matched model-quality controls.</h3>'+table(['Optical layers','Matching INT4 PPL','Primary PPL range','All3 repeats'],[(label,f'{baseline:.6f}',f'{min(values):.6f}–{max(values):.6f}','PASS' if passes else 'FAIL') for label,baseline,values,passes in points])
        fig,ax=plt.subplots(figsize=(8.5,3.5),layout='constrained')
        for i,(label,baseline,values,passes) in enumerate(points):
            delta=np.asarray(values)-baseline;mid=np.median(delta);ax.errorbar(i,mid,yerr=[[mid-delta.min()],[delta.max()-mid]],fmt='o',color='#007e73' if passes else '#bc5c00',capsize=4)
        ax.axhline(0,color='#233332',ls='--');ax.set_xticks(range(len(points)),[r[0] for r in points]);ax.set_xlabel('Layers replaced together');ax.set_ylabel('PPL − matching INT4 PPL');ax.set_title('Error accumulation: median and range of three repetitions')
        fig.savefig(plots/'s3-model.png');fig.savefig(plots/'s3-model.svg');plt.close(fig);result+='<div class="plots" style="grid-template-columns:minmax(0,1fr)">'+image('s3-model','Every subset has its own INT4 control. Ranges are descriptive repeats, not confidence intervals.')+'</div>'
        alternative=[r for r in model['rows'] if r['kind']=='per_layer_banks'];baseline=next(r['ppl'] for r in model['rows'] if r['kind']=='INT4' and r['subset']=='14+15+16')
        if alternative:result+=f'<p>Three separate banks, full three-layer replacement: PPL {min(r["ppl"] for r in alternative):.6f}–{max(r["ppl"] for r in alternative):.6f}; matching INT4 {baseline:.6f}. This is a separate hardware/calibration alternative.</p>'
        phase=[]
        for delta in sorted(set(r['offset'] for r in model['rows'] if r['kind']=='common_phase_offset')):
            rows=[r for r in model['rows'] if r['kind']=='common_phase_offset' and r['offset']==delta]
            phase.append((f'{delta:+.3f}',f'{min(r["ppl"] for r in rows):.6f}–{max(r["ppl"] for r in rows):.6f}',sum(r['matches_int4'] for r in rows)))
        result+='<h3>Shared phase-offset sensitivity.</h3>'+table(['Additional phase(rad)','Full-stack PPL range','Repeats≤INT4'],phase)
        result+='<p class="section-note">A constant additional phase offset is shared across all layers and routes. These offsets are sensitivity hypotheses, with no recalibration; they are not measured phase-loop or thermal-drift statistics.</p>'
    finer=read(folder/'finer_controls.json')
    if finer:result+=f'<p>Selected grid12 modules: {", ".join(map(str,finer["selected_modules"]))}. Other158 modules stay at grid8. Factory8 stays fixed. Largest projection R change: {finer["maximum_R_change"]:.6f}; changed matrix/model decisions: {finer["classification_changes"]}. This is a selected numerical control.</p>'
    result+='<p class="section-note">All other decoder layers, attention, KV storage, nonlinearities, normalization and LM head remain digital. One assembly, one small model and a reused WikiText-2 test protocol are exploratory evidence. Flat scalar masks, source/router response and reference control remain assumptions; hardware, manufacturing yield and machine speed/power are unqualified.</p></section>'
    return result


def budget_section(root,out,plots,image,table):
    b=read(out/'machine_budget_b1.json')
    if b is None:return ''
    result='<section id="machine-budget"><h2>Area, timing and electronics budget.</h2><p>B1 is engineering accounting. Counts are coefficients for future measured or quoted component costs. Parallel lanes, wider matrices and time constants are conditional scenarios; optical accuracy is currently qualified only for the simulated64-mode operating point.</p>'
    result+=table(['Fixed weights','Modules','Plate pieces','Total plate area(m²)','Sum of bare boxes(L)'],[(f'{r["weights"]:,}',f'{r["modules"]:,}',f'{r["plates"]:,}',f'{r["gross_plate_area_m2"]:.4f}',f'{r["sum_bare_module_boxes_m3"]*1000:.3f}') for r in b['layouts']])
    result+='<p class="section-note">Unchanged4×4 modules and opaque gaps are replicated. Plate-piece count can change with panel integration. Area sums all four phase planes. Bare-box volume sums gap-path bounding boxes; housing, plate thickness, steering optics, sources and electronics are additional.</p>'
    result+='<h3>Wider banks versus larger features.</h3>'+table(['Bank modes','Padded weights','Plates/layer','Reads/layer','ADC samples','Bare path(mm)'],[(r['bank_width'],f'{r["padded_matrix_weights"]:,}',r['plates'],r['reads'],f'{r["ADC_scalar_conversions"]:,}',f'{r["bare_path_m"]*1000:.2f}') for r in b['width_scenarios']])
    result+='<p>Wider-bank scenarios assume one phase pixel per bank-mode count along each tile side, four phase plates and64-pixel inter-region gaps. Padding is counted. Widths other than64 require new compilation, field propagation and efficiency tests.</p>'
    result+=table(['Transverse scale','Feature pitch(µm)','Area multiplier','Gap path(mm)','Bare volume multiplier'],[(g['scale'],f'{g["feature_pitch_m"]*1e6:.2f}',f'{g["scale"]**2:g}',f'{g["bare_gap_path_m"]*1000:.2f}',f'{g["scale"]**4:g}') for g in b['geometry']])
    result+='<p>Larger transverse features with Fresnel-preserving gaps give area∝s² and gap length∝s², hence bare volume∝s⁴. This is a paraxial geometry estimate, not new accuracy evidence. A0.025rad phase error still corresponds to about3.74nm optical path difference at940nm; transverse enlargement does not relax that phase requirement.</p>'
    result+='<h3>Sharing and replication.</h3>'+table(['Matched lanes','Input channels','Receiver modes','Control time(τ)','Source energy multiplier(active–always on)'],[(a['matched_lanes'],a['input_channels'],a['receiver_modes'],a['feasible_control_tau'],f'{a["source_active_lane_tau"]/6272:.2f}–{a["source_always_on_lane_tau"]/6272:.2f}') for a in b['accounts']])
    result+='<p>The feasible schedule partitions each projection over matched lanes, with a32τ guard on every active lane and barriers between projections. Extra input banks alone retain the receiver bottleneck in this conservative schedule. Parallel scheduling has no optical accuracy qualification here.</p>'
    fig,axs=plt.subplots(1,2,figsize=(9.5,3.7),layout='constrained');a=b['accounts'];x=[r['matched_lanes'] for r in a]
    axs[0].plot(x,[r['feasible_control_tau'] for r in a],'o-',color='#007e73');axs[0].set_ylabel('Static layer control time(τ)');axs[0].set_xlabel('Matched64-mode lanes');axs[0].set_xscale('log',base=2)
    axs[1].plot(x,[r['source_active_lane_tau']/6272 for r in a],'o-',label='Active-lane intervals');axs[1].plot(x,[r['source_always_on_lane_tau']/6272 for r in a],'o--',label='All branches on');axs[1].set_xscale('log',base=2);axs[1].set_xlabel('Matched64-mode lanes');axs[1].set_ylabel('Carrier energy / one-lane baseline');axs[1].legend(fontsize=8)
    fig.savefig(plots/'b1-sharing.png');fig.savefig(plots/'b1-sharing.svg');plt.close(fig);result+='<div class="plots" style="grid-template-columns:minmax(0,1fr)">'+image('b1-sharing','Conditional latency and carrier accounting. Replication saves serial read steps while guard and idle-branch energy remain.')+'</div>'
    result+='<h3>Conditional timing and converter load.</h3>'+table(['Assumed encoder τ(ns)','One-layer control+bare flight(µs)','Aggregate ADC conversions/s'],[(r['encoder_tau_ns'],f'{r["conditional_static_layer_ns"]/1000:.3f}',f'{r["aggregate_ADC_samples_per_second"]:.3g}') for r in b['timing'] if r['lanes']==1])
    base=b['accounts'][0];energy=b['source_energy'];result+=f'<p>Each layer produces {base["adc_scalar_conversions"]:,} ADC samples, schedules {base["dac_scalar_loads_scheduled"]:,} DAC channel loads including guard zero codes, {base["digital_gain_multiplies"]:,} digital gain multiplies and {base["digital_partial_sum_adds"]:,} partial-sum additions. Input reuse could reduce DAC writes under a different, separately tested schedule.</p>'
    result+='<p class="section-note">ADC counts assume one real quadrature digitized after analog homodyne differencing. Local-oscillator distribution, photodiodes and receiver frontends remain unpriced. Digitizing both photodiode arms separately requires twice the samples and a new noise/range analysis.</p>'
    result+='<p class="section-note">Eight-bit inputs mean logical signed optical-field commands. Voltage DAC resolution, driver swing, predistortion and calibration needed to reproduce those field levels remain unqualified. Logical command bits are not a measured electrical DAC specification.</p>'
    result+=f'<p>The P2 carrier-only floor is {energy["p2_carrier_control_floor_joule"]*1e6:.3f}µJ/layer. ADC energy alone equals that floor at {energy["ADC_energy_per_conversion_equal_to_carrier_floor_joule"]*1e12:.2f}pJ/conversion. This is a break-even requirement, not a claim that a device achieves it. Local-oscillator light, wall efficiency, drivers, memory, cooling and idle time are additional.</p>'
    result+='<h3>Digital work remains.</h3>'+table(['Context','KV cache(MiB)','Ideal KV reads/token(MiB)','QK+AV MACs/token'],[(r['context'],f'{r["kv_cache_bytes"]/2**20:.2f}',f'{r["ideal_KV_read_bytes_per_generated_token"]/2**20:.2f}',f'{r["QK_and_AV_MACs_per_generated_token"]:,}') for r in b['attention']])
    if 'digital_head' in b:result+=f'<p>The digital LM head adds {b["digital_head"]["MACs_per_generated_token"]:,} MACs/generated token. The KV table covers all30 decoder layers and assumes16-bit cache storage and ideal reuse across query heads. Accuracy evaluations use float32. Context lengths beyond the native model limit are bookkeeping scenarios.</p>'
    result+='<p class="section-note">Timing points are hypothetical. Actual routing path and glass delay, device settling, attention, transport, nonlinearities, normalization and sampling must be added or scheduled explicitly. B1 establishes no whole-machine tokens/s, wall power or parts price.</p></section>'
    return result
